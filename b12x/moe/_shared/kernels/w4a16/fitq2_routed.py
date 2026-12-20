"""FITQ 2.0 Option-C decode, A16 activation-permute, and epilogue helpers for routed MoE kernels.

Unified storage contract (shared with dense C5 :mod:`b12x.gemm.trellis_linear._fitq2`):
- On disk (FITQ 2.0), every trellis code (``fq2..fq6``) stores planar U32 words ``[C][F]`` per
  16x16 tile, with value ``p = 0..255`` at output ``p >> 4``, input ``p & 15`` (row-major over
  ``[N, K]``). Step ``t`` (4 values) is output ``t >> 2``, inputs ``4(t & 3)..+3``.
- At load / staging time (CuteAFD loader or :func:`fitq2_stage_routed_words` /
  :func:`b12x.moe._shared.kernels.w4a16.prepare.prepare_trellis256_moe_weights`), ``fitq_t4``
  (``fq4``) and ``fitq_q4k6`` (``fq6``, marker ``1046``) tiles are whole-word interleaved exactly as
  dense (:func:`b12x.gemm.trellis_linear._fitq2.fitq2_stage_dense_words`), per lane group ``g = 0..7``:
  fq4 :data:`~b12x.gemm.trellis_linear._fitq2.FITQ2_FQ4_STAGED_ORDER` ``C[2g], C[2g+1], F[2g], F[2g+1]``;
  fq6 :data:`~b12x.gemm.trellis_linear._fitq2.FITQ2_FQ6_STAGED_ORDER`
  ``C[2g], C[2g+1], F[4g], F[4g+2], F[4g+1], F[4g+3]``. Dense and routed kernels read the lane's coarse
  pair and fine pair with two 8-byte loads at
  :func:`b12x.gemm.trellis_linear._fitq2.fitq2_lane_word_offsets`. All other trellis codes
  (``fq2, fq2p5, fq3, fq3p5, fq4p5, fq5, fq5p5``) stay planar as stored.

Option C (locked by C4 #1036): lane ``l`` with ``g = l >> 2``, ``c = l & 3`` decodes steps
``8g + c`` (physical output ``2g``, MMA n-half 0) and ``8g + 4 + c`` (physical output ``2g + 1``,
MMA n-half 1), inputs ``4c..4c+3``. Both steps share phase ``c`` (one multiplier pair, one shift).

- ``fq4`` / ``fq6`` delegate directly to ``_fitq2`` (``fitq2_lane_word_offsets``,
  ``fitq2_lane_consts``, ``fitq2_split_decode``, and ``_fitq2_split_lines`` for 1-reg lean mode).
- ``fq2`` / ``fq3`` layer routed-only fast kS=8 PTX decoders alongside ``_fitq2``.
- Non-k8 codes (``fq2p5, fq3p5, fq4p5, fq5, fq5p5``) reuse ``_fitq2.fitq2_lane_states``,
  ``_fitq2.fitq2_lane_codes``, and ``_fitq2.fitq2_codes_to_s8x4x2``.
- A16 (FP16 ``m16n8k16``): producers permute each 16-wide chunk of rotated activations into
  ``FITQ2_A16_K_PERM = (0,1,4,5,8,9,12,13, 2,3,6,7,10,11,14,15)`` so consumers keep ``ldmatrix``
  unchanged (:func:`fitq2_a16_permute_quad_f16x2`, :func:`fitq2_a16_permute_oct_f16x2`).
- A8 (INT8 ``m16n8k32``): activations stay in natural k-order (legacy MC pre-permutation dropped).
- Epilogue: when weights are MMA B, lane ``(g, c)`` holds physical outputs ``4c..4c+3`` across the
  two n-halves; when weights are MMA A (swap-AB M8), lane ``(g, c)`` holds physical outputs
  ``2g, 2g+1`` for route rows ``2c, 2c+1``.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import ld_shared_u32, ld_shared_v2_u32
from b12x.moe._shared.kernels.w4a16.prepare import (
    restage_fitq2_expert_n64_major,
    unstage_fitq2_expert_n64_major,
)
from b12x.moe._shared.trellis_codebooks import (
    FITQ2_N64_TILES_PER_GROUP,
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR,
    FITQ2_ROUTED_LAYOUTS,
    FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_TILE_ORDER_N64_MAJOR,
    FITQ2_TILE_ORDERS,
    fitq2_routed_layout_tag,
    fitq2_tile_order_is_n64_major,
    normalize_fitq2_tile_order,
)
from b12x.gemm.trellis_linear._fitq import (
    FITQ_K0,
    FITQ_K1,
    _half_const,
    _shfl_idx,
)
from b12x.gemm.trellis_linear._fitq2 import (
    FITQ2_CODES,
    FITQ2_FQ6_STAGED_ORDER,
    _FITQ2_FQ6_SCK,
    _fitq2_split_lines,
    _sel4,
    fitq2_codes_to_s8x4x2,
    fitq2_fine_rotation_table,
    fitq2_lane_codes,
    fitq2_lane_consts,
    fitq2_lane_states,
    fitq2_lane_word_offsets,
    fitq2_split_decode,
    fitq2_stage_dense_words,
)
from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import (
    FITQ2_LOW_ROUTED,
    fitq2_low_codes_to,
    fitq2_low_kind,
    fitq2_low_lane_codes_shared,
    fitq2_low_native_s8_shared,
)

# Routed internal code names (trellis_codebooks.py) -> FITQ 2.0 canonical names (_fitq2.py).
ROUTED_TO_FITQ2: dict[str, str] = {
    "fitq_fq2": "fq2",
    "fitq_q3k2p5": "fq2p5",
    "fitq_fq3": "fq3",
    "fitq_q2k3p5": "fq3p5",
    "fitq_t4": "fq4",
    "fitq_q3k4p5": "fq4p5",
    "fitq_q3k5": "fq5",
    "fitq_q3k5p5": "fq5p5",
    "fitq_q4k6": "fq6",
    "fq2": "fq2",
    "fq2p5": "fq2p5",
    "fq3": "fq3",
    "fq3p5": "fq3p5",
    "fq4": "fq4",
    "fq4p5": "fq4p5",
    "fq5": "fq5",
    "fq5p5": "fq5p5",
    "fq6": "fq6",
    # Codes below 2 bits (#1052): decoded by fitq2_lowbit, never by the V=4 helpers here.
    **FITQ2_LOW_ROUTED,
    **{name: name for name in FITQ2_LOW_ROUTED.values()},
}

FITQ2_K8_KINDS = ("fq2", "fq3", "fq4", "fq6")
_SPLIT_CODEBOOK: dict[str, str] = {"fq4": "fitq_t4", "fq6": "fitq_q4k6"}


def fitq2_kind(code: str) -> str:
    """Resolve a routed or canonical FITQ code name to its FITQ 2.0 name (``fq2..fq6``)."""
    kind2 = ROUTED_TO_FITQ2.get(code)
    if kind2 is None:
        raise ValueError(f"unknown FITQ 2.0 code {code!r}")
    return kind2


def _require_k8_kind(code: str) -> str:
    """Validate that ``code`` is one of the fast kS = 8 codes (``fq2, fq3, fq4, fq6``)."""
    kind2 = fitq2_kind(code)
    if kind2 not in FITQ2_K8_KINDS:
        raise ValueError(
            f"unsupported FITQ 2.0 k8 code {code!r} (resolved {kind2!r}); "
            f"expected one of {FITQ2_K8_KINDS}"
        )
    return kind2


def fitq2_is_k8(code: str) -> bool:
    """True for fast single-PTX-block kS = 8 codes (``fq2, fq3, fq4, fq6``)."""
    return fitq2_kind(code) in FITQ2_K8_KINDS


def fitq2_stage_routed_words(words, code: str):
    """Stage planar FITQ 2.0 tile words ``[..., W]`` (numpy or torch) into kernel word order.

    ``fq4`` (``fitq_t4``) and ``fq6`` (``fitq_q4k6``) use the exact same whole-word interleaves as dense
    (:func:`fitq2_stage_dense_words`: :data:`FITQ2_FQ4_STAGED_ORDER`, :data:`FITQ2_FQ6_STAGED_ORDER`); all other
    codes stay planar.
    """
    kind2 = fitq2_kind(code)
    if kind2 in _SPLIT_CODEBOOK:
        return fitq2_stage_dense_words(words, _SPLIT_CODEBOOK[kind2])
    return words


def fitq2_n64_major_tile_offset(k_tile, n_tile, k_tiles, n_tiles, tile_bytes):
    """Byte offset of tile ``(k_tile, n_tile)`` inside one N64-major routed expert projection.

    Layout is ``[N/64, K/16, 4, tile_bytes]`` (exact cross-repo match to CuteAFD #1061
    ``restage_expert_n64_major_into``). Uses 64-bit ``Int64`` arithmetic in CuTe DSL
    device code and returns a validated Python ``int`` when all inputs are Python ``int``s.
    """
    if isinstance(n_tiles, int) and (n_tiles <= 0 or n_tiles % FITQ2_N64_TILES_PER_GROUP != 0):
        raise ValueError(
            f"FITQ 2.0 n64_major requires n_tiles to be a positive multiple of 4 (N % 64 == 0), got {n_tiles}"
        )
    if isinstance(k_tiles, int) and k_tiles <= 0:
        raise ValueError(f"FITQ 2.0 n64_major requires positive k_tiles, got {k_tiles}")
    if isinstance(tile_bytes, int) and tile_bytes <= 0:
        raise ValueError(f"FITQ 2.0 n64_major requires positive tile_bytes, got {tile_bytes}")
    if (
        isinstance(k_tile, int)
        and isinstance(n_tile, int)
        and isinstance(k_tiles, int)
        and isinstance(n_tiles, int)
        and isinstance(tile_bytes, int)
    ):
        if not (0 <= k_tile < k_tiles):
            raise ValueError(f"k_tile={k_tile} out of range [0, {k_tiles})")
        if not (0 <= n_tile < n_tiles):
            raise ValueError(f"n_tile={n_tile} out of range [0, {n_tiles})")
        ng = n_tile >> 2
        sub = n_tile & 3
        return ((ng * k_tiles + k_tile) * FITQ2_N64_TILES_PER_GROUP + sub) * tile_bytes
    kt_i64 = Int64(k_tile)
    nt_i64 = Int64(n_tile)
    k_total_i64 = Int64(k_tiles)
    tb_i64 = Int64(tile_bytes)
    ng_i64 = nt_i64 >> Int64(2)
    sub_i64 = nt_i64 & Int64(3)
    return ((ng_i64 * k_total_i64 + kt_i64) * Int64(FITQ2_N64_TILES_PER_GROUP) + sub_i64) * tb_i64


def fitq2_n64_major_tile_offset_u32(k_tile, n_tile, k_tiles, n_tiles, tile_u32):
    """U32-element offset of tile ``(k_tile, n_tile)`` inside one N64-major routed expert projection."""
    return fitq2_n64_major_tile_offset(k_tile, n_tile, k_tiles, n_tiles, tile_u32)


def fitq2_n64_major_ws_smem_tile_offset(
    warp_n16: Int32,
    tile_bytes: int,
    slab_k16s: int = 4,
) -> Int32:
    """SMEM byte offset of warp start tile ``warp_n16`` inside an N64-group-major slab
    ``[n_groups, slab_k16s, 4, tile_bytes]``."""
    g = warp_n16 >> Int32(2)
    sub0 = warp_n16 & Int32(3)
    return g * Int32(slab_k16s * FITQ2_N64_TILES_PER_GROUP * tile_bytes) + sub0 * Int32(tile_bytes)


def fitq2_n64_major_chunk_tile_delta_bytes(
    tile_n: int,
    output_n_tile_start: Int32,
    c_idx: Int32,
    k_slabs: Int32,
    tile_u32: int,
) -> Int64:
    """Byte delta from ``output_n_tile_start`` to ``output_n_tile_start + c_idx`` under N64-major."""
    tile_bytes = 4 * tile_u32
    ng_stride_bytes = Int64(k_slabs) * Int64(8 * FITQ2_N64_TILES_PER_GROUP * tile_bytes)
    if tile_n == 64:
        return Int64(c_idx) * ng_stride_bytes
    if tile_n == 32:
        nt0 = Int64(output_n_tile_start)
        ntc = nt0 + Int64(c_idx)
        off0 = (nt0 >> Int64(1)) * ng_stride_bytes + (nt0 & Int64(1)) * Int64(2 * tile_bytes)
        offc = (ntc >> Int64(1)) * ng_stride_bytes + (ntc & Int64(1)) * Int64(2 * tile_bytes)
        return offc - off0
    raise ValueError(f"unsupported N64-major persistent chunk tile_n={tile_n}")


@dsl_user_op
def _asm(n_out: int, ins, lines: list[str], *, loc=None, ip=None):
    values = [
        (Int32(v) if isinstance(v, Int32) else Uint32(v)).ir_value(loc=loc, ip=ip)
        for v in ins
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n_out),
        values,
        "\n".join(lines),
        ",".join(["=&r"] * n_out + ["r"] * len(values)),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n_out))


_Q23_REGS = (
    "{ .reg .b32 x0, x1, A, B, t, f, r0, r1, p, hi, ke, kn, k0, k1, sh, fsh, fsh1;"
    " .reg .pred p0, p1;"
)


def _sel4_ptx(dst: str, values: tuple[int, int, int, int]) -> list[str]:
    return [
        f"selp.u32 t, {values[1]:#x}, {values[0]:#x}, p0;",
        f"selp.u32 hi, {values[3]:#x}, {values[2]:#x}, p0;",
        f"selp.u32 {dst}, hi, t, p1;",
    ]


def _nib(x: str, k0: str, out: str) -> list[str]:
    return [
        f"mul.lo.u32 A, {x}, {k0};",
        "shr.u32 t, A, 4;",
        "and.b32 t, t, 0x0f0f0f0f;",
        f"mad.lo.u32 {out}, t, 0xfffffff1, A;",
    ]


def _codes_fq2(x: str, k0: str, k1: str, out: str) -> list[str]:
    return _nib(x, k0, out) + [
        f"mul.lo.u32 B, {x}, {k1};",
        "and.b32 B, B, 0x0f0f0f0f;",
        f"add.u32 {out}, {out}, B;",
    ]


def _convert_q23_f16_ptx(kind2: str, r: str, o0: str, o1: str) -> list[str]:
    if kind2 == "fq3":
        return [
            "mov.b32 ke, 0x68686868;",
            f"mov.b32 kn, {(0xE800 | 19) * 0x10001:#x};",
            f"prmt.b32 p, {r}, ke, 0x4140;",
            f"add.rn.f16x2 {o0}, p, kn;",
            f"prmt.b32 p, {r}, ke, 0x4342;",
            f"add.rn.f16x2 {o1}, p, kn;",
        ]
    if kind2 == "fq2":
        centre2 = FITQ2_CODES["fq2"].centre2
        return [
            "mov.b32 ke, 0x64646464;",
            f"mov.b32 kn, {_half_const(centre2):#x};",
            f"shl.b32 {r}, {r}, 1;",
            f"prmt.b32 p, {r}, ke, 0x4140;",
            f"add.rn.f16x2 {o0}, p, kn;",
            f"prmt.b32 p, {r}, ke, 0x4342;",
            f"add.rn.f16x2 {o1}, p, kn;",
        ]
    raise ValueError(f"expected fq2 or fq3, got {kind2!r}")


def _convert_q23_s8_ptx(kind2: str, r: str, out: str) -> list[str]:
    if kind2 not in ("fq2", "fq3"):
        raise ValueError(f"expected fq2 or fq3, got {kind2!r}")
    centre2 = FITQ2_CODES[kind2].centre2
    bias = (128 - centre2) * 0x01010101
    return [f"mad.lo.u32 {r}, {r}, 2, {bias:#x};", f"xor.b32 {out}, {r}, 0x80808080;"]


def fitq2_k8_lane_consts(lane: Int32, code: str, *, lean: bool = False):
    """Hoisted (or 1-reg ``lean``) Option-C per-lane constants for ``fq2, fq3, fq4, fq6``.

    ``fq4`` and ``fq6`` delegate directly to :func:`_fitq2.fitq2_lane_consts` when
    ``lean=False`` (returning the 6-tuple ``(prev_lane, k0, k1, sck, sh, fsh)``).
    """
    kind2 = _require_k8_kind(code)
    c = lane & Int32(3)
    prev_lane = (lane + Int32(28)) & Int32(31)
    if lean:
        return (prev_lane, c)
    if kind2 in _SPLIT_CODEBOOK:
        return fitq2_lane_consts(lane, _SPLIT_CODEBOOK[kind2])
    k0 = _sel4(c, FITQ_K0)
    sh = Int32(24) - c * Int32(8)
    if kind2 == "fq3":
        return (prev_lane, k0, sh, Int32(3) - c, c + Int32(1))
    if kind2 == "fq2":
        return (prev_lane, k0, _sel4(c, FITQ_K1), sh)
    raise ValueError(f"unsupported FITQ 2.0 k8 code {code!r}")


def fitq2_k8_lane_offsets(lane: Int32, code: str):
    """SMEM byte offsets ``(c_off, f_off)`` for ``fq2, fq3, fq4, fq6`` tiles.

    - ``fq4`` / ``fq6``: delegates directly to :func:`_fitq2.fitq2_lane_word_offsets`
      (``fq4`` staged ``FITQ2_FQ4_STAGED_ORDER`` ``(16g, 16g + 8)``; ``fq6`` staged
      ``FITQ2_FQ6_STAGED_ORDER`` ``(24g, 24g + 8 + 8*(c >> 1))``, both 2x aligned 8-byte ``LDS.64``).
    - ``fq2``: ``(8g, None)`` (one ``LDS.64``).
    - ``fq3``: ``(8g, 64 + 4g)`` (one ``LDS.64`` + one ``LDS.32``).
    """
    kind2 = _require_k8_kind(code)
    if kind2 in _SPLIT_CODEBOOK:
        return fitq2_lane_word_offsets(lane, _SPLIT_CODEBOOK[kind2])
    g = lane >> Int32(2)
    c_off = g * Int32(8)
    if kind2 == "fq2":
        return c_off, None
    if kind2 == "fq3":
        return c_off, Int32(64) + g * Int32(4)
    raise ValueError(f"unsupported FITQ 2.0 k8 code {code!r}")


def fitq2_k8_load_shared(tile_base: Int32, c_off: Int32, f_off, code: str):
    """Load ``(c0, c1, f0, f1)`` words of one ``fq2, fq3, fq4, fq6`` tile from SMEM.

    Both ``fq4`` and ``fq6`` (staged as dense) execute
    two 8-byte ``ld.shared.v2.u32`` loads matching dense C5.
    """
    kind2 = _require_k8_kind(code)
    c0, c1 = ld_shared_v2_u32(tile_base + c_off)
    if kind2 == "fq2":
        return c0, c1, Uint32(0), Uint32(0)
    if kind2 == "fq3":
        f0 = ld_shared_u32(tile_base + f_off)
        return c0, c1, f0, Uint32(0)
    if kind2 in ("fq4", "fq6"):
        f0, f1 = ld_shared_v2_u32(tile_base + f_off)
        return c0, c1, f0, f1
    raise ValueError(f"unsupported FITQ 2.0 k8 code {code!r}")


@dsl_user_op
def _fitq2_split_lean_asm(
    prev: Uint32,
    c0: Uint32,
    c1: Uint32,
    f0: Uint32,
    f1: Uint32,
    c_reg: Int32,
    codebook: str,
    target: str,
    *,
    loc=None,
    ip=None,
):
    """1-register-state (``c = lane & 3``) wrapper over ``_fitq2._fitq2_split_lines``."""
    if codebook not in ("fitq_t4", "fitq_q4k6"):
        raise ValueError(f"{codebook!r} is not a split FITQ code")
    if target not in ("f16", "bf16", "bf16_i2f", "s8", "codes"):
        raise ValueError(f"unsupported split decode target {target!r}")
    n_out = 2 if target in ("s8", "codes") else 4
    c_op = f"${n_out + 5}"
    op = {
        "prev": f"${n_out + 0}",
        "c0": f"${n_out + 1}",
        "c1": f"${n_out + 2}",
        "f0": f"${n_out + 3}",
        "f1": f"${n_out + 4}",
        "k0": "k0_r",
        "k1": "k1_r",
        "sck": "sck_r",
        "sh": "sh_r",
        "fsh": "fsh_r",
    }
    body = _fitq2_split_lines(codebook, target, op)
    prelude = [
        "{ .reg .b32 x, A, B, t, c, f, r, p, hi, kexp, kneg, k0_r, k1_r, sck_r, sh_r, fsh_r;"
        " .reg .s32 v; .reg .b16 h0, h1; .reg .pred p0, p1;",
        f"and.b32 t, {c_op}, 1;",
        "setp.ne.u32 p0, t, 0;",
        f"and.b32 t, {c_op}, 2;",
        "setp.ne.u32 p1, t, 0;",
        f"shl.b32 t, {c_op}, 3;",
        "sub.u32 sh_r, 24, t;",
    ]
    prelude += _sel4_ptx("k0_r", FITQ_K0)
    prelude += _sel4_ptx("k1_r", FITQ_K1)
    if codebook == "fitq_q4k6":
        prelude += _sel4_ptx("sck_r", _FITQ2_FQ6_SCK)
    # The fine rotation of the hoisted consts (one shared definition); fq6's depends on c & 1 only.
    fsh = fitq2_fine_rotation_table(codebook)
    if fsh[0] == fsh[2] and fsh[1] == fsh[3]:
        prelude.append(f"selp.u32 fsh_r, {fsh[1]}, {fsh[0]}, p0;")
    else:
        prelude += _sel4_ptx("fsh_r", fsh)
    # body[0] is the standard register declaration line; body[1:] is the exact _fitq2 PTX body + "}".
    lines = prelude + body[1:]
    values = [
        Uint32(prev).ir_value(loc=loc, ip=ip),
        Uint32(c0).ir_value(loc=loc, ip=ip),
        Uint32(c1).ir_value(loc=loc, ip=ip),
        Uint32(f0).ir_value(loc=loc, ip=ip),
        Uint32(f1).ir_value(loc=loc, ip=ip),
        Int32(c_reg).ir_value(loc=loc, ip=ip),
    ]
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * n_out),
        values,
        "\n".join(lines),
        ",".join(["=&r"] * n_out + ["r"] * len(values)),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n_out))


def _k8_q23_decode_ptx(kind2: str, c0: Uint32, c1: Uint32, f0: Uint32, consts, mode: str):
    """Single-PTX-block Option-C decode for routed-only ``fq2`` and ``fq3``."""
    if kind2 not in ("fq2", "fq3"):
        raise ValueError(f"expected fq2 or fq3, got {kind2!r}")
    if mode not in ("codes", "f16", "s8"):
        raise ValueError(f"unsupported decode mode {mode!r}")
    lean = len(consts) == 2
    prev_lane = consts[0]
    prev = _shfl_idx(c1, prev_lane)
    n_out = 4 if mode == "f16" else 2

    if lean:
        c_reg = consts[1]
        if kind2 == "fq2":
            ins = [prev, c0, c1, c_reg]
            names = ("prev", "c0", "c1", "c")
        else:
            ins = [prev, c0, c1, f0, c_reg]
            names = ("prev", "c0", "c1", "f0", "c")
        op = {name: f"${n_out + i}" for i, name in enumerate(names)}
        lines = [
            _Q23_REGS,
            f"and.b32 t, {op['c']}, 1;",
            "setp.ne.u32 p0, t, 0;",
            f"and.b32 t, {op['c']}, 2;",
            "setp.ne.u32 p1, t, 0;",
            f"shl.b32 t, {op['c']}, 3;",
            "sub.u32 sh, 24, t;",
        ]
        lines += _sel4_ptx("k0", FITQ_K0)
        if kind2 == "fq2":
            lines += _sel4_ptx("k1", FITQ_K1)
        else:
            lines += [f"sub.u32 fsh, 3, {op['c']};", f"add.u32 fsh1, {op['c']}, 1;"]
        k0_op, k1_op, sh_op, fsh_op, fsh1_op = "k0", "k1", "sh", "fsh", "fsh1"
    else:
        if kind2 == "fq2":
            _, k0_v, k1_v, sh_v = consts
            ins = [prev, c0, c1, k0_v, k1_v, sh_v]
            names = ("prev", "c0", "c1", "k0", "k1", "sh")
        else:
            _, k0_v, sh_v, fsh0_v, fsh1_v = consts
            ins = [prev, c0, c1, f0, k0_v, sh_v, fsh0_v, fsh1_v]
            names = ("prev", "c0", "c1", "f0", "k0", "sh", "fsh", "fsh1")
        op = {name: f"${n_out + i}" for i, name in enumerate(names)}
        lines = [_Q23_REGS]
        k0_op = op["k0"]
        k1_op = op.get("k1", "")
        sh_op = op["sh"]
        fsh_op = op.get("fsh", "")
        fsh1_op = op.get("fsh1", "")

    lines += [
        f"shf.r.wrap.b32 x0, {op['c0']}, {op['prev']}, {sh_op};",
        f"shf.r.wrap.b32 x1, {op['c1']}, {op['c0']}, {sh_op};",
    ]
    for s, (x, rr) in enumerate((("x0", "r0"), ("x1", "r1"))):
        if kind2 == "fq2":
            lines += _codes_fq2(x, k0_op, k1_op, rr)
        else:
            fine = (
                [f"shl.b32 f, {op['f0']}, {fsh_op};"]
                if s == 0
                else [f"shr.u32 f, {op['f0']}, {fsh1_op};"]
            ) + ["and.b32 f, f, 0x08080808;"]
            lines += _nib(x, k0_op, rr) + fine + [f"add.u32 {rr}, {rr}, f;"]

    if mode == "codes":
        lines += ["mov.b32 $0, r0;", "mov.b32 $1, r1;"]
    elif mode == "s8":
        lines += _convert_q23_s8_ptx(kind2, "r0", "$0") + _convert_q23_s8_ptx(kind2, "r1", "$1")
    else:
        lines += _convert_q23_f16_ptx(kind2, "r0", "$0", "$1") + _convert_q23_f16_ptx(kind2, "r1", "$2", "$3")
    return _asm(n_out, ins, lines + ["}"])


def _k8_decode(code: str, c0: Uint32, c1: Uint32, f0: Uint32, f1: Uint32, consts, mode: str):
    """Unified kS = 8 Option-C decode: ``fq4``/``fq6`` via ``_fitq2``, ``fq2``/``fq3`` via routed PTX."""
    kind2 = _require_k8_kind(code)
    if mode not in ("codes", "f16", "s8"):
        raise ValueError(f"unsupported FITQ 2.0 k8 decode mode {mode!r}")
    if kind2 in _SPLIT_CODEBOOK:
        codebook = _SPLIT_CODEBOOK[kind2]
        if len(consts) == 2:
            prev_lane, c_reg = consts
            prev = _shfl_idx(c1, prev_lane)
            return _fitq2_split_lean_asm(prev, c0, c1, f0, f1, c_reg, codebook, mode)
        if len(consts) != 6:
            raise ValueError(f"unexpected split consts length {len(consts)} for {code!r}")
        return fitq2_split_decode(c0, c1, f0, f1, consts, codebook, mode)
    return _k8_q23_decode_ptx(kind2, c0, c1, f0, consts, mode)


def fitq2_k8_to_codes(c0: Uint32, c1: Uint32, f0: Uint32, f1: Uint32, consts, code: str):
    """Option-C packed u8x4 raw ``q`` codes ``(r0, r1)`` for ``fq2, fq3, fq4, fq6``."""
    return _k8_decode(code, c0, c1, f0, f1, consts, "codes")


def fitq2_k8_to_half2x4(c0: Uint32, c1: Uint32, f0: Uint32, f1: Uint32, consts, code: str):
    """Option-C exact FP16 pairs ``(h0 b0, h0 b1, h1 b0, h1 b1)`` for ``fq2, fq3, fq4, fq6``."""
    return _k8_decode(code, c0, c1, f0, f1, consts, "f16")


def fitq2_k8_to_s8x4x2(c0: Uint32, c1: Uint32, f0: Uint32, f1: Uint32, consts, code: str):
    """Option-C exact INT8x4 registers ``(h0, h1)`` for ``fq2, fq3, fq4, fq6``."""
    return _k8_decode(code, c0, c1, f0, f1, consts, "s8")


def fitq2_load_lane_codes_shared(tile_base: Int32, lane: Int32, code: str):
    """Load and decode any FITQ 2.0 code ``fq0p5..fq6`` from SMEM to raw u8x4 ``(r0, r1)``."""
    kind2 = fitq2_kind(code)
    if fitq2_low_kind(kind2) is not None:
        return fitq2_low_lane_codes_shared(tile_base, lane, kind2)
    if kind2 in FITQ2_K8_KINDS:
        c_off, f_off = fitq2_k8_lane_offsets(lane, kind2)
        c0, c1, f0, f1 = fitq2_k8_load_shared(tile_base, c_off, f_off, kind2)
        consts = fitq2_k8_lane_consts(lane, kind2)
        return fitq2_k8_to_codes(c0, c1, f0, f1, consts, kind2)
    x0, x1, f0, f1 = fitq2_lane_states(tile_base, lane, kind2, global_tile=False)
    return fitq2_lane_codes(x0, x1, f0, f1, lane, kind2)


def fitq2_native_s8_shared(tile_base: Int32, lane: Int32, code: str):
    """Load and decode any FITQ 2.0 code ``fq0p5..fq6`` from SMEM to exact INT8x4 ``(h0, h1)``."""
    kind2 = fitq2_kind(code)
    if fitq2_low_kind(kind2) is not None:
        return fitq2_low_native_s8_shared(tile_base, lane, kind2)
    if kind2 in FITQ2_K8_KINDS:
        c_off, f_off = fitq2_k8_lane_offsets(lane, kind2)
        c0, c1, f0, f1 = fitq2_k8_load_shared(tile_base, c_off, f_off, kind2)
        consts = fitq2_k8_lane_consts(lane, kind2, lean=True)
        return fitq2_k8_to_s8x4x2(c0, c1, f0, f1, consts, kind2)
    x0, x1, f0, f1 = fitq2_lane_states(tile_base, lane, kind2, global_tile=False)
    r0, r1 = fitq2_lane_codes(x0, x1, f0, f1, lane, kind2)
    return fitq2_codes_to_s8x4x2(r0, r1, kind2)


@dsl_user_op
def fitq2_codes_to_half2x4(r0: Uint32, r1: Uint32, code: str, *, loc=None, ip=None):
    """Raw u8x4 ``q`` codes ``(r0, r1)`` to four exact FP16 pairs for ANY FITQ 2.0 code ``fq2..fq6``.

    ``fq6`` produces ``q - 120``; every other code produces ``2q - centre2``.
    """
    kind2 = fitq2_kind(code)
    if fitq2_low_kind(kind2) is not None:
        return fitq2_low_codes_to(r0, r1, kind2, "f16")
    spec = FITQ2_CODES[kind2]
    if kind2 == "fq6":
        kexp, kneg = 0x64646464, _half_const(120)
        doubled_in_u8, odd_sub = False, False
    elif spec.centre2 <= 127:
        kexp, kneg = 0x64646464, _half_const(spec.centre2)
        doubled_in_u8, odd_sub = True, False
    else:
        # fq5 (centre2=229) and fq5p5 (centre2=195): 2q exceeds u8, use FP16 2048 + 2*q.
        kexp, kneg = 0x68686868, (0xE800 | (spec.centre2 // 2)) * 0x10001
        doubled_in_u8, odd_sub = False, bool(spec.centre2 % 2)
    lines = [
        "{ .reg .b32 p, w, kexp, kneg;",
        f"mov.b32 kexp, {kexp:#x};",
        f"mov.b32 kneg, {kneg:#x};",
    ]
    for step in range(2):
        src = f"${4 + step}"
        if doubled_in_u8:
            lines.append(f"shl.b32 w, {src}, 1;")
            src_use = "w"
        else:
            src_use = src
        for pair, selector in enumerate((0x4140, 0x4342)):
            dst = 2 * step + pair
            lines += [
                f"prmt.b32 p, {src_use}, kexp, {selector:#x};",
                f"add.rn.f16x2 ${dst}, p, kneg;",
            ]
            if odd_sub:
                lines += ["mov.b32 p, 0xbc00bc00;", f"add.rn.f16x2 ${dst}, ${dst}, p;"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(r0).ir_value(loc=loc, ip=ip), Uint32(r1).ir_value(loc=loc, ip=ip)],
        "\n".join(lines + ["}"]),
        "=&r,=&r,=&r,=&r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


# ---------------------------------------------------------------------------
# Option-C A16 activation permutation & epilogue transpose helpers
# ---------------------------------------------------------------------------


@cute.jit
def fitq2_a16_permute_quad_f16x2(lo: Uint32, hi: Uint32, lane: Int32):
    """Permute 4 consecutive lanes' ``(lo=(4s,4s+1), hi=(4s+2,4s+3))`` FP16x2 pairs into
    ``FITQ2_A16_K_PERM = (0,1,4,5,8,9,12,13, 2,3,6,7,10,11,14,15)`` via 2 ``shfl.bfly``."""
    b1 = (lane & Int32(2)) != Int32(0)
    r1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1, lo, hi), offset=2)
    a1 = cutlass.select_(b1, r1, lo)
    b1_val = cutlass.select_(b1, hi, r1)
    b0 = (lane & Int32(1)) != Int32(0)
    r2 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0, a1, b1_val), offset=1)
    out_lo = cutlass.select_(b0, r2, a1)
    out_hi = cutlass.select_(b0, b1_val, r2)
    return out_lo, out_hi


@cute.jit
def fitq2_a16_unpermute_quad_f16x2(lo: Uint32, hi: Uint32, lane: Int32):
    """Inverse of :func:`fitq2_a16_permute_quad_f16x2`: ``FITQ2_A16_K_PERM`` -> natural order."""
    b0 = (lane & Int32(1)) != Int32(0)
    r1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0, lo, hi), offset=1)
    a1 = cutlass.select_(b0, r1, lo)
    b1_val = cutlass.select_(b0, hi, r1)
    b1 = (lane & Int32(2)) != Int32(0)
    r2 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1, a1, b1_val), offset=2)
    out_lo = cutlass.select_(b1, r2, a1)
    out_hi = cutlass.select_(b1, b1_val, r2)
    return out_lo, out_hi


@cute.jit
def fitq2_a16_permute_oct_f16x2(p0: Uint32, p1: Uint32, p2: Uint32, p3: Uint32, l16: Int32):
    """Permute 2 consecutive half-warp lanes' 8 FP16 elements ``(p0..p3)`` into
    ``FITQ2_A16_K_PERM`` via 2 ``shfl.bfly(offset=1)``."""
    odd = (l16 & Int32(1)) != Int32(0)
    r0 = cute.arch.shuffle_sync_bfly(cutlass.select_(odd, p0, p1), offset=1)
    r1 = cute.arch.shuffle_sync_bfly(cutlass.select_(odd, p2, p3), offset=1)
    out0 = cutlass.select_(odd, r0, p0)
    out1 = cutlass.select_(odd, r1, p2)
    out2 = cutlass.select_(odd, p1, r0)
    out3 = cutlass.select_(odd, p3, r1)
    return out0, out1, out2, out3


@cute.jit
def fitq2_ws_transpose_4_f16x2(
    w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, b0: Int32, b1: Int32
):
    """Option-C 4-lane quad transpose: input lane ``q`` holds ``(4q..4q+3, 16+4q..16+4q+3)`` as
    4 ``f16x2`` words; output lane ``q`` holds contiguous 8 columns ``8q..8q+7``."""
    t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w0, w2), offset=2)
    t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w1, w3), offset=2)
    u0 = cutlass.select_(b1 != Int32(0), t0, w0)
    u1 = cutlass.select_(b1 != Int32(0), t1, w1)
    u2 = cutlass.select_(b1 != Int32(0), w2, t0)
    u3 = cutlass.select_(b1 != Int32(0), w3, t1)
    t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), u0, u2), offset=1)
    t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), u1, u3), offset=1)
    r0 = cutlass.select_(b0 != Int32(0), t0, u0)
    r1 = cutlass.select_(b0 != Int32(0), t1, u1)
    r2 = cutlass.select_(b0 != Int32(0), u2, t0)
    r3 = cutlass.select_(b0 != Int32(0), u3, t1)
    return r0, r1, r2, r3


@cute.jit
def fitq2_s10_transpose_hi(p0: Uint32, p1: Uint32, b0: Int32, b1: Int32):
    """Option-C 4-lane S10 high-byte transpose: ``p0`` = cols ``4q..4q+3``, ``p1`` = cols
    ``16+4q..16+4q+3`` -> output ``(hi0, hi1)`` = cols ``8q..8q+3``, ``8q+4..8q+7`` (0 PRMT)."""
    r1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), p0, p1), offset=2)
    u0 = cutlass.select_(b1 != Int32(0), r1, p0)
    u1 = cutlass.select_(b1 != Int32(0), p1, r1)
    r2 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), u0, u1), offset=1)
    hi0 = cutlass.select_(b0 != Int32(0), r2, u0)
    hi1 = cutlass.select_(b0 != Int32(0), u1, r2)
    return hi0, hi1
