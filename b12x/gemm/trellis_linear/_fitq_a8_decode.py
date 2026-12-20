"""Opt-in INT8 (``s8 x s8`` IMMA) token decode for the dense FITQ 2.0 kernels (#1057 part A, TJ Ask #332).

Additive: a separate route next to the exact A16 decode (:mod:`._fitq_decode`, :mod:`._sm120_decode`), which it never
replaces. Rows ``1..64``, SM120 and SM121 from one source. Codes ``fq2 .. fq6`` (half steps included) and ``plain8``;
the dense payloads exist for ``fq4`` (``fitq_t4``), ``fq4p5``, ``fq5``, ``fq5p5``, ``fq6`` (``fitq_q4k6``) and
``plain8``, read as staged by the loader (fq6 word interleave, plain8 lane order, the rest planar as stored).

Math (FORMAT_2_DEV sections 2.2 and 4):

- Weights are the decoded codes as INT8, no transform: ``q`` for ``fq2 .. fq4p5`` (``q <= 57``) and ``q ^ 0x80``
  (``q - 128``) for ``fq5``, ``fq5p5``, ``fq6`` and ``plain8``, whose centre becomes ``centre - 128`` (plain8: 0).
- Activations are quantised per ``(token, K128 block)`` on every decode step, in FP32 with the spec's operation order:
  ``amax = max(max |x|, 1e-8)``, ``a = rne(fl(x * fl(127 / amax)))``, ``scale = fl(amax / 127)``. The block scale
  times the ABI's ``input_block_scales[kb]`` is the block factor ``s[t, kb]``.
- Factored-centre epilogue: ``y[t, n] = (sum_kb s[t, kb] * acc[t, kb, n] - centre * S[t]) * fl(srow[n] * unit)``
  with ``acc`` the exact INT32 block dot products and ``S[t] = sum_kb s[t, kb] * sum_k a[t, k]``.

FP32 operation order (the bitwise contract; it depends on the shape only, never on the row count):

- ``S[t]``: lane ``j`` of one warp chains ``fma(s[t, kb], fl(sum_a[t, kb]), .)`` over ``kb = j, j + 32, ...``
  ascending from 0; then five butterfly rounds ``v = v + v[lane ^ 2^i]``, ``i = 0..4``.
- ``T[t, n, split]`` (K1024 split = blocks ``8*split .. 8*split + 7``): ``fma(fl(acc), s[t, kb], .)`` ascending
  from 0 within the split; ``sum = ((0 + T_0) + T_1) + ...``; ``v = fma(-centre, S[t], sum)`` (skipped when the
  centre is 0); ``y = v * fl(fl(srow[n]) * unit)`` (plain8: ``v * srow[n]``).

Kernels. ``quantize`` (one CTA per token, one warp per K128 block) writes the scratch: INT8 activations, the block
factors ``s`` and ``S``. ``gemm`` puts the weights on the IMMA A side (``m16`` = one output tile, 16 outputs) and
the tokens on the B side (``n8``): rows <= 8 issue one ``m16n8k32`` per K32 (half the A16 MMA count) and every 8
more rows one more. A lane's FITQ 2.0 step words are its A registers with no shuffle: ``a0`` / ``a1`` = tile ``2j``
half 0 / half 1 (outputs ``2g`` / ``2g + 1``; plain8 ``g`` / ``g + 8``), ``a2`` / ``a3`` = tile ``2j + 1``.
Its B registers are the token's natural input bytes ``4c .. 4c+3`` and ``16 + 4c ..`` of the K32 step; the
quantizer stores each 128-byte block in lane order (word ``8c + i`` = natural bytes ``16i + 4c .. +3``), so a lane reads a token's block with two 16-byte
loads. One CTA owns one N16 tile with ``splits * b_sub`` warps; sub-warps hand their raw INT32 block sums to the
split's first warp through shared memory, which keeps the ascending chain.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    ld_global_nc_u32,
    ld_shared_f32,
    ld_shared_i32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_f32,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_u32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value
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
)
from ._fitq_a8 import _bf16x2_to_f32x2, _dp4a_s8_ones, _fmax_abs_f32, _fmax_f32
from ._fitq_srow import load_srow_one, load_srow_pair
from ._native import _kernel_rows, _ld_l2_v2_off_pf, _ld_ring_v4_u32_offset, add_rn_f32, fma_rn_f32

A8D_CODES = ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", FITQ2_PLAIN8)
A8D_WIDE = ("fq5", "fq5p5", "fq6", FITQ2_PLAIN8)
A8D_MAX_ROWS = 64
A8D_BUCKETS = (8, 16, 32, 48, 64)
A8D_AMAX_FLOOR = 1e-8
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


def a8d_centre(kind: str) -> float:
    """Centre of the INT8 weights: the code's centre, minus 128 for the wide codes (plain8: 0)."""
    if kind == FITQ2_PLAIN8:
        return 0.0
    centre = FITQ2_CODES[kind].centre2 / 2
    return centre - 128.0 if kind in A8D_WIDE else centre


def a8d_unit_bits(kind: str):
    """FP32 bits of the full code unit (plain8: None, the factor is ``srow``)."""
    return None if kind == FITQ2_PLAIN8 else FITQ2_CODES[kind].unit_bits


def a8d_tile_bytes(kind: str) -> int:
    return 256 if kind == FITQ2_PLAIN8 else 4 * FITQ2_CODES[kind].words


def a8d_rows_pad(max_rows: int) -> int:
    """Token stride of the scratch tables: the largest decode bucket a program launches."""
    return next(b for b in A8D_BUCKETS if b >= max_rows)


def _align256(v: int) -> int:
    return (v + 255) // 256 * 256


def a8d_scratch_layout(max_rows: int, k: int):
    """``(aq, asc, s, total)`` byte offsets: INT8 activations ``[rows_pad, K]`` (lane order per block), block factors
    F32 ``[K/128, rows_pad]``, ``S`` F32 ``[rows_pad]``."""
    r = a8d_rows_pad(max_rows)
    asc = _align256(r * k)
    s = asc + _align256((k // 128) * r * 4)
    return 0, asc, s, s + _align256(r * 4)


def a8d_scratch_bytes(max_rows: int, k: int) -> int:
    return a8d_scratch_layout(max_rows, k)[3]


def a8d_route_smem_bytes(splits: int, tb_n: int, b_sub: int) -> int:
    """Shared memory of a GEMM CTA: raw INT32 block-sum slots of sub-warps 1.. (``b_sub > 1``) plus the FP32 split
    totals of splits 1.., ``tb_n * 512`` bytes each (16-byte minimum)."""
    raw = splits * (8 - 8 // b_sub) if b_sub > 1 else 0
    return max(64, (raw + splits - 1) * tb_n * 512)


def _pick_b_sub(splits: int, tb_n: int, target: int) -> int:
    """Sub-warps per K1024 split: up to ``target`` warps per CTA, within the shared-memory budget."""
    for b in (8, 4, 2):
        if splits * b <= max(target, splits) and a8d_route_smem_bytes(splits, tb_n, b) <= _SMEM_BUDGET:
            return b
    return 1


def _table_b_sub(splits: int, tb_n: int, n_tiles: int, sm121: bool):
    """Measured sub-warp counts for rows <= 16 (#1057 route sweeps, RTX PRO 6000 at 425 W and GB10); None: the
    shared-memory rule with up to 8 warps."""
    if tb_n == 1:
        if splits <= 2:
            return 8 if sm121 else 2
        return 4 if splits <= 4 else 1
    if tb_n == 2:
        if splits <= 2:
            return 8 if sm121 else 2
        if splits <= 4:
            return 4 if not sm121 and n_tiles * splits <= 1024 else 1
        return 1
    return None


def a8d_routes(k: int, n: int = 0, *, sm121: bool = False, targets=None):
    """``(rows bucket, 8-token blocks, b_sub)`` per decode bucket. ``targets`` (warps-per-CTA caps per bucket)
    replaces the measured table, for sweeps. Routes never change the bits."""
    splits = (k + 1023) // 1024
    routes = []
    for i, rows in enumerate(A8D_BUCKETS):
        tb_n = (rows + 7) // 8
        b = None if targets is not None else _table_b_sub(splits, tb_n, n // 16, sm121)
        if b is None:
            b = _pick_b_sub(splits, tb_n, targets[i] if targets is not None else 8)
        routes.append((rows, tb_n, b))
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
    r0, r1 = fitq2_lane_codes(*fitq2_lane_states(tile_ptr, lane, kind, global_tile=True), lane, kind)
    if kind in A8D_WIDE:
        sign = Uint32(0x80808080)
        return r0 ^ sign, r1 ^ sign
    return r0, r1


class Fitq2A8Decode:
    """INT8 IMMA decode (rows 1..64) of one dense FITQ 2.0 projection: ``quantize`` then ``gemm``."""

    def __init__(self, k: int, n: int, codebook: str, *, sharded_side: int = 1, max_rows: int = A8D_MAX_ROWS,
                 fitq_srow_bytes: int = 2, routes=None):
        self.kind = a8d_kind(codebook)
        if k % 128 or n % 16 or k <= 0 or n <= 0:
            raise ValueError(f"INT8 decode needs K % 128 == 0 and N % 16 == 0, got K={k}, N={n}")
        if sharded_side not in (1, 2) or n % 128:
            raise ValueError("INT8 decode needs sharded side 1 or 2 and N % 128 == 0")
        if not 0 < max_rows <= A8D_MAX_ROWS:
            raise ValueError(f"INT8 decode supports max_rows 1..{A8D_MAX_ROWS}")
        if fitq_srow_bytes not in (2, 4):
            raise ValueError("fitq_srow_bytes must be 2 or 4")
        self.k, self.n = int(k), int(n)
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
        self.srow_bytes = fitq_srow_bytes
        self.centre = a8d_centre(self.kind)
        self.unit_bits = a8d_unit_bits(self.kind)
        self.split_code = self.kind in ("fq4", "fq6")
        self.plain8 = self.kind == FITQ2_PLAIN8
        self.n_words = 4 if self.split_code else 2
        self.dense_id = _DENSE_ID.get(self.kind)
        self.aq_off, self.asc_off, self.s_off, self.scratch_bytes = a8d_scratch_layout(self.max_rows, self.k)
        self.q_warps = min(16, self.nkb)
        self.q_iters = (self.nkb + self.q_warps - 1) // self.q_warps
        if routes is None:
            from ._sm120_decode import resolve_target_cc
            routes = a8d_routes(self.k, self.n, sm121=resolve_target_cc() == (12, 1))
        routes = tuple(routes)
        # Buckets up to the first that holds max_rows.
        self.routes = tuple(r for i, r in enumerate(routes) if i == 0 or routes[i - 1][0] < self.max_rows)
        for rows, tb_n, b_sub in self.routes:
            smem = a8d_route_smem_bytes(self.splits, tb_n, b_sub)
            if smem > A8D_SMEM_LIMIT:
                raise ValueError(
                    f"INT8 decode K={self.k} max_rows={self.max_rows}: the {rows}-row route (b_sub={b_sub}) needs "
                    f"{smem} B of shared memory per CTA for its {self.splits} K1024 split totals, over the "
                    f"{A8D_SMEM_LIMIT} B limit; use a smaller max_rows or K")
            if self.splits * b_sub > 32:
                raise ValueError(f"INT8 decode K={self.k}: the {rows}-row route has {self.splits * b_sub} warps (> 32)")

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
    def _quantize_block(self, x_row: Int64, row: Int32, kb: Int32, lane: Int32, scales_ptr: Int64,
                        aq_ptr: Int64, asc_ptr: Int64, sm_asc: Int32, sm_sa: Int32):
        """One warp quantizes block ``kb`` of a token. Lane ``p`` = ``8c + i`` owns natural bytes ``16i + 4c .. +3``
        (``i = p & 7``, ``c = p >> 3``) and stores them at word ``p`` of the block."""
        i = lane & Int32(7)
        c = lane >> Int32(3)
        blk = x_row + kb.to(Int64) * Int64(256)
        # Producer order: u32 j of a 16-wide chunk holds naturals FITQ2_A16_K_PERM[2j], [2j + 1], so naturals
        # 4c, 4c+1 of chunk i are u32 8i + c and 4c+2, 4c+3 are u32 8i + 4 + c.
        u0 = ld_global_nc_u32(blk + ((i * Int32(8) + c) * Int32(4)).to(Int64))
        u1 = ld_global_nc_u32(blk + ((i * Int32(8) + Int32(4) + c) * Int32(4)).to(Int64))
        f0, f1 = _bf16x2_to_f32x2(u0)
        f2, f3 = _bf16x2_to_f32x2(u1)
        amax = _fmax_abs_f32(Float32(0.0), f0)
        amax = _fmax_abs_f32(amax, f1)
        amax = _fmax_abs_f32(amax, f2)
        amax = _fmax_abs_f32(amax, f3)
        for si in cutlass.range_constexpr(5):
            amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
        amax = _fmax_f32(amax, Float32(A8D_AMAX_FLOOR))
        inv = _div_rn_f32(Float32(127.0), amax)
        word = _quant4_s8(f0, f1, f2, f3, inv)
        st_global_u32(aq_ptr + row.to(Int64) * Int64(self.k) + (kb * Int32(128) + lane * Int32(4)).to(Int64), word)
        sa = _dp4a_s8_ones(word, Int32(0))
        for si in cutlass.range_constexpr(5):
            sa = sa + cute.arch.shuffle_sync_bfly(sa, offset=1 << si)
        if lane == Int32(0):
            s_blk = _div_rn_f32(amax, Float32(127.0))
            s_blk = _mul_rn_f32(s_blk, _side_value(scales_ptr, kb))
            st_global_f32(asc_ptr + (kb * Int32(self.rows_pad) + row).to(Int64) * Int64(4), s_blk)
            st_shared_f32(sm_asc + kb * Int32(4), s_blk)
            st_shared_i32(sm_sa + kb * Int32(4), sa)

    @cute.jit
    def _quantize_rows(self, x_ptr: Int64, scales_ptr: Int64, scratch: cute.Tensor, rows: Int32):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        row = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(2 * self.nkb))
        sm_asc = shared_ptr_to_u32(storage.smem.data_ptr())
        sm_sa = sm_asc + Int32(4 * self.nkb)
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        s_ptr = sc_base + Int64(self.s_off)
        while row < rows:
            x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
            for it in cutlass.range_constexpr(self.q_iters):
                kb = warp + Int32(it * self.q_warps)
                if cutlass.const_expr((it + 1) * self.q_warps <= self.nkb):
                    self._quantize_block(x_row, row, kb, lane, scales_ptr, aq_ptr, asc_ptr, sm_asc, sm_sa)
                else:
                    if kb < Int32(self.nkb):
                        self._quantize_block(x_row, row, kb, lane, scales_ptr, aq_ptr, asc_ptr, sm_asc, sm_sa)
            cute.arch.sync_threads()
            if warp == Int32(0):
                acc = Float32(0.0)
                for it in cutlass.range_constexpr((self.nkb + 31) // 32):
                    kb = lane + Int32(32 * it)
                    if cutlass.const_expr((it + 1) * 32 <= self.nkb):
                        acc = fma_rn_f32(ld_shared_f32(sm_asc + kb * Int32(4)),
                                         _cvt_f32_s32(ld_shared_i32(sm_sa + kb * Int32(4))), acc)
                    else:
                        if kb < Int32(self.nkb):
                            acc = fma_rn_f32(ld_shared_f32(sm_asc + kb * Int32(4)),
                                             _cvt_f32_s32(ld_shared_i32(sm_sa + kb * Int32(4))), acc)
                for si in cutlass.range_constexpr(5):
                    acc = add_rn_f32(acc, cute.arch.shuffle_sync_bfly(acc, offset=1 << si))
                if lane == Int32(0):
                    st_global_f32(s_ptr + row.to(Int64) * Int64(4), acc)
            if row + step < rows:
                cute.arch.sync_threads()
            row += step

    @cute.kernel
    def quantize(self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor, rows: Int32,
                 rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        """Rotated BF16 ``X[rows, K]`` in the A16 producer order (the A16 decode ABI) to the INT8 scratch."""
        # The GEMM may launch now: it streams weights until its griddepcontrol.wait (full completion of this grid).
        cute.arch.griddepcontrol_launch_dependents()
        rows = _kernel_rows(rows, live_rows_ptr)
        self._quantize_rows(inputs[rotation_id], scales.iterator.toint(), scratch, rows)


    # ------------------------------------------------------------------ 2. INT8 GEMM
    @cute.jit
    def _srow_pair(self, srow_ptr: Int64, col0: Int32, g: Int32):
        """Row factors of the lane's MMA rows ``g`` / ``g + 8``: outputs ``2g``, ``2g + 1`` (fq codes), ``g``,
        ``g + 8`` (plain8: the loader re-tile keeps MC's n order)."""
        if cutlass.const_expr(self.plain8):
            return (load_srow_one(srow_ptr, col0 + g, self.srow_bytes),
                    load_srow_one(srow_ptr, col0 + g + Int32(8), self.srow_bytes))
        return load_srow_pair(srow_ptr, col0 + g * Int32(2), self.srow_bytes)

    @cute.jit
    def _st_out(self, addr: Int64, v0: Float32, v1: Float32):
        """One token's two outputs of the lane (:meth:`_srow_pair` columns)."""
        if cutlass.const_expr(self.plain8):
            st_global_f32(addr, v0)
            st_global_f32(addr + Int64(32), v1)
        else:
            st_global_v2_f32(addr, v0, v1)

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
    def _prefetch(self, split: Int32, sub: Int32, bps: cutlass.Constexpr, b_local: Int32, nb: Int32,
                  n16_sub: Int32, w_base: Int64, w_base_f: Int64, policy):
        """Raw words of the warp's block ``b_local`` (kb clamped in range; planar codes load in the decode)."""
        u_buf = cute.make_rmem_tensor((8, self.n_words), Uint32)
        if cutlass.const_expr(self.split_code or self.plain8):
            kb = min(split * Int32(8) + sub * Int32(bps) + b_local, Int32(self.nkb - 1))
            off = self._tile_off(kb, nb, n16_sub)
            self._load_weights(u_buf, w_base + off, w_base_f + off, policy)
        return u_buf

    @cute.jit
    def _prefetch_act(self, split: Int32, sub: Int32, bps: cutlass.Constexpr, b_local: Int32, g: Int32, last: Int32,
                      lane: Int32, aq_ptr: Int64, asc_ptr: Int64, tb_n: cutlass.Constexpr):
        """The INT8 activations (B registers) and block factors of the warp's block ``b_local`` (kb clamped in range).
        Behind ``griddepcontrol.wait``."""
        kb = min(split * Int32(8) + sub * Int32(bps) + b_local, Int32(self.nkb - 1))
        xs = cute.make_rmem_tensor((tb_n, 8), Uint32)
        sc = cute.make_rmem_tensor((tb_n, 2), Float32)
        for tb in cutlass.range_constexpr(tb_n):
            tok = min(Int32(tb * 8) + g, last)
            a_ptr = aq_ptr + tok.to(Int64) * Int64(self.k) + kb.to(Int64) * Int64(128)
            xs[tb, 0], xs[tb, 1], xs[tb, 2], xs[tb, 3] = _ld_dep_v4(a_ptr)
            xs[tb, 4], xs[tb, 5], xs[tb, 6], xs[tb, 7] = _ld_dep_v4(a_ptr + Int64(16))
            sc[tb, 0], sc[tb, 1] = self._block_scales(asc_ptr, kb, tb, lane)
        return xs, sc

    @cute.jit
    def _block_scales(self, asc_ptr: Int64, kb: Int32, tb: int, lane: Int32):
        """Block factors of the lane's tokens ``8tb + 2c`` and ``8tb + 2c + 1``."""
        tok = Int32(tb * 8) + (lane & Int32(3)) * Int32(2)
        s0, s1 = _ld_dep_v2(asc_ptr + (kb * Int32(self.rows_pad) + tok).to(Int64) * Int64(4))
        return u32_as_f32(s0), u32_as_f32(s1)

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
    def _block(self, total: cute.Tensor, u_cur: cute.Tensor, xs: cute.Tensor, sc: cute.Tensor, b_local: Int32,
               split: Int32, sub: Int32, nb: Int32, n16_sub: Int32, lane: Int32, consts, payload_ptr: Int64,
               smem_lane: Int32, tb_n: cutlass.Constexpr, b_sub: cutlass.Constexpr):
        """One K128 block of the warp: IMMA over its tokens, then the block factor (sub 0) or a shared slot."""
        bps = 8 // b_sub
        magic = Uint32(A8_MAGIC_BITS)
        kb = split * Int32(8) + sub * Int32(bps) + b_local
        if kb < Int32(self.nkb):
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
                    slot = split * Int32(8 - bps) + (sub - Int32(1)) * Int32(bps) + b_local
                    for tb in cutlass.range_constexpr(tb_n):
                        st_shared_v4_u32(smem_lane + (slot * Int32(tb_n) + Int32(tb)) * Int32(512),
                                         acc[tb, 0], acc[tb, 1], acc[tb, 2], acc[tb, 3])

    @cute.kernel
    def gemm(self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor, rows: Int32,
             tb_n: cutlass.Constexpr, b_sub: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split = warp // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else warp
        bps = 8 // b_sub
        raw_slots = self.splits * (8 - bps) if b_sub > 1 else 0
        slot_bytes = tb_n * 512
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_storage(a8d_route_smem_bytes(self.splits, tb_n, b_sub) // 4))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(16)
        t_base = smem_lane + Int32(raw_slots * slot_bytes)

        g = lane >> Int32(2)
        c = lane & Int32(3)
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_bases(payload_ptr, lane)
        consts = fitq2_lane_consts(lane, self.dense_id) if cutlass.const_expr(self.split_code) else None
        policy = weight_stream_policy(Int32(1))
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off) + (c * Int32(32)).to(Int64)
        asc_ptr = sc_base + Int64(self.asc_off)
        s_ptr = sc_base + Int64(self.s_off)
        n_tiles = self.n // 16
        pipeline = (self.split_code or self.plain8) and bps > 1 and tb_n <= 2

        if rows > Int32(0):
            last = rows - Int32(1)
            while task < Int32(n_tiles):
                nb = task >> Int32(3)
                n16_sub = task & Int32(7)
                total = cute.make_rmem_tensor((tb_n, 4), Float32)
                total.fill(Float32(0.0))
                # The epilogue's row factors are static payload: load them first.
                fa, fb = self._srow_pair(payload_ptr + Int64(self.row_scale_offset), task * Int32(16), g)
                if cutlass.const_expr(pipeline):
                    # Unrolled; the next block's weights, activations and factors load before this block's math.
                    u_cur = self._prefetch(split, sub, bps, Int32(0), nb, n16_sub, w_base, w_base_f, policy)
                    # The quantizer's scratch is visible from here (programmatic dependent launch).
                    cute.arch.griddepcontrol_wait()
                    xs, sc = self._prefetch_act(split, sub, bps, Int32(0), g, last, lane, aq_ptr, asc_ptr, tb_n)
                    for b_local in cutlass.range_constexpr(bps):
                        u_next, xs_next, sc_next = u_cur, xs, sc
                        if cutlass.const_expr(b_local + 1 < bps):
                            u_next = self._prefetch(split, sub, bps, Int32(b_local + 1), nb, n16_sub, w_base,
                                                    w_base_f, policy)
                            xs_next, sc_next = self._prefetch_act(split, sub, bps, Int32(b_local + 1), g, last, lane,
                                                                  aq_ptr, asc_ptr, tb_n)
                        self._block(total, u_cur, xs, sc, Int32(b_local), split, sub, nb, n16_sub, lane, consts,
                                    payload_ptr, smem_lane, tb_n, b_sub)
                        u_cur, xs, sc = u_next, xs_next, sc_next
                else:
                    for b_local in cutlass.range(bps, unroll=1):
                        u_cur = self._prefetch(split, sub, bps, b_local, nb, n16_sub, w_base, w_base_f, policy)
                        cute.arch.griddepcontrol_wait()
                        xs, sc = self._prefetch_act(split, sub, bps, b_local, g, last, lane, aq_ptr, asc_ptr, tb_n)
                        self._block(total, u_cur, xs, sc, b_local, split, sub, nb, n16_sub, lane, consts,
                                    payload_ptr, smem_lane, tb_n, b_sub)

                # Loads behind the CTA barriers, issued before them: the split's remaining block factors (sub 0)
                # and the epilogue's S (warp 0, after its griddepcontrol.wait above).
                rem = 8 - bps
                early = b_sub > 1 and rem * tb_n <= 16
                rsc = cute.make_rmem_tensor((max(1, rem) if early else 1, tb_n, 2), Float32)
                if cutlass.const_expr(early):
                    if sub == Int32(0):
                        for b_rem in cutlass.range_constexpr(rem):
                            kb_rem = min(split * Int32(8) + Int32(bps + b_rem), Int32(self.nkb - 1))
                            for tb in cutlass.range_constexpr(tb_n):
                                rsc[b_rem, tb, 0], rsc[b_rem, tb, 1] = self._block_scales(asc_ptr, kb_rem, tb, lane)
                sv = cute.make_rmem_tensor((tb_n, 2), Float32)
                if cutlass.const_expr(self.centre != 0.0):
                    if warp == Int32(0):
                        for tb in cutlass.range_constexpr(tb_n):
                            t0 = Int32(tb * 8) + c * Int32(2)
                            v0, v1 = _ld_dep_v2(s_ptr + t0.to(Int64) * Int64(4))
                            sv[tb, 0], sv[tb, 1] = u32_as_f32(v0), u32_as_f32(v1)

                if cutlass.const_expr(b_sub > 1):
                    cute.arch.sync_threads()
                    if sub == Int32(0):
                        for b_rem in cutlass.range_constexpr(rem):
                            kb_rem = split * Int32(8) + Int32(bps + b_rem)
                            slot_addr = smem_lane + ((split * Int32(rem) + Int32(b_rem)) * Int32(tb_n)) * Int32(512)
                            if cutlass.const_expr(self.k % 1024 == 0):
                                for tb in cutlass.range_constexpr(tb_n):
                                    r0, r1, r2, r3 = _ld_ring_v4_u32_offset(slot_addr, tb * 512)
                                    if cutlass.const_expr(early):
                                        s0, s1 = rsc[b_rem, tb, 0], rsc[b_rem, tb, 1]
                                    else:
                                        s0, s1 = self._block_scales(asc_ptr, kb_rem, tb, lane)
                                    self._rescale(total, r0, r1, r2, r3, s0, s1, tb)
                            else:
                                if kb_rem < Int32(self.nkb):
                                    for tb in cutlass.range_constexpr(tb_n):
                                        r0, r1, r2, r3 = _ld_ring_v4_u32_offset(slot_addr, tb * 512)
                                        if cutlass.const_expr(early):
                                            s0, s1 = rsc[b_rem, tb, 0], rsc[b_rem, tb, 1]
                                        else:
                                            s0, s1 = self._block_scales(asc_ptr, kb_rem, tb, lane)
                                        self._rescale(total, r0, r1, r2, r3, s0, s1, tb)

                if cutlass.const_expr(self.splits > 1):
                    if sub == Int32(0) and split > Int32(0):
                        for tb in cutlass.range_constexpr(tb_n):
                            st_shared_v4_u32(t_base + ((split - Int32(1)) * Int32(tb_n) + Int32(tb)) * Int32(512),
                                             _f32_bits(total[tb, 0]), _f32_bits(total[tb, 1]),
                                             _f32_bits(total[tb, 2]), _f32_bits(total[tb, 3]))
                    cute.arch.sync_threads()

                if warp == Int32(0):
                    out0 = task * Int32(16) + (g if cutlass.const_expr(self.plain8) else g * Int32(2))
                    if cutlass.const_expr(self.unit_bits is not None):
                        unit = u32_as_f32(Uint32(self.unit_bits))
                        fa = _mul_rn_f32(fa, unit)
                        fb = _mul_rn_f32(fb, unit)
                    o_col = output.iterator.toint() + out0.to(Int64) * Int64(4)
                    for tb in cutlass.range_constexpr(tb_n):
                        sums = cute.make_rmem_tensor((4,), Float32)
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
                        if t0 < rows:
                            self._st_out(o_col + t0.to(Int64) * Int64(self.n * 4),
                                         _mul_rn_f32(sums[0], fa), _mul_rn_f32(sums[2], fb))
                        if t0 + Int32(1) < rows:
                            self._st_out(o_col + (t0 + Int32(1)).to(Int64) * Int64(self.n * 4),
                                         _mul_rn_f32(sums[1], fa), _mul_rn_f32(sums[3], fb))

                if task + step < Int32(n_tiles):
                    cute.arch.sync_threads()
                task += step

    # ------------------------------------------------------------------ launch
    @cute.jit
    def _launch_gemm(self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor, rows: Int32,
                     cta_limit: Int32, stream: cuda.CUstream, route: cutlass.Constexpr,
                     live_rows_ptr: cute.Pointer | None = None):
        _, tb_n, b_sub = route
        self.gemm(scratch, payload, output, rows, tb_n, b_sub, live_rows_ptr).launch(
            grid=(min(Int32(self.n // 16), cta_limit), 1, 1), block=(32 * self.splits * b_sub, 1, 1), stream=stream,
            use_pdl=True)

    @cute.jit
    def launch_gemm(self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor, rows: Int32,
                    cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None,
                    index: cutlass.Constexpr = 0):
        """The bucket of ``rows`` (exact rows, or the live program's bucket rows)."""
        if cutlass.const_expr(index == len(self.routes) - 1):
            self._launch_gemm(scratch, payload, output, rows, cta_limit, stream, self.routes[index], live_rows_ptr)
        else:
            if rows <= Int32(self.routes[index][0]):
                self._launch_gemm(scratch, payload, output, rows, cta_limit, stream, self.routes[index],
                                  live_rows_ptr)
            else:
                self.launch_gemm(scratch, payload, output, rows, cta_limit, stream, live_rows_ptr, index + 1)

    @cute.jit
    def __call__(self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
                 output: cute.Tensor, rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                 rotations: cutlass.Constexpr = 1, live_rows_ptr: cute.Pointer | None = None):
        """A16 decode ABI with ``scratch`` in place of ``partial``: rotated producer-order BF16 inputs."""
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) \
                and rotation_id < Int32(rotations) and cta_limit > Int32(0):
            self.quantize(inputs, scales, scratch, rows, rotation_id, live_rows_ptr).launch(
                grid=(min(rows, cta_limit), 1, 1), block=(32 * self.q_warps, 1, 1), stream=stream)
            self.launch_gemm(scratch, payload, output, rows, cta_limit, stream, live_rows_ptr)


@dsl_user_op
def _f32_bits(v: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(T.i32(), [Float32(v).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,f",
                                  has_side_effects=False, is_align_stack=False,
                                  asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))
