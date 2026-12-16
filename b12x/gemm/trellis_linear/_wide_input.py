"""Input rotations wider than 128: ``x -> H_R(F32(x) * F32(suh)) / sqrt(R)`` per ``R``-wide block of K.

``H_R`` is the natural-order Sylvester Hadamard matrix, ``R`` a power of two in 256..4096 that divides K. With
``m = R / 128``, ``H_R = H_m (x) H_128``: the signs, then an ``m``-point butterfly across the 128-wide blocks at each
of the 128 positions (scaled by ``1 / sqrt(m)``), then the normalized H128 inside every block. Every operation is
F32; the first rounding is the epilogue's:

- ``"bf16"`` / ``"f16"``: the rotated row, as ``trellis_input`` and the fused K8 ingress store it.
- ``"a8"`` / ``"a8_t6"``: INT8 per ``(row, K128 block)`` in IMMA order with its scale (and the ``fitq_t6`` row bias),
  as ``FitqPrefillA8.h128_quantize_a8_k128`` stores it. The INT8 blocks stay 128 wide.
- ``"mix"``: BF16 of the butterfly alone, without H128. A kernel that applies H128 with signs of one to this row
  computes the ``R``-wide rotation, with this one extra BF16 rounding.

Round 2 architecture (100% aligned sector coalescing, zero bank conflicts, zero spills):
- ``"mix"`` (routed mix, zero SMEM, zero barriers):
  - Small rows: 8-stripe 128-bit ``v4_u32`` (32B aligned sector per pair of lanes, FFMA warp shuffles).
  - Medium rows: 4-stripe 64-bit ``v2_u32`` (64B = 2 aligned sectors per 8 lanes, only 2 FFMA shuffles) +
    SM121 128B coalesced half-row path for ``R=4096 m=64``.
  - Large rows (``m > 64``): 256B-coalesced streaming rows with arch-tuned warp count and ``st.global.cs``
    evict-first stores (preventing L2 eviction of ``x`` on GB10 24 MiB L2 and SM120 R=2048).
- Full ``H_R`` for ``R in (2048, 4096)``:
  - Ultra-low-latency ``R=2048`` decode (``m <= 4``, non-live BF16/F16): zero-SMEM, zero-barrier 1-warp/block
    FFMA pairwise tree (``wide_block1w_kernel``).
  - Decode (``m <= 64`` / live / ``R=4096`` / ``t6``): 8-warp 100% 32B sector-coalesced ``v4_u32`` CTA with
    0-bank-conflict XOR-swizzled FP32 SMEM transpose (``wide_cta8_sec_kernel``).
  - Prefill (``m > 64``): 8-warp 4-stripe ``v2_u32`` CTA with 0-bank-conflict XOR-swizzled SMEM transpose
    (``wide_stripe4_kernel``) for peak DRAM streaming throughput on BF16 and A8.
- Full ``H_R`` for ``R in (256, 512, 1024)``: zero-SMEM parallel-group warp kernels.

Every output value depends strictly on its own row alone (bitwise row-count and ``cta_limit`` invariant) and uses
64-bit row-stride addressing throughout.
"""
from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cuda.bindings import driver as cuda
from cutlass import Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_f32,
    u32_as_f32,
)
from b12x._lib.live_rows import load_live_rows
from b12x.integration.cuteafd.pointwise import _fma, _mul
from b12x.moe._shared.kernels.w4a16.ws_a8 import f32x4_to_s8x4, prmt_b32

BLOCK = 128
MAX_ROTATION = 4096
EPILOGUES = ("bf16", "f16", "a8", "a8_t6", "mix")


def check_rotation(features: int, rotation: int) -> int:
    """``rotation`` when a K-wide input can rotate in blocks of it: 128, or a wide block this module runs."""
    if type(rotation) is not int or rotation < BLOCK or rotation > MAX_ROTATION or rotation & (rotation - 1) \
            or features % rotation:
        raise ValueError(f"an input rotation is a power of two in {BLOCK}..{MAX_ROTATION} that divides the "
                         f"{features} input features, not {rotation!r}")
    return rotation


@dsl_user_op
def _st_shared_v4_f32(
    smem_addr: Int32, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(smem_addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_cs_v2_u32(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v4_u32(
    addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _sign_f32_for_bit(lane_idx: Int32, bit_pos: cutlass.Constexpr) -> Float32:
    """Return -1.0f if bit ``bit_pos`` of ``lane_idx`` is 1, else +1.0f (2 integer ops)."""
    shift = 31 - int(bit_pos)
    sign_bit = (lane_idx & Int32(1 << int(bit_pos))) << Int32(shift)
    return u32_as_f32(Uint32(0x3F800000) | Uint32(sign_bit))


@cute.jit
def _shfl_bfly_8_shifted(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    v4: Float32, v5: Float32, v6: Float32, v7: Float32,
    lane: Int32, bit_start: cutlass.Constexpr, stages: cutlass.Constexpr,
):
    """Unscaled natural-order Sylvester butterfly across ``2^stages`` lanes starting at ``bit_start``."""
    for s in cutlass.range_constexpr(stages):
        bp = int(bit_start) + s
        st = 1 << bp
        sgn = _sign_f32_for_bit(lane, bp)
        p0 = cute.arch.shuffle_sync_bfly(v0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(v1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(v2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(v3, offset=st)
        p4 = cute.arch.shuffle_sync_bfly(v4, offset=st)
        p5 = cute.arch.shuffle_sync_bfly(v5, offset=st)
        p6 = cute.arch.shuffle_sync_bfly(v6, offset=st)
        p7 = cute.arch.shuffle_sync_bfly(v7, offset=st)
        v0 = _fma(v0, sgn, p0)
        v1 = _fma(v1, sgn, p1)
        v2 = _fma(v2, sgn, p2)
        v3 = _fma(v3, sgn, p3)
        v4 = _fma(v4, sgn, p4)
        v5 = _fma(v5, sgn, p5)
        v6 = _fma(v6, sgn, p6)
        v7 = _fma(v7, sgn, p7)
    return v0, v1, v2, v3, v4, v5, v6, v7


@cute.jit
def _shfl_bfly_4_shifted(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    lane: Int32, bit_start: cutlass.Constexpr, stages: cutlass.Constexpr,
):
    """Unscaled natural-order Sylvester butterfly across ``2^stages`` lanes for 4 independent columns."""
    for s in cutlass.range_constexpr(stages):
        bp = int(bit_start) + s
        st = 1 << bp
        sgn = _sign_f32_for_bit(lane, bp)
        p0 = cute.arch.shuffle_sync_bfly(v0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(v1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(v2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(v3, offset=st)
        v0 = _fma(v0, sgn, p0)
        v1 = _fma(v1, sgn, p1)
        v2 = _fma(v2, sgn, p2)
        v3 = _fma(v3, sgn, p3)
    return v0, v1, v2, v3


@cute.jit
def _had128_quad_scaled(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    lane: Int32, scale: cutlass.Constexpr,
):
    """Sylvester H128 over one warp with caller-selected normalization ``scale`` (FFMA butterfly)."""
    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h0 = s0 + s1
    h1 = d0 + d1
    h2 = s0 - s1
    h3 = d0 - d1
    for i in cutlass.range_constexpr(5):
        st = 1 << i
        sgn = _sign_f32_for_bit(lane, i)
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=st)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=st)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=st)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=st)
        h0 = _fma(h0, sgn, p0)
        h1 = _fma(h1, sgn, p1)
        h2 = _fma(h2, sgn, p2)
        h3 = _fma(h3, sgn, p3)
    sc = Float32(scale)
    return _mul(h0, sc), _mul(h1, sc), _mul(h2, sc), _mul(h3, sc)


@cute.jit
def _unpack_and_mul_8(
    x0: Uint32, x1: Uint32, x2: Uint32, x3: Uint32,
    s0: Uint32, s1: Uint32, s2: Uint32, s3: Uint32,
):
    """Unpack 8 BF16 inputs and 8 FP16 signs and multiply in F32."""
    from ._fitq_a8 import _bf16x2_to_f32x2

    xf0, xf1 = _bf16x2_to_f32x2(x0)
    xf2, xf3 = _bf16x2_to_f32x2(x1)
    xf4, xf5 = _bf16x2_to_f32x2(x2)
    xf6, xf7 = _bf16x2_to_f32x2(x3)
    sf0, sf1 = f16x2_to_f32x2(s0)
    sf2, sf3 = f16x2_to_f32x2(s1)
    sf4, sf5 = f16x2_to_f32x2(s2)
    sf6, sf7 = f16x2_to_f32x2(s3)
    return (
        _mul(xf0, sf0), _mul(xf1, sf1), _mul(xf2, sf2), _mul(xf3, sf3),
        _mul(xf4, sf4), _mul(xf5, sf5), _mul(xf6, sf6), _mul(xf7, sf7),
    )


@cute.jit
def _pack_bf16_8(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    v4: Float32, v5: Float32, v6: Float32, v7: Float32,
):
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    return (
        _pack_f32x2_to_bf16x2_rn(v0, v1),
        _pack_f32x2_to_bf16x2_rn(v2, v3),
        _pack_f32x2_to_bf16x2_rn(v4, v5),
        _pack_f32x2_to_bf16x2_rn(v6, v7),
    )


def _butterfly_list(values: list) -> list:
    """Unscaled natural-order Sylvester butterfly over a small Python list of F32 values."""
    values, width = list(values), 1
    while width < len(values):
        for i in range(len(values)):
            if not i & width:
                low, high = values[i], values[i + width]
                values[i], values[i + width] = low + high, low - high
        width *= 2
    return values


def _signed_quad(x_addr, suh_addr):
    """Four consecutive F32 ``x * suh`` values from BF16 inputs and FP16 signs."""
    from ._fitq_a8 import _bf16x2_to_f32x2

    x01, x23 = ld_global_nc_v2_u32(x_addr)
    s01, s23 = ld_global_nc_v2_u32(suh_addr)
    return tuple(_mul(value, sign) for value, sign in zip(
        (*_bf16x2_to_f32x2(x01), *_bf16x2_to_f32x2(x23)), (*f16x2_to_f32x2(s01), *f16x2_to_f32x2(s23))))


def _block_pairwise_tree(xb, sb, row_b, col0, mix: int, own: Int32, stages: int):
    """Balanced pairwise FFMA reduction of one K128 block ``own`` across ``mix`` blocks (0 SMEM, 0 barriers)."""
    from ._fitq_a8 import _bf16x2_to_f32x2

    signs = [_sign_f32_for_bit(own, s) for s in range(stages)]
    stack = []
    for bi in range(mix):
        off = col0 + Int64(bi * BLOCK * 2)
        x01, x23 = ld_global_nc_v2_u32(xb + row_b + off)
        s01, s23 = ld_global_nc_v2_u32(sb + off)
        xf0, xf1 = _bf16x2_to_f32x2(x01)
        xf2, xf3 = _bf16x2_to_f32x2(x23)
        sf0, sf1 = f16x2_to_f32x2(s01)
        sf2, sf3 = f16x2_to_f32x2(s23)
        val = (_mul(xf0, sf0), _mul(xf1, sf1), _mul(xf2, sf2), _mul(xf3, sf3))
        lvl = 0
        while stack and stack[-1][0] == lvl:
            lo_v = stack.pop()[1]
            sg = signs[lvl]
            val = (
                _fma(val[0], sg, lo_v[0]),
                _fma(val[1], sg, lo_v[1]),
                _fma(val[2], sg, lo_v[2]),
                _fma(val[3], sg, lo_v[3]),
            )
            lvl += 1
        stack.append((lvl, val))
    return stack[0][1]


def _stripe4_mix_v2_body(xb, sb, ob, row_b, grp_b, col_b, lane, chunk: int, sc: Float32):
    """4-stripe 64-bit v2_u32 (64B = 2 aligned sectors per 8 lanes), only 2 FFMA shuffles."""
    from ._fitq_a8 import _bf16x2_to_f32x2
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    c0, c1, c2, c3 = [], [], [], []
    for i in range(chunk):
        off = col_b + Int64(i * BLOCK * 2)
        x01, x23 = ld_global_nc_v2_u32(xb + row_b + off)
        s01, s23 = ld_global_nc_v2_u32(sb + grp_b + off)
        xf0, xf1 = _bf16x2_to_f32x2(x01)
        xf2, xf3 = _bf16x2_to_f32x2(x23)
        sf0, sf1 = f16x2_to_f32x2(s01)
        sf2, sf3 = f16x2_to_f32x2(s23)
        c0.append(_mul(xf0, sf0))
        c1.append(_mul(xf1, sf1))
        c2.append(_mul(xf2, sf2))
        c3.append(_mul(xf3, sf3))
    m0 = _butterfly_list(c0)
    m1 = _butterfly_list(c1)
    m2 = _butterfly_list(c2)
    m3 = _butterfly_list(c3)
    for i in range(chunk):
        v0, v1, v2, v3 = _shfl_bfly_4_shifted(m0[i], m1[i], m2[i], m3[i], lane, 3, 2)
        st_global_v2_u32(
            ob + row_b + col_b + Int64(i * BLOCK * 2),
            _pack_f32x2_to_bf16x2_rn(_mul(v0, sc), _mul(v1, sc)),
            _pack_f32x2_to_bf16x2_rn(_mul(v2, sc), _mul(v3, sc)),
        )


def _stream_mix_quad_row(x_addr: Int64, suh_addr: Int64, out_addr: Int64, mix: int, sc: Float32, use_cs: bool):
    """Four consecutive columns (v2_u32 = BF16x4 -> 256B full block per warp) across ``mix`` blocks."""
    from ._fitq_a8 import _bf16x2_to_f32x2
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    c0, c1, c2, c3 = [], [], [], []
    for b in range(mix):
        off = Int64(b * BLOCK * 2)
        x01, x23 = ld_global_nc_v2_u32(x_addr + off)
        s01, s23 = ld_global_nc_v2_u32(suh_addr + off)
        xf0, xf1 = _bf16x2_to_f32x2(x01)
        xf2, xf3 = _bf16x2_to_f32x2(x23)
        sf0, sf1 = f16x2_to_f32x2(s01)
        sf2, sf3 = f16x2_to_f32x2(s23)
        c0.append(_mul(xf0, sf0))
        c1.append(_mul(xf1, sf1))
        c2.append(_mul(xf2, sf2))
        c3.append(_mul(xf3, sf3))
    m0 = _butterfly_list(c0)
    m1 = _butterfly_list(c1)
    m2 = _butterfly_list(c2)
    m3 = _butterfly_list(c3)
    for b in range(mix):
        p0 = _pack_f32x2_to_bf16x2_rn(_mul(m0[b], sc), _mul(m1[b], sc))
        p1 = _pack_f32x2_to_bf16x2_rn(_mul(m2[b], sc), _mul(m3[b], sc))
        if use_cs:
            _st_global_cs_v2_u32(out_addr + Int64(b * BLOCK * 2), p0, p1)
        else:
            st_global_v2_u32(out_addr + Int64(b * BLOCK * 2), p0, p1)


def _coalesced_mix_pair_row(x_addr: Int64, suh_addr: Int64, out_addr: Int64, mix: int, sc: Float32):
    """Two consecutive columns (u32 = BF16x2 -> 128B full cache line per warp) across ``mix`` blocks."""
    from ._fitq_a8 import _bf16x2_to_f32x2
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    c0, c1 = [], []
    for b in range(mix):
        off = Int64(b * BLOCK * 2)
        xu = ld_global_nc_u32(x_addr + off)
        su = ld_global_nc_u32(suh_addr + off)
        x0, x1 = _bf16x2_to_f32x2(xu)
        s0, s1 = f16x2_to_f32x2(su)
        c0.append(_mul(x0, s0))
        c1.append(_mul(x1, s1))
    m0 = _butterfly_list(c0)
    m1 = _butterfly_list(c1)
    for b in range(mix):
        st_global_u32(
            out_addr + Int64(b * BLOCK * 2),
            _pack_f32x2_to_bf16x2_rn(_mul(m0[b], sc), _mul(m1[b], sc)),
        )


def _stripe4_plain_step1(xb, sb, s_buf, row_b, col_b, kb0, q_col, lane, chunk: int):
    """4-stripe Step 1 for prefill full H_R (32B aligned sector loads, 0-bank-conflict SMEM write)."""
    from ._fitq_a8 import _bf16x2_to_f32x2

    c0, c1, c2, c3 = [], [], [], []
    for i in range(chunk):
        off = col_b + Int64(i * BLOCK * 2)
        x01, x23 = ld_global_nc_v2_u32(xb + row_b + off)
        s01, s23 = ld_global_nc_v2_u32(sb + off)
        xf0, xf1 = _bf16x2_to_f32x2(x01)
        xf2, xf3 = _bf16x2_to_f32x2(x23)
        sf0, sf1 = f16x2_to_f32x2(s01)
        sf2, sf3 = f16x2_to_f32x2(s23)
        c0.append(_mul(xf0, sf0))
        c1.append(_mul(xf1, sf1))
        c2.append(_mul(xf2, sf2))
        c3.append(_mul(xf3, sf3))
    m0 = _butterfly_list(c0)
    m1 = _butterfly_list(c1)
    m2 = _butterfly_list(c2)
    m3 = _butterfly_list(c3)
    for i in range(chunk):
        v0, v1, v2, v3 = _shfl_bfly_4_shifted(m0[i], m1[i], m2[i], m3[i], lane, 2, 3)
        bk = kb0 + Int32(i)
        sw = (bk & Int32(4)) if chunk == 4 else ((bk & Int32(2)) << Int32(1))
        _st_shared_v4_f32(s_buf + bk * Int32(512) + (q_col ^ sw) * Int32(16), v0, v1, v2, v3)


class WideInput:
    """One input rotation step of ``rows`` BF16 rows of ``features`` values in blocks of ``rotation``."""

    def __init__(self, features: int, rotation: int, epilogue: str, *, a8_offsets=(0, 0, 0),
                 block_scales: bool = False):
        if check_rotation(features, rotation) == BLOCK:
            raise ValueError("a 128-wide rotation is the existing H128 step, not a wide one")
        if epilogue not in EPILOGUES:
            raise ValueError(f"unsupported wide input epilogue {epilogue!r}")
        self.k, self.rotation, self.epilogue = features, rotation, epilogue
        self.mix, self.groups = rotation // BLOCK, features // rotation
        self.mix_stages = int(round(math.log2(self.mix)))
        self.inv_sqrt_m = 1.0 / math.sqrt(self.mix)
        self.inv_sqrt_r = 1.0 / math.sqrt(self.rotation)
        self.a8 = epilogue in ("a8", "a8_t6")
        self.t6 = epilogue == "a8_t6"
        self.f16 = epilogue == "f16"
        self.hadamard = epilogue != "mix"
        self.aq_off, self.asc_off, self.bias_off = a8_offsets
        self.block_scales = bool(block_scales)
        from ._sm120_decode import resolve_target_cc
        self.is_sm121 = resolve_target_cc() == (12, 1)

    def _cta_smem_storage(self):
        smem_floats = self.mix * BLOCK
        t6_floats = 16 if self.t6 else 4

        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[Float32, smem_floats], 16],
            "bias": cute.struct.Align[cute.struct.MemRange[Float32, t6_floats], 16],
        }
        return cute.struct(Storage)

    def _bias_smem_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "bias": cute.struct.Align[cute.struct.MemRange[Float32, 16], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def launch(self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
               out_offset: Int64, rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
               live_rows_ptr: cute.Pointer | None = None):
        """``out_offset``: bytes from ``out`` to the first rotated row. ``block_scales`` is written (with ones) only
        when the step was built for it."""
        if cutlass.const_expr(not self.hadamard):
            if cutlass.const_expr(self.mix >= 16):
                # Arch-tuned routed mix: all routes compute bit-identical Sylvester H_m!
                s8_max = (1 if self.mix == 16 else 4) if self.is_sm121 else (8 if self.mix == 16 else 16)
                s4_max = (64 if self.mix == 16 else 16) if self.is_sm121 else 64
                stream_w = 8 if (self.is_sm121 and self.mix == 32) else 4
                if rows <= Int32(s8_max):
                    self.mix_stripe8_v4_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                        grid=(min(rows * Int32(self.groups * 8), cta_limit), 1, 1),
                        block=(32, 1, 1), stream=stream,
                    )
                elif rows <= Int32(s4_max):
                    self.mix_stripe4_v2_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                        grid=(min(rows * Int32(self.groups * 4), cta_limit), 1, 1),
                        block=(32, 1, 1), stream=stream,
                    )
                else:
                    if cutlass.const_expr(s4_max < 64):
                        if rows <= Int32(64):
                            self.mix_coalesced_1w_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                                grid=(min(rows * Int32(self.groups * 2), cta_limit), 1, 1),
                                block=(32, 1, 1), stream=stream,
                            )
                        else:
                            total_tasks = rows * Int32(self.groups)
                            grid_ctas = min((total_tasks + Int32(stream_w - 1)) // Int32(stream_w), cta_limit)
                            self.mix_stream_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                                grid=(grid_ctas, 1, 1), block=(32 * stream_w, 1, 1), stream=stream,
                            )
                    else:
                        total_tasks = rows * Int32(self.groups)
                        grid_ctas = min((total_tasks + Int32(stream_w - 1)) // Int32(stream_w), cta_limit)
                        self.mix_stream_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                            grid=(grid_ctas, 1, 1), block=(32 * stream_w, 1, 1), stream=stream,
                        )
            else:
                total_tasks = rows * Int32(self.groups)
                grid_ctas = min((total_tasks + Int32(3)) // Int32(4), cta_limit)
                self.mix_stream_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                    grid=(grid_ctas, 1, 1), block=(128, 1, 1), stream=stream,
                )
        elif cutlass.const_expr(self.mix >= 16):
            # Full H_R for R in (2048, 4096):
            # - R=2048 non-live eager decode m <= 4 (BF16/F16): zero-SMEM zero-barrier 1-warp/block tree.
            # - Prefill m > 64 (single-group, non-t6, non-live): 4-stripe 0-conflict CTA (optimal DRAM streaming).
            # - Decode m <= 64 / live / multi-group / t6: 8-warp 32B-sector-coalesced v4_u32 0-conflict CTA.
            use_b1 = (
                self.rotation == 2048 and self.groups == 1 and not self.a8 and not self.t6
                and live_rows_ptr is None
            )
            use_s4 = (self.groups == 1 and not self.t6 and live_rows_ptr is None)
            if cutlass.const_expr(use_b1):
                if rows <= Int32(4):
                    n_blocks = self.k // BLOCK
                    self.wide_block1w_kernel(x, suh, out, block_scales, out_offset, rows).launch(
                        grid=(min(rows * Int32(n_blocks), cta_limit), 1, 1),
                        block=(32, 1, 1), stream=stream,
                    )
                elif rows > Int32(64):
                    self.wide_stripe4_kernel(x, suh, out, block_scales, out_offset, rows).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
                else:
                    self.wide_cta8_sec_kernel(x, suh, out, block_scales, out_offset, rows, None).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
            elif cutlass.const_expr(use_s4):
                if rows > Int32(64):
                    self.wide_stripe4_kernel(x, suh, out, block_scales, out_offset, rows).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
                else:
                    self.wide_cta8_sec_kernel(x, suh, out, block_scales, out_offset, rows, None).launch(
                        grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                    )
            else:
                self.wide_cta8_sec_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                    grid=(min(rows, cta_limit), 1, 1), block=(256, 1, 1), stream=stream,
                )
        elif cutlass.const_expr(self.t6):
            warps_cta = min(self.groups, 8)
            self.small_group_t6_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                grid=(min(rows, cta_limit), 1, 1), block=(32 * warps_cta, 1, 1), stream=stream,
            )
        else:
            if rows <= Int32(64):
                total_tasks = rows * Int32(self.groups)
                self.small_group_low_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                    grid=(min(total_tasks, cta_limit), 1, 1), block=(32, 1, 1), stream=stream,
                )
            else:
                total_tasks = rows * Int32(self.groups)
                grid_ctas = min((total_tasks + Int32(3)) // Int32(4), cta_limit)
                self.small_group_high_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                    grid=(grid_ctas, 1, 1), block=(128, 1, 1), stream=stream,
                )

    # ------------------------------------------------------------------ #
    # Shared Epilogue Helpers
    # ------------------------------------------------------------------ #

    @cute.jit
    def _store_rotated(self, base: Int64, scales: cute.Pointer, row: Int32, kb: Int32, lane: Int32,
                       h0: Float32, h1: Float32, h2: Float32, h3: Float32,
                       write_scales: cutlass.Constexpr = True):
        from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

        pack = pack_f32x2_to_f16x2 if self.f16 else _pack_f32x2_to_bf16x2_rn
        st_global_v2_u32(
            base + (row.to(Int64) * Int64(self.k) + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64)) * Int64(2),
            pack(h0, h1), pack(h2, h3),
        )
        if cutlass.const_expr(self.block_scales and write_scales):
            ones = cute.make_tensor(scales, cute.make_layout(self.k // BLOCK))
            if row == Int32(0) and lane == Int32(0):
                ones[kb] = Float16(1.0)

    @cute.jit
    def _store_a8(self, base: Int64, rows: Int32, row: Int32, kb: Int32, lane: Int32,
                  h0: Float32, h1: Float32, h2: Float32, h3: Float32) -> Float32:
        """One block as ``FitqPrefillA8`` stores it; returns the block's share of the ``fitq_t6`` row bias."""
        from ._fitq_a8 import _dp4a_s8_ones, _fmax_abs_f32, _fmax_f32

        amax = _fmax_abs_f32(Float32(0.0), h0)
        amax = _fmax_abs_f32(amax, h1)
        amax = _fmax_abs_f32(amax, h2)
        amax = _fmax_abs_f32(amax, h3)
        for si in cutlass.range_constexpr(5):
            amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
        inv = Float32(0.0)
        if amax > Float32(0.0):
            inv = Float32(127.0) / amax
        natural = f32x4_to_s8x4(h0, h1, h2, h3, inv)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        lo_w = cute.arch.shuffle_sync(natural, src_lane)
        hi_w = cute.arch.shuffle_sync(natural, src_lane + Int32(2))
        packed = prmt_b32(lo_w, hi_w, 0x5410)
        if (lane & Int32(1)) != Int32(0):
            packed = prmt_b32(lo_w, hi_w, 0x7632)
        st_global_u32(
            base + Int64(self.aq_off) + row.to(Int64) * Int64(self.k) + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64),
            packed,
        )
        a_scale = amax * Float32(1.0 / 127.0)
        stored = a_scale * Float32(2.0) if cutlass.const_expr(self.t6) else a_scale
        if lane == Int32(0):
            st_global_f32(
                base + Int64(self.asc_off) + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                stored,
            )
        share = Float32(0.0)
        if cutlass.const_expr(self.t6):
            s_sum = _dp4a_s8_ones(natural, Int32(0))
            for si in cutlass.range_constexpr(5):
                s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
            share = Float32(s_sum) * a_scale
        return share

    # ------------------------------------------------------------------ #
    # 1. Routed Mix Kernels (epilogue == "mix", zero SMEM, zero barriers)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def mix_stripe8_v4_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """8 stripes/group, 1 warp/CTA, stripe_lanes=2, v4_u32 (32B aligned sector), FFMA shuffles."""
        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        lane_s = lane & Int32(1)
        lane_g = lane >> Int32(1)
        chunk = self.mix // 16  # 1 for R=2048, 2 for R=4096
        sc = Float32(self.inv_sqrt_m)
        xb, sb, ob = x.toint(), suh.toint(), out.toint() + out_offset
        total = live_rows * Int32(self.groups * 8)
        while task < total:
            tile = task >> Int32(3)
            stripe = task & Int32(7)
            col = (stripe * Int32(2) + lane_s) * Int32(8)
            kb0 = lane_g * Int32(chunk)
            col_b = (kb0 * Int32(BLOCK) + col).to(Int64) * Int64(2)
            row_b = tile.to(Int64) * Int64(self.rotation * 2)
            grp_b = (tile % Int32(self.groups)).to(Int64) * Int64(self.rotation * 2)
            if cutlass.const_expr(chunk == 1):
                x0, x1, x2, x3 = ld_global_nc_v4_u32(xb + row_b + col_b)
                s0, s1, s2, s3 = ld_global_nc_v4_u32(sb + grp_b + col_b)
                v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(x0, x1, x2, x3, s0, s1, s2, s3)
                v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_bfly_8_shifted(
                    v0, v1, v2, v3, v4, v5, v6, v7, lane, 1, 4,
                )
                o0, o1, o2, o3 = _pack_bf16_8(
                    _mul(v0, sc), _mul(v1, sc), _mul(v2, sc), _mul(v3, sc),
                    _mul(v4, sc), _mul(v5, sc), _mul(v6, sc), _mul(v7, sc),
                )
                st_global_v4_u32(ob + row_b + col_b, o0, o1, o2, o3)
            else:
                xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(xb + row_b + col_b)
                sa0, sa1, sa2, sa3 = ld_global_nc_v4_u32(sb + grp_b + col_b)
                a = _unpack_and_mul_8(xa0, xa1, xa2, xa3, sa0, sa1, sa2, sa3)
                off1 = col_b + Int64(BLOCK * 2)
                xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(xb + row_b + off1)
                sb0, sb1, sb2, sb3 = ld_global_nc_v4_u32(sb + grp_b + off1)
                b = _unpack_and_mul_8(xb0, xb1, xb2, xb3, sb0, sb1, sb2, sb3)
                lo = (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
                      a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7])
                hi = (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3],
                      a[4] - b[4], a[5] - b[5], a[6] - b[6], a[7] - b[7])
                lo = _shfl_bfly_8_shifted(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], lane, 1, 4)
                o0, o1, o2, o3 = _pack_bf16_8(
                    _mul(lo[0], sc), _mul(lo[1], sc), _mul(lo[2], sc), _mul(lo[3], sc),
                    _mul(lo[4], sc), _mul(lo[5], sc), _mul(lo[6], sc), _mul(lo[7], sc),
                )
                st_global_v4_u32(ob + row_b + col_b, o0, o1, o2, o3)
                hi = _shfl_bfly_8_shifted(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7], lane, 1, 4)
                o0, o1, o2, o3 = _pack_bf16_8(
                    _mul(hi[0], sc), _mul(hi[1], sc), _mul(hi[2], sc), _mul(hi[3], sc),
                    _mul(hi[4], sc), _mul(hi[5], sc), _mul(hi[6], sc), _mul(hi[7], sc),
                )
                st_global_v4_u32(ob + row_b + off1, o0, o1, o2, o3)
            task += step

    @cute.kernel
    def mix_stripe4_v2_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """4 stripes/group, 1 warp/CTA, stripe_lanes=8, v2_u32 (64B = 2 aligned sectors), 2 FFMA shuffles."""
        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        lane_s = lane & Int32(7)
        lane_g = lane >> Int32(3)
        chunk = self.mix // 4  # 4 for R=2048, 8 for R=4096
        sc = Float32(self.inv_sqrt_m)
        xb, sb, ob = x.toint(), suh.toint(), out.toint() + out_offset
        total = live_rows * Int32(self.groups * 4)
        while task < total:
            tile = task >> Int32(2)
            stripe = task & Int32(3)
            col = (stripe * Int32(8) + lane_s) * Int32(4)
            kb0 = lane_g * Int32(chunk)
            col_b = (kb0 * Int32(BLOCK) + col).to(Int64) * Int64(2)
            row_b = tile.to(Int64) * Int64(self.rotation * 2)
            grp_b = (tile % Int32(self.groups)).to(Int64) * Int64(self.rotation * 2)
            _stripe4_mix_v2_body(xb, sb, ob, row_b, grp_b, col_b, lane, chunk, sc)
            task += step

    @cute.kernel
    def mix_coalesced_1w_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """100% 128B full-cacheline warp-coalesced H_m (32 threads = 1 half-row/CTA, 2 cols/lane)."""
        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        x_base = x.toint()
        suh_base = suh.toint()
        out_base = out.toint() + out_offset
        row_stride = Int64(self.k * 2)
        sc = Float32(self.inv_sqrt_m)

        halves_per_row = Int32(self.groups * 2)
        total_tasks = live_rows * halves_per_row
        while task < total_tasks:
            row = task // halves_per_row
            rem = task - row * halves_per_row
            grp = rem >> Int32(1)
            half = rem & Int32(1)
            r_off = row.to(Int64) * row_stride
            col_b = (grp * Int32(self.rotation) + (half * Int32(32) + lane) * Int32(2)).to(Int64) * Int64(2)
            _coalesced_mix_pair_row(x_base + r_off + col_b, suh_base + col_b, out_base + r_off + col_b, self.mix, sc)
            task += step

    @cute.kernel
    def mix_stream_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Large-row (m > 64) 256B-coalesced streaming H_m with arch-tuned warp count and cache hints."""
        stream_w = 8 if (self.is_sm121 and self.mix == 32) else 4
        use_cs = bool(self.is_sm121 or self.mix == 16)
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(stream_w) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(stream_w)
        live_rows = load_live_rows(rows, live_rows_ptr)

        x_base = x.toint()
        suh_base = suh.toint()
        out_base = out.toint() + out_offset
        row_stride = Int64(self.k * 2)
        sc = Float32(self.inv_sqrt_m)

        if cutlass.const_expr(self.groups == 1):
            col_b = (lane * Int32(4)).to(Int64) * Int64(2)
            while task < live_rows:
                r_off = task.to(Int64) * row_stride
                _stream_mix_quad_row(
                    x_base + r_off + col_b, suh_base + col_b, out_base + r_off + col_b, self.mix, sc, use_cs,
                )
                task += step
        else:
            total_tasks = live_rows * Int32(self.groups)
            while task < total_tasks:
                row = task // Int32(self.groups)
                grp = task - row * Int32(self.groups)
                r_off = row.to(Int64) * row_stride
                col_b = (grp * Int32(self.rotation) + lane * Int32(4)).to(Int64) * Int64(2)
                _stream_mix_quad_row(
                    x_base + r_off + col_b, suh_base + col_b, out_base + r_off + col_b, self.mix, sc, use_cs,
                )
                task += step

    # ------------------------------------------------------------------ #
    # 2. Full H_R Kernels for R in (2048, 4096)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def wide_block1w_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
        out_offset: Int64, rows: Int32,
    ):
        """Zero-SMEM, zero-barrier 1-warp/block FFMA pairwise kernel for R=2048 m<=4 decode."""
        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if cutlass.const_expr(self.block_scales):
            if task == Int32(0) and rows > Int32(0):
                n_pairs = self.k // 256
                idx = lane
                while idx < Int32(n_pairs):
                    st_global_u32(block_scales.toint() + idx.to(Int64) * Int64(4), Uint32(0x3C003C00))
                    idx += Int32(32)
        xb, sb, ob = x.toint(), suh.toint(), out.toint() + out_offset
        blocks = self.k // BLOCK
        total = rows * Int32(blocks)
        while task < total:
            row = task // Int32(blocks)
            kb = task - row * Int32(blocks)
            own = kb & Int32(self.mix - 1)
            row_b = row.to(Int64) * Int64(self.k * 2)
            col0 = ((kb - own) * Int32(BLOCK) + lane * Int32(4)).to(Int64) * Int64(2)
            v0, v1, v2, v3 = _block_pairwise_tree(xb, sb, row_b, col0, self.mix, own, self.mix_stages)
            h0, h1, h2, h3 = _had128_quad_scaled(v0, v1, v2, v3, lane, self.inv_sqrt_r)
            self._store_rotated(ob, block_scales, row, kb, lane, h0, h1, h2, h3, False)
            task += step

    @cute.kernel
    def wide_cta8_sec_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """100% 32B sector-coalesced 8-warp CTA (stripe_lanes=2, v4_u32, 0-bank-conflict XOR swizzle)."""
        from ._fitq_a8 import _ld_shared_f32

        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        if cutlass.const_expr(self.block_scales and not self.a8):
            if bid == Int32(0) and warp == Int32(0) and live_rows > Int32(0):
                n_pairs = self.k // 256
                idx = lane
                while idx < Int32(n_pairs):
                    st_global_u32(block_scales.toint() + idx.to(Int64) * Int64(4), Uint32(0x3C003C00))
                    idx += Int32(32)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._cta_smem_storage())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())
        s_bias = shared_ptr_to_u32(storage.bias.data_ptr())

        lane_s = lane & Int32(1)
        lane_b = lane >> Int32(1)  # 0..15
        blocks_per_warp = self.mix // 8
        q0 = warp * Int32(4) + lane_s * Int32(2)
        col_in_b = warp * Int32(16) + lane_s * Int32(8)

        if cutlass.const_expr(self.mix == 16):
            b0 = lane_b
            sw0 = (b0 & Int32(1)) | ((b0 & Int32(2)) << Int32(1))
            s_row0 = s_buf + b0 * Int32(512)
            st0_a = s_row0 + (q0 ^ sw0) * Int32(16)
            st0_b = s_row0 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            col0_b = (b0 * Int32(BLOCK) + col_in_b).to(Int64) * Int64(2)
        else:
            b0 = lane_b * Int32(2)
            b1 = b0 + Int32(1)
            sw0 = ((b0 >> Int32(1)) & Int32(1)) | (b0 & Int32(4))
            s_row0 = s_buf + b0 * Int32(512)
            s_row1 = s_buf + b1 * Int32(512)
            st0_a = s_row0 + (q0 ^ sw0) * Int32(16)
            st0_b = s_row0 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            st1_a = s_row1 + (q0 ^ sw0) * Int32(16)
            st1_b = s_row1 + ((q0 + Int32(1)) ^ sw0) * Int32(16)
            col0_b = (b0 * Int32(BLOCK) + col_in_b).to(Int64) * Int64(2)
            col1_b = col0_b + Int64(BLOCK * 2)

        x_base = x.toint()
        suh_base = suh.toint()
        out_base = out.toint() + out_offset
        row_stride = Int64(self.k * 2)

        if cutlass.const_expr(self.groups == 1 and self.mix == 16):
            sa0, sa1, sa2, sa3 = ld_global_nc_v4_u32(suh_base + col0_b)

        row = bid
        while row < live_rows:
            r_off = row.to(Int64) * row_stride
            bias = Float32(0.0)
            for grp in cutlass.range_constexpr(self.groups):
                grp_b = Int64(grp * self.rotation * 2)
                first_kb = Int32(grp * self.mix)
                if cutlass.const_expr(self.mix == 16):
                    xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_base + r_off + grp_b + col0_b)
                    if cutlass.const_expr(self.groups == 1):
                        a = _unpack_and_mul_8(xa0, xa1, xa2, xa3, sa0, sa1, sa2, sa3)
                    else:
                        ga0, ga1, ga2, ga3 = ld_global_nc_v4_u32(suh_base + grp_b + col0_b)
                        a = _unpack_and_mul_8(xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3)
                    lo = _shfl_bfly_8_shifted(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], lane, 1, 4)
                    _st_shared_v4_f32(st0_a, lo[0], lo[1], lo[2], lo[3])
                    _st_shared_v4_f32(st0_b, lo[4], lo[5], lo[6], lo[7])
                else:
                    xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_base + r_off + grp_b + col0_b)
                    xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_base + r_off + grp_b + col1_b)
                    ga0, ga1, ga2, ga3 = ld_global_nc_v4_u32(suh_base + grp_b + col0_b)
                    gb0, gb1, gb2, gb3 = ld_global_nc_v4_u32(suh_base + grp_b + col1_b)
                    a = _unpack_and_mul_8(xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3)
                    b = _unpack_and_mul_8(xb0, xb1, xb2, xb3, gb0, gb1, gb2, gb3)
                    lo = (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
                          a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7])
                    hi = (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3],
                          a[4] - b[4], a[5] - b[5], a[6] - b[6], a[7] - b[7])
                    lo = _shfl_bfly_8_shifted(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], lane, 1, 4)
                    _st_shared_v4_f32(st0_a, lo[0], lo[1], lo[2], lo[3])
                    _st_shared_v4_f32(st0_b, lo[4], lo[5], lo[6], lo[7])
                    hi = _shfl_bfly_8_shifted(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7], lane, 1, 4)
                    _st_shared_v4_f32(st1_a, hi[0], hi[1], hi[2], hi[3])
                    _st_shared_v4_f32(st1_b, hi[4], hi[5], hi[6], hi[7])

                cute.arch.sync_threads()

                for bi in cutlass.range_constexpr(blocks_per_warp):
                    bk = warp * Int32(blocks_per_warp) + Int32(bi)
                    if cutlass.const_expr(self.mix == 16):
                        swk = (bk & Int32(1)) | ((bk & Int32(2)) << Int32(1))
                    else:
                        swk = ((bk >> Int32(1)) & Int32(1)) | (bk & Int32(4))
                    h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + bk * Int32(512) + (lane ^ swk) * Int32(16))
                    h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, self.inv_sqrt_r)
                    kb = first_kb + bk
                    if cutlass.const_expr(self.a8):
                        share = self._store_a8(out_base, rows, row, kb, lane, h0, h1, h2, h3)
                        if cutlass.const_expr(self.t6):
                            bias = bias - share
                    else:
                        self._store_rotated(out_base, block_scales, row, kb, lane, h0, h1, h2, h3, False)

                if cutlass.const_expr(self.groups > 1):
                    cute.arch.sync_threads()

            if cutlass.const_expr(self.t6):
                if lane == Int32(0):
                    st_shared_f32(s_bias + warp * Int32(4), bias)
                cute.arch.sync_threads()
                if tid == Int32(0):
                    tot = Float32(0.0)
                    for wi in cutlass.range_constexpr(8):
                        tot = tot + _ld_shared_f32(s_bias + Int32(wi * 4))
                    st_global_f32(out_base + Int64(self.bias_off) + row.to(Int64) * Int64(4), tot)

            row += gdim
            if row < live_rows:
                cute.arch.sync_threads()

    @cute.kernel
    def wide_stripe4_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
        out_offset: Int64, rows: Int32,
    ):
        """Prefill (m > 64) 4-stripe 8-warp 0-conflict CTA for optimal DRAM throughput (BF16/F16/A8)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        bid, gdim = Int32(cute.arch.block_idx()[0]), Int32(cute.arch.grid_dim()[0])

        if cutlass.const_expr(self.block_scales and not self.a8):
            if bid == Int32(0) and warp == Int32(0) and rows > Int32(0):
                n_pairs = self.k // 256
                idx = lane
                while idx < Int32(n_pairs):
                    st_global_u32(block_scales.toint() + idx.to(Int64) * Int64(4), Uint32(0x3C003C00))
                    idx += Int32(32)

        storage = cutlass_utils.SmemAllocator().allocate(self._cta_smem_storage())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())

        chunk = self.mix // 8  # 2 for R=2048, 4 for R=4096
        lane_s = lane & Int32(3)
        lane_g = lane >> Int32(2)
        q_col = warp * Int32(4) + lane_s
        kb0 = lane_g * Int32(chunk)
        col_b = (kb0 * Int32(BLOCK) + q_col * Int32(4)).to(Int64) * Int64(2)
        blocks_per_warp = self.mix // 8
        xb, sb, ob = x.toint(), suh.toint(), out.toint() + out_offset

        row = bid
        while row < rows:
            row_b = row.to(Int64) * Int64(self.k * 2)
            _stripe4_plain_step1(xb, sb, s_buf, row_b, col_b, kb0, q_col, lane, chunk)
            cute.arch.sync_threads()
            for bi in cutlass.range_constexpr(blocks_per_warp):
                bk = warp * Int32(blocks_per_warp) + Int32(bi)
                sw = (bk & Int32(4)) if cutlass.const_expr(chunk == 4) else ((bk & Int32(2)) << Int32(1))
                h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + bk * Int32(512) + (lane ^ sw) * Int32(16))
                h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, self.inv_sqrt_r)
                if cutlass.const_expr(self.a8):
                    _ = self._store_a8(ob, rows, row, bk, lane, h0, h1, h2, h3)
                else:
                    self._store_rotated(ob, block_scales, row, bk, lane, h0, h1, h2, h3, False)
            row += gdim
            if row < rows:
                cute.arch.sync_threads()

    # ------------------------------------------------------------------ #
    # 3. Full H_R Parallel-Group Warp Kernels for R in (256, 512, 1024)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _run_small_group_inline(
        self, x_base: Int64, suh_base: Int64, out_base: Int64, block_scales: cute.Pointer,
        rows: Int32, row: Int32, grp: Int32, lane: Int32,
    ) -> Float32:
        first = grp * Int32(self.mix)
        col = (first * Int32(BLOCK) + lane * Int32(4)).to(Int64)
        x_addr = x_base + (row.to(Int64) * Int64(self.k) + col) * Int64(2)
        suh_addr = suh_base + col * Int64(2)
        quads = [_signed_quad(x_addr + Int64(b * BLOCK * 2), suh_addr + Int64(b * BLOCK * 2))
                 for b in range(self.mix)]
        columns = [_butterfly_list([quad[i] for quad in quads]) for i in range(4)]
        bias = Float32(0.0)
        for b in cutlass.range_constexpr(self.mix):
            v0, v1, v2, v3 = columns[0][b], columns[1][b], columns[2][b], columns[3][b]
            v0, v1, v2, v3 = _had128_quad_scaled(v0, v1, v2, v3, lane, self.inv_sqrt_r)
            kb = first + Int32(b)
            if cutlass.const_expr(self.a8):
                share = self._store_a8(out_base, rows, row, kb, lane, v0, v1, v2, v3)
                if cutlass.const_expr(self.t6):
                    bias = bias - share
            else:
                self._store_rotated(out_base, block_scales, row, kb, lane, v0, v1, v2, v3)
        return bias

    @cute.kernel
    def small_group_low_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Small-row (m <= 64) parallel-group 1-warp/CTA kernel for R in (256, 512, 1024), non-t6."""
        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        x_base, suh_base, out_base = x.toint(), suh.toint(), out.toint() + out_offset
        total_tasks = live_rows * Int32(self.groups)
        while task < total_tasks:
            row = task // Int32(self.groups)
            grp = task - row * Int32(self.groups)
            _ = self._run_small_group_inline(x_base, suh_base, out_base, block_scales, rows, row, grp, lane)
            task += step

    @cute.kernel
    def small_group_high_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Large-row (m > 64) 4-warp/CTA flat-task kernel for R in (256, 512, 1024), non-t6 (0 spills)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)
        live_rows = load_live_rows(rows, live_rows_ptr)

        x_base, suh_base, out_base = x.toint(), suh.toint(), out.toint() + out_offset
        total_tasks = live_rows * Int32(self.groups)
        while task < total_tasks:
            row = task // Int32(self.groups)
            grp = task - row * Int32(self.groups)
            _ = self._run_small_group_inline(x_base, suh_base, out_base, block_scales, rows, row, grp, lane)
            task += step

    @cute.kernel
    def small_group_t6_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Row-CTA kernel for R in (256, 512, 1024) with fitq_t6 cross-group row-bias reduction."""
        from ._fitq_a8 import _ld_shared_f32

        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        if cutlass.const_expr(self.block_scales and not self.a8):
            if bid == Int32(0) and warp == Int32(0) and live_rows > Int32(0):
                n_pairs = self.k // 256
                idx = lane
                while idx < Int32(n_pairs):
                    st_global_u32(block_scales.toint() + idx.to(Int64) * Int64(4), Uint32(0x3C003C00))
                    idx += Int32(32)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._bias_smem_storage())
        s_bias = shared_ptr_to_u32(storage.bias.data_ptr())

        x_base, suh_base, out_base = x.toint(), suh.toint(), out.toint() + out_offset
        warps_cta = min(self.groups, 8)
        row = bid
        while row < live_rows:
            bias = Float32(0.0)
            grp = warp
            while grp < Int32(self.groups):
                bias = bias + self._run_small_group_inline(
                    x_base, suh_base, out_base, block_scales, rows, row, grp, lane,
                )
                grp += Int32(warps_cta)
            if lane == Int32(0):
                st_shared_f32(s_bias + warp * Int32(4), bias)
            cute.arch.sync_threads()
            if tid == Int32(0):
                tot = Float32(0.0)
                for wi in cutlass.range_constexpr(warps_cta):
                    tot = tot + _ld_shared_f32(s_bias + Int32(wi * 4))
                st_global_f32(out_base + Int64(self.bias_off) + row.to(Int64) * Int64(4), tot)
            row += gdim
            if row < live_rows:
                cute.arch.sync_threads()
