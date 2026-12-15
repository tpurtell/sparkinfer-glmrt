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

Architecture (wide warp-shuffle & bank-conflict-free SMEM transpose):
- ``"mix"``: zero-SMEM, zero-barrier warp-shuffle ``H_m`` across ``m`` lanes with 128-bit vectorized loads/stores
  and FFMA-signed butterflies. Small rows (``<= 64``) fan out across column chunks (8-16 CTAs/row) to saturate SMs;
  large rows (``> 64``) run 8-warp/CTA full-row-width contiguous strips with ``suh`` hoisted in registers and 2-row
  software pipelining.
- Full ``H_R`` for ``R in (2048, 4096)``: 8-warp (256-thread) CTA per row. Step 1 computes ``H_m`` via warp shuffles
  in registers and stores FP32 into XOR-swizzled 8/16 KiB SMEM (0 bank conflicts on both write and read). One barrier.
  Step 2 computes ``H_128`` via FFMA warp shuffles and stores the epilogue (single ``1 / sqrt(R)`` scale, ~36-44 regs,
  0 spills, 100% occupancy).
- Full ``H_R`` for ``R in (256, 512, 1024)``: zero-SMEM parallel-group warp kernels (one warp per ``(row, group)`` for
  small rows, multi-warp row CTAs with hoisted ``suh`` for large rows).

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


@cute.jit
def _sign_f32_for_bit(lane_idx: Int32, bit_pos: cutlass.Constexpr) -> Float32:
    """Return -1.0f if bit ``bit_pos`` of ``lane_idx`` is 1, else +1.0f (2 integer ops)."""
    shift = 31 - int(bit_pos)
    sign_bit = (lane_idx & Int32(1 << int(bit_pos))) << Int32(shift)
    return u32_as_f32(Uint32(0x3F800000) | Uint32(sign_bit))


@cute.jit
def _shfl_butterfly_8(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    v4: Float32, v5: Float32, v6: Float32, v7: Float32,
    lane_b: Int32, stages: cutlass.Constexpr,
):
    """Unscaled natural-order Sylvester H_m butterfly across m = 2^stages lanes for 8 independent columns.

    Uses FFMA(v, +-1.0f, peer) = peer +- v (IEEE-754 exact, 1 instruction per element, zero predication).
    """
    for s in cutlass.range_constexpr(stages):
        st = 1 << s
        sgn = _sign_f32_for_bit(lane_b, s)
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


def _load_suh_v2_u32_list(suh_addr: Int64, mix: int) -> list:
    return [ld_global_nc_v2_u32(suh_addr + Int64(b * BLOCK * 2)) for b in range(mix)]


def _stream_mix_quad_row(
    x_addr: Int64, suh_addr: Int64, out_addr: Int64, mix: int, sc: Float32, suh_hoisted=None
):
    """Four consecutive columns (v2_u32 = BF16x4 -> 256B full block per warp) across ``mix`` blocks."""
    from ._fitq_a8 import _bf16x2_to_f32x2
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    c0, c1, c2, c3 = [], [], [], []
    for b in range(mix):
        off = Int64(b * BLOCK * 2)
        x01, x23 = ld_global_nc_v2_u32(x_addr + off)
        if suh_hoisted is not None:
            s01, s23 = suh_hoisted[b]
        else:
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
        st_global_v2_u32(
            out_addr + Int64(b * BLOCK * 2),
            _pack_f32x2_to_bf16x2_rn(_mul(m0[b], sc), _mul(m1[b], sc)),
            _pack_f32x2_to_bf16x2_rn(_mul(m2[b], sc), _mul(m3[b], sc)),
        )


def _coalesced_mix_pair_row(
    x_addr: Int64, suh_addr: Int64, out_addr: Int64, mix: int, sc: Float32, suh_hoisted=None
):
    """Two consecutive columns (u32 = BF16x2 -> 128B full cache line per warp) across ``mix`` blocks."""
    from ._fitq_a8 import _bf16x2_to_f32x2
    from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

    c0 = []
    c1 = []
    for b in range(mix):
        off = Int64(b * BLOCK * 2)
        xu = ld_global_nc_u32(x_addr + off)
        su = suh_hoisted[b] if suh_hoisted is not None else ld_global_nc_u32(suh_addr + off)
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


def _signed_quad_from_words(x_addr, s01: Uint32, s23: Uint32):
    from ._fitq_a8 import _bf16x2_to_f32x2

    x01, x23 = ld_global_nc_v2_u32(x_addr)
    return tuple(_mul(value, sign) for value, sign in zip(
        (*_bf16x2_to_f32x2(x01), *_bf16x2_to_f32x2(x23)), (*f16x2_to_f32x2(s01), *f16x2_to_f32x2(s23))))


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
            # Routed mix (H_m alone):
            # - m <= 16: low-latency warp-shuffle H_m fanned out across 8-16 warps/row (L2-hot).
            # - m > 16 (m=64, 4096): 100% 128B full-cacheline warp-coalesced 2-col/lane kernel (LDG.32/STG.32).
            if rows <= Int32(16):
                chunks_per_group = 16 if self.mix == 32 else max(1, self.mix // 2)
                total_tasks = rows * Int32(self.groups * chunks_per_group)
                if total_tasks <= cta_limit:
                    self.mix_small_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                        grid=(total_tasks, 1, 1), block=(32, 1, 1), stream=stream)
                else:
                    self.mix_small_2w_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                        grid=(min((total_tasks + Int32(1)) // Int32(2), cta_limit), 1, 1),
                        block=(64, 1, 1), stream=stream)
            elif rows <= Int32(128):
                # m=64: 1 warp (32 threads) = 1 half-row/CTA -> 128 CTAs (128B coalesced, zero wave tail on SM120/121).
                total_halves = rows * Int32(self.groups * 2)
                grid_ctas = min(total_halves, cta_limit)
                self.mix_coalesced_1w_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                    grid=(grid_ctas, 1, 1), block=(32, 1, 1), stream=stream)
            else:
                # m=4096: 3 warps (96 threads) = 3 sequential rows/CTA -> 12 warps/SM @ 4 CTAs/SM, LDG.64/STG.64 256B.
                total_tasks = rows * Int32(self.groups)
                grid_ctas = min((total_tasks + Int32(2)) // Int32(3), cta_limit)
                self.mix_stream_kernel(x, suh, out, out_offset, rows, live_rows_ptr).launch(
                    grid=(grid_ctas, 1, 1), block=(96, 1, 1), stream=stream)
        elif cutlass.const_expr(self.mix >= 16):
            # Full H_R for R in (2048, 4096): 8-warp (256-thread) bank-conflict-free SMEM-transpose CTA per row.
            grid_ctas = min(rows, cta_limit)
            self.wide_cta_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream)
        elif cutlass.const_expr(self.t6):
            # Full H_R for R in (256, 512, 1024) with fitq_t6 row bias: 1 CTA per row, warps across groups.
            warps_cta = min(self.groups, 8)
            self.small_group_t6_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                grid=(min(rows, cta_limit), 1, 1), block=(32 * warps_cta, 1, 1), stream=stream)
        else:
            # Full H_R for R in (256, 512, 1024) without t6 bias: zero-SMEM, zero-barrier parallel-group warps.
            if rows <= Int32(64):
                total_tasks = rows * Int32(self.groups)
                self.small_group_low_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                    grid=(min(total_tasks, cta_limit), 1, 1), block=(32, 1, 1), stream=stream)
            else:
                total_tasks = rows * Int32(self.groups)
                grid_ctas = min((total_tasks + Int32(3)) // Int32(4), cta_limit)
                self.small_group_high_kernel(x, suh, out, block_scales, out_offset, rows, live_rows_ptr).launch(
                    grid=(grid_ctas, 1, 1), block=(128, 1, 1), stream=stream)

    # ------------------------------------------------------------------ #
    # Shared Epilogue Helpers
    # ------------------------------------------------------------------ #

    @cute.jit
    def _store_rotated(self, base: Int64, scales: cute.Pointer, row: Int32, kb: Int32, lane: Int32,
                       h0: Float32, h1: Float32, h2: Float32, h3: Float32):
        from ._fused_k8 import _pack_f32x2_to_bf16x2_rn

        pack = pack_f32x2_to_f16x2 if self.f16 else _pack_f32x2_to_bf16x2_rn
        st_global_v2_u32(
            base + (row.to(Int64) * Int64(self.k) + (kb * Int32(BLOCK) + lane * Int32(4)).to(Int64)) * Int64(2),
            pack(h0, h1), pack(h2, h3),
        )
        if cutlass.const_expr(self.block_scales):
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
        # Each K16 chunk (four lanes) in IMMA order [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15].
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
    def mix_small_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Low-latency small-row (m <= 64) warp-shuffle H_m: 1 warp/CTA fanned out across column chunks."""
        lane = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        x_base = x.toint()
        suh_base = suh.toint()
        out_base = out.toint() + out_offset

        chunks_per_group = 16 if self.mix == 32 else max(1, self.mix // 2)
        sub_warps = 1 if self.mix == 32 else (32 // self.mix)
        cols_per_warp = 8 if self.mix == 32 else (8 * sub_warps)
        lane_b = lane & Int32(self.mix - 1)
        lane_sub = lane >> Int32(self.mix_stages)
        tasks_per_row = Int32(self.groups * chunks_per_group)
        total_tasks = live_rows * tasks_per_row
        sc = Float32(self.inv_sqrt_m)

        while task < total_tasks:
            row = task // tasks_per_row
            rem = task - row * tasks_per_row
            grp = rem // Int32(chunks_per_group)
            chunk = rem - grp * Int32(chunks_per_group)
            col = grp * Int32(self.rotation) + lane_b * Int32(BLOCK) + chunk * Int32(cols_per_warp) + lane_sub * Int32(8)
            col_b = col.to(Int64) * Int64(2)
            row_b = row.to(Int64) * Int64(self.k * 2)

            x0, x1, x2, x3 = ld_global_nc_v4_u32(x_base + row_b + col_b)
            s0, s1, s2, s3 = ld_global_nc_v4_u32(suh_base + col_b)
            v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(x0, x1, x2, x3, s0, s1, s2, s3)
            v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                v0, v1, v2, v3, v4, v5, v6, v7, lane_b, self.mix_stages
            )
            o0, o1, o2, o3 = _pack_bf16_8(
                _mul(v0, sc), _mul(v1, sc), _mul(v2, sc), _mul(v3, sc),
                _mul(v4, sc), _mul(v5, sc), _mul(v6, sc), _mul(v7, sc),
            )
            st_global_v4_u32(out_base + row_b + col_b, o0, o1, o2, o3)
            task += step

    @cute.kernel
    def mix_small_2w_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """2-warp/CTA small-row warp-shuffle H_m when 1-warp tasks exceed cta_limit (e.g. m=16 on SM121)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(2) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(2)
        live_rows = load_live_rows(rows, live_rows_ptr)

        x_base = x.toint()
        suh_base = suh.toint()
        out_base = out.toint() + out_offset

        chunks_per_group = 16 if self.mix == 32 else max(1, self.mix // 2)
        sub_warps = 1 if self.mix == 32 else (32 // self.mix)
        cols_per_warp = 8 if self.mix == 32 else (8 * sub_warps)
        lane_b = lane & Int32(self.mix - 1)
        lane_sub = lane >> Int32(self.mix_stages)
        tasks_per_row = Int32(self.groups * chunks_per_group)
        total_tasks = live_rows * tasks_per_row
        sc = Float32(self.inv_sqrt_m)

        while task < total_tasks:
            row = task // tasks_per_row
            rem = task - row * tasks_per_row
            grp = rem // Int32(chunks_per_group)
            chunk = rem - grp * Int32(chunks_per_group)
            col = grp * Int32(self.rotation) + lane_b * Int32(BLOCK) + chunk * Int32(cols_per_warp) + lane_sub * Int32(8)
            col_b = col.to(Int64) * Int64(2)
            row_b = row.to(Int64) * Int64(self.k * 2)

            x0, x1, x2, x3 = ld_global_nc_v4_u32(x_base + row_b + col_b)
            s0, s1, s2, s3 = ld_global_nc_v4_u32(suh_base + col_b)
            v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(x0, x1, x2, x3, s0, s1, s2, s3)
            v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                v0, v1, v2, v3, v4, v5, v6, v7, lane_b, self.mix_stages
            )
            o0, o1, o2, o3 = _pack_bf16_8(
                _mul(v0, sc), _mul(v1, sc), _mul(v2, sc), _mul(v3, sc),
                _mul(v4, sc), _mul(v5, sc), _mul(v6, sc), _mul(v7, sc),
            )
            st_global_v4_u32(out_base + row_b + col_b, o0, o1, o2, o3)
            task += step

    @cute.kernel
    def mix_coalesced_1w_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """100% 128B full-cacheline warp-coalesced H_m (32 threads = 1 half-row/CTA, 2 cols/lane)."""
        lane = Int32(cute.arch.thread_idx()[0])  # 0..31 -> 64 consecutive cols per warp (128B)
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
            _coalesced_mix_pair_row(
                x_base + r_off + col_b, suh_base + col_b, out_base + r_off + col_b,
                self.mix, sc, None,
            )
            task += step

    @cute.kernel
    def mix_stream_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """Large-row (m > 128) sequential 256B LDG.64/STG.64 streaming H_m (96 threads = 3 rows/CTA, 12 warps/SM)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)  # 0, 1, 2
        task = Int32(cute.arch.block_idx()[0]) * Int32(3) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(3)
        live_rows = load_live_rows(rows, live_rows_ptr)

        x_base = x.toint()
        suh_base = suh.toint()
        out_base = out.toint() + out_offset
        row_stride = Int64(self.k * 2)
        sc = Float32(self.inv_sqrt_m)

        if cutlass.const_expr(self.groups == 1):
            col_b = (lane * Int32(4)).to(Int64) * Int64(2)
            suh_hoisted = None
            if cutlass.const_expr(self.mix <= 16):
                suh_hoisted = _load_suh_v2_u32_list(suh_base + col_b, self.mix)
            while task < live_rows:
                r_off = task.to(Int64) * row_stride
                _stream_mix_quad_row(
                    x_base + r_off + col_b, suh_base + col_b, out_base + r_off + col_b,
                    self.mix, sc, suh_hoisted,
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
                    x_base + r_off + col_b, suh_base + col_b, out_base + r_off + col_b,
                    self.mix, sc, None,
                )
                task += step

    # ------------------------------------------------------------------ #
    # 2. Full H_R CTA Kernel for R in (2048, 4096) (8 warps, 8/16 KiB SMEM)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def wide_cta_kernel(
        self, x: cute.Pointer, suh: cute.Pointer, out: cute.Pointer, block_scales: cute.Pointer,
        out_offset: Int64, rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        """8-warp bank-conflict-free SMEM-transpose CTA for full H_2048 / H_4096 (bf16, f16, a8, a8_t6)."""
        from ._fitq_a8 import _ld_shared_f32

        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        live_rows = load_live_rows(rows, live_rows_ptr)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._cta_smem_storage())
        s_buf = shared_ptr_to_u32(storage.buf.data_ptr())
        s_bias = shared_ptr_to_u32(storage.bias.data_ptr())

        x_base = x.toint()
        suh_base = suh.toint()
        out_base = out.toint() + out_offset
        row_stride = Int64(self.k * 2)

        lane_b = lane & Int32(self.mix - 1)
        lane_half = lane >> Int32(4)  # 0..1 for mix==16 (R=2048); unused for mix==32 (R=4096)
        blocks_per_warp = self.mix // 8  # 2 for R=2048, 4 for R=4096

        # Precompute XOR-swizzled SMEM store addresses for Step 1 (0 bank conflicts).
        # Quad (b, q) is stored at s_buf + (b * 32 + (q ^ b)) * 16 bytes.
        s_row_b = s_buf + lane_b * Int32(512)
        if cutlass.const_expr(self.mix == 32):
            q0 = warp * Int32(4)
            st_off0 = s_row_b + (q0 ^ lane_b) * Int32(16)
            st_off1 = s_row_b + ((q0 + Int32(1)) ^ lane_b) * Int32(16)
            st_off2 = s_row_b + ((q0 + Int32(2)) ^ lane_b) * Int32(16)
            st_off3 = s_row_b + ((q0 + Int32(3)) ^ lane_b) * Int32(16)
            col_a0 = (lane_b * Int32(BLOCK) + warp * Int32(16)).to(Int64) * Int64(2)
            col_b0 = col_a0 + Int64(16)
        else:
            q0 = warp * Int32(4) + lane_half * Int32(2)
            st_off0 = s_row_b + (q0 ^ lane_b) * Int32(16)
            st_off1 = s_row_b + ((q0 + Int32(1)) ^ lane_b) * Int32(16)
            col_a0 = (lane_b * Int32(BLOCK) + warp * Int32(16) + lane_half * Int32(8)).to(Int64) * Int64(2)

        # Hoist suh once when groups == 1 and mix == 16 (4 regs); for mix == 32 load from L1 (8 KiB) to stay <=64 regs.
        if cutlass.const_expr(self.groups == 1 and self.mix == 16):
            sa0, sa1, sa2, sa3 = ld_global_nc_v4_u32(suh_base + col_a0)

        per = live_rows // gdim
        rem = live_rows - per * gdim
        count = per + (bid < rem).to(Int32)
        if count > Int32(0):
            row = bid * per + min(bid, rem)
            done = Int32(0)
            while done < count:
                r_off = row.to(Int64) * row_stride
                bias = Float32(0.0)
                for grp in cutlass.range_constexpr(self.groups):
                    grp_b = Int64(grp * self.rotation * 2)
                    first_kb = Int32(grp * self.mix)
                    # Step 1: H_m across blocks via warp shuffles -> XOR-swizzled FP32 SMEM.
                    if cutlass.const_expr(self.groups == 1 and self.mix == 16):
                        xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_base + r_off + col_a0)
                        v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(xa0, xa1, xa2, xa3, sa0, sa1, sa2, sa3)
                        v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                            v0, v1, v2, v3, v4, v5, v6, v7, lane_b, self.mix_stages
                        )
                        _st_shared_v4_f32(st_off0, v0, v1, v2, v3)
                        _st_shared_v4_f32(st_off1, v4, v5, v6, v7)
                    else:
                        xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_base + r_off + grp_b + col_a0)
                        ga0, ga1, ga2, ga3 = ld_global_nc_v4_u32(suh_base + grp_b + col_a0)
                        v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(xa0, xa1, xa2, xa3, ga0, ga1, ga2, ga3)
                        v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                            v0, v1, v2, v3, v4, v5, v6, v7, lane_b, self.mix_stages
                        )
                        _st_shared_v4_f32(st_off0, v0, v1, v2, v3)
                        _st_shared_v4_f32(st_off1, v4, v5, v6, v7)
                        if cutlass.const_expr(self.mix == 32):
                            xb0, xb1, xb2, xb3 = ld_global_nc_v4_u32(x_base + r_off + grp_b + col_b0)
                            gb0, gb1, gb2, gb3 = ld_global_nc_v4_u32(suh_base + grp_b + col_b0)
                            v0, v1, v2, v3, v4, v5, v6, v7 = _unpack_and_mul_8(xb0, xb1, xb2, xb3, gb0, gb1, gb2, gb3)
                            v0, v1, v2, v3, v4, v5, v6, v7 = _shfl_butterfly_8(
                                v0, v1, v2, v3, v4, v5, v6, v7, lane_b, 5
                            )
                            _st_shared_v4_f32(st_off2, v0, v1, v2, v3)
                            _st_shared_v4_f32(st_off3, v4, v5, v6, v7)

                    cute.arch.sync_threads()

                    # Step 2: Each warp owns mix//8 blocks; read bank-conflict-free quad, run H_128 * (1/sqrt(R)), store.
                    for bi in cutlass.range_constexpr(blocks_per_warp):
                        b = warp * Int32(blocks_per_warp) + Int32(bi)
                        h0, h1, h2, h3 = _ld_shared_v4_f32(s_buf + b * Int32(512) + (lane ^ b) * Int32(16))
                        h0, h1, h2, h3 = _had128_quad_scaled(h0, h1, h2, h3, lane, self.inv_sqrt_r)
                        kb = first_kb + b
                        if cutlass.const_expr(self.a8):
                            share = self._store_a8(out_base, rows, row, kb, lane, h0, h1, h2, h3)
                            if cutlass.const_expr(self.t6):
                                bias = bias - share
                        else:
                            self._store_rotated(out_base, block_scales, row, kb, lane, h0, h1, h2, h3)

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

                done += Int32(1)
                row += Int32(1)
                if done < count:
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

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._bias_smem_storage())
        s_bias = shared_ptr_to_u32(storage.bias.data_ptr())

        x_base, suh_base, out_base = x.toint(), suh.toint(), out.toint() + out_offset
        warps_cta = min(self.groups, 8)
        per = live_rows // gdim
        rem = live_rows - per * gdim
        count = per + (bid < rem).to(Int32)
        if count > Int32(0):
            row = bid * per + min(bid, rem)
            done = Int32(0)
            while done < count:
                bias = Float32(0.0)
                grp = warp
                while grp < Int32(self.groups):
                    bias = bias + self._run_small_group_inline(
                        x_base, suh_base, out_base, block_scales, rows, row, grp, lane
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
                done += Int32(1)
                row += Int32(1)
                if done < count:
                    cute.arch.sync_threads()
