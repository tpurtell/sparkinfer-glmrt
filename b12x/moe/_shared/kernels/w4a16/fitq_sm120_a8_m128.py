"""SM120 M=128 shared-weight-decode FITQ/Q A8 prefill kernels.

Shares one decoded weight tile (cached in 32 registers ``b_reg[4, 4, 2]`` across K=128)
across two consecutive 64-row route blocks of the same expert (M=128 logical tiles)
with graceful single-block (M=64) fallback for odd/tail blocks:

- **FC1**: ``1-CTA/SM`` warp-specialized ``M=128, N=256`` (``256`` consumer = 8 warps
  ``1M x 8N`` @ ``232`` regs + ``128`` producer = 4 warps @ ``40`` regs via ``setmaxnreg``,
  ``REG == 168, STACK == 0, LOCAL == 0``). Preserves ``N=256`` (identical activation traffic
  to Base), uses async TMA ``bc_k64`` + ``a32`` rings (``a_stages=3/4, bc_stages=3`` via
  in-place gate-slice reuse with zero dedicated ``up_tmp`` SMEM) and cross-tile producer
  overlap, unconditional dynamic claiming with middle-zone adaptive tail unpairing + 2-pass
  LPT, ``iacc[16]`` + software-pipelined ``LDSM`` + ``b_reg[32]`` (halving weight loads &
  decode ALU), and keeps gate in SMEM (XOR-swizzled FP16 for Q K2/K3, exact per-32-col
  s10 for FITQ K4/K6).
- **FC2**: ``2-CTA/SM`` cooperative ``M=128, N=128`` (4 warps/CTA = 8 compute warps/SM,
  ``REG <= 255, STACK == 0, LOCAL == 0``) with unconditional dynamic claiming, ``2 x a64 +
  2 x B_k128``, software-pipelined ``LDSM``, overlaid 64-row FP32 epilogue, and paired H128
  direct-reduce (also supports ``N=256`` 1-CTA/SM via override).
- 100% bitwise identical to Base M=64 kernels, with exact 64-bit (``Int64``) addressing.
"""

from __future__ import annotations


import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    ld_shared_f32,
    st_shared_i32,
    u32_as_f32,
)


_INV_511 = 1.0 / 511.0
_M128_TILE_STAGES = 2
_WS_M128_PROD_REGS = 40
_WS_M128_CONS_REGS = 232  # 128 * 40 + 256 * 232 = 64512 <= 65536


@dsl_user_op
def _stmatrix_m8n8x4_b16(
    addr: Int32,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store 4 packed m8n8 FP16 MMA fragments to SMEM."""
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w2).ir_value(loc=loc, ip=ip),
            Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tid_x_barrier(*, loc=None, ip=None) -> Int32:
    """Read %tid.x with has_side_effects=True to block PTXAS cross-phase LICM register hoarding."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %tid.x;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_u32_m128(addr: Int32, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


class CoopSM120M128A8Mixin:
    """Mixin adding WS M=128 N=256 FC1 and 2-CTA/SM M=128 N=128 FC2 A8 kernels for SM120."""

    # ------------------------------------------------------------------
    # Shared helpers: pairing claims, A/B loaders, weight decode
    # ------------------------------------------------------------------

    @cute.jit
    def _m128_fc2_fold_meta(
        self,
        wt_smem_p: Int32,
        emax_smem_p: Int32,
        tid: Int32,
        wt_bits: Uint32,
        em_bits: Uint32,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8 import _f32_as_u32, _fabs_f32, _tok_exp_to_int_scales

        wt_f = u32_as_f32(wt_bits)
        s0_p, _s1_p, q0_p, q1_p = _tok_exp_to_int_scales(em_bits, accum_shift)
        if (
            cutlass.const_expr(self.ws_accum_bits == 32)
            and em_bits != Uint32(0)
            and wt_f != Float32(0.0)
            and q1_p == Int32(0)
            and (q0_p <= Int32(0) or _fabs_f32(wt_f) <= Float32(1.0))
        ):
            st_shared_i32(wt_smem_p + tid * Int32(4), Int32(_f32_as_u32(wt_f * s0_p)))
            st_shared_i32(emax_smem_p + tid * Int32(4), Int32(-2147483648))
        else:
            st_shared_i32(wt_smem_p + tid * Int32(4), Int32(wt_bits))
            st_shared_i32(emax_smem_p + tid * Int32(4), Int32(em_bits))

    @cute.jit
    def _m128_fc2_emit_row(
        self,
        h0: Float32, h1: Float32, h2: Float32, h3: Float32,
        sv0: Float32, sv1: Float32, sv2: Float32, sv3: Float32,
        wt: Float32,
        e_max: Uint32,
        tok: Int32,
        accum_slot_base: Int64,
        tok_stride_b: Int64,
        sub_step: Int64,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8 import (
            _f32_to_s32_rni,
            _f32_to_s64_rni,
            _fabs_f32,
            _red_add_s32,
            _red_add_s64,
            _tok_exp_to_int_scales,
        )

        if cutlass.const_expr(self.ws_accum_bits == 32):
            if (e_max & Uint32(0x80000000)) != Uint32(0):
                a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                _red_add_s32(a_ptr, _f32_to_s32_rni((h0 * wt) * sv0))
                _red_add_s32(a_ptr + sub_step, _f32_to_s32_rni((h1 * wt) * sv1))
                _red_add_s32(a_ptr + Int64(2) * sub_step, _f32_to_s32_rni((h2 * wt) * sv2))
                _red_add_s32(a_ptr + Int64(3) * sub_step, _f32_to_s32_rni((h3 * wt) * sv3))
            else:
                s0, s1, q0_s, q1_s = _tok_exp_to_int_scales(e_max, accum_shift)
                if e_max != Uint32(0) and wt != Float32(0.0):
                    y0 = Float32(0.0)
                    y1 = Float32(0.0)
                    y2 = Float32(0.0)
                    y3 = Float32(0.0)
                    if q1_s == Int32(0) and (q0_s <= Int32(0) or _fabs_f32(wt) <= Float32(1.0)):
                        eff_sc = wt * s0
                        y0 = (h0 * eff_sc) * sv0
                        y1 = (h1 * eff_sc) * sv1
                        y2 = (h2 * eff_sc) * sv2
                        y3 = (h3 * eff_sc) * sv3
                    elif q1_s == Int32(0):
                        y0 = ((h0 * s0) * sv0) * wt
                        y1 = ((h1 * s0) * sv1) * wt
                        y2 = ((h2 * s0) * sv2) * wt
                        y3 = ((h3 * s0) * sv3) * wt
                    else:
                        eff_wt = wt * s1
                        y0 = ((h0 * s0) * eff_wt) * sv0
                        y1 = ((h1 * s0) * eff_wt) * sv1
                        y2 = ((h2 * s0) * eff_wt) * sv2
                        y3 = ((h3 * s0) * eff_wt) * sv3
                    a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                    _red_add_s32(a_ptr, _f32_to_s32_rni(y0))
                    _red_add_s32(a_ptr + sub_step, _f32_to_s32_rni(y1))
                    _red_add_s32(a_ptr + Int64(2) * sub_step, _f32_to_s32_rni(y2))
                    _red_add_s32(a_ptr + Int64(3) * sub_step, _f32_to_s32_rni(y3))
        else:
            s0, s1, q0_s, q1_s = _tok_exp_to_int_scales(e_max, accum_shift)
            if e_max != Uint32(0) and wt != Float32(0.0):
                y0 = Float32(0.0)
                y1 = Float32(0.0)
                y2 = Float32(0.0)
                y3 = Float32(0.0)
                if q1_s == Int32(0) and (q0_s <= Int32(0) or _fabs_f32(wt) <= Float32(1.0)):
                    eff_sc = wt * s0
                    y0 = (h0 * eff_sc) * sv0
                    y1 = (h1 * eff_sc) * sv1
                    y2 = (h2 * eff_sc) * sv2
                    y3 = (h3 * eff_sc) * sv3
                elif q1_s == Int32(0):
                    y0 = ((h0 * s0) * sv0) * wt
                    y1 = ((h1 * s0) * sv1) * wt
                    y2 = ((h2 * s0) * sv2) * wt
                    y3 = ((h3 * s0) * sv3) * wt
                else:
                    eff_wt = wt * s1
                    y0 = ((h0 * s0) * eff_wt) * sv0
                    y1 = ((h1 * s0) * eff_wt) * sv1
                    y2 = ((h2 * s0) * eff_wt) * sv2
                    y3 = ((h3 * s0) * eff_wt) * sv3
                y0 = cutlass.select_(sv0 != Float32(0.0), y0, Float32(0.0))
                y1 = cutlass.select_(sv1 != Float32(0.0), y1, Float32(0.0))
                y2 = cutlass.select_(sv2 != Float32(0.0), y2, Float32(0.0))
                y3 = cutlass.select_(sv3 != Float32(0.0), y3, Float32(0.0))
                a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                _red_add_s64(a_ptr, _f32_to_s64_rni(y0))
                _red_add_s64(a_ptr + sub_step, _f32_to_s64_rni(y1))
                _red_add_s64(a_ptr + Int64(2) * sub_step, _f32_to_s64_rni(y2))
                _red_add_s64(a_ptr + Int64(3) * sub_step, _f32_to_s64_rni(y3))
