"""Shared native pointwise boundaries with explicit operand precision.

No allocations, live-size specialization, or checkpoint conversions at launch.
The dense residual remains F32; BF16 materialization is explicit at projection,
Q/K norm -> RoPE, sigmoid gate, and post-SiLU product boundaries. Indexer norm
parameters may be F32 on disk but must enter these programs as BF16 operands.
"""
from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4, div_rn_f32, ld_global_nc_v2_u32, ld_global_nc_v4_u32, ld_global_v2_u32,
    ld_global_v4_f32, ld_global_v4_u32, pack_f32x2_to_bfloat2, rsqrt_approx_ftz_f32,
    st_global_v2_u32, st_global_v4_u32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.attention._shared.gqa_int_cache import store_int_head_strided32, zero_record_pad

from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _fp8_scale, _warp_max, _warp_sum
from ._fp8_moe_kernels import _post_silu_product
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4_kernels import _sigmoid


@dsl_user_op
def _mul(a: Float32, b: Float32, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip),
        Float32(b).ir_value(loc=loc, ip=ip)], "mul.rn.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _add(a: Float32, b: Float32, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip),
        Float32(b).ir_value(loc=loc, ip=ip)], "add.rn.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _sub(a: Float32, b: Float32, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip),
        Float32(b).ir_value(loc=loc, ip=ip)], "sub.rn.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _fma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip),
        Float32(b).ir_value(loc=loc, ip=ip), Float32(c).ir_value(loc=loc, ip=ip)],
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _sqrt_rn(a: Float32, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(T.f32(), [Float32(a).ir_value(loc=loc, ip=ip)],
        "sqrt.rn.f32 $0, $1;", "=f,f", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT))


@cute.jit
def _view(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


def _positive(name, value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _dtype(value):
    if value not in (torch.float32, torch.bfloat16):
        raise ValueError("pointwise dtype must be float32 or bfloat16")
    return value


class AffineNorm:
    """One warp per head; native D192 Q/K uses the deployed fixed lane fold.

    Inputs/weights are typed by the ABI. D192/R64: 16 logical lanes, each
    three adjacent four-value vectors. D192/R192: 32 lanes, eight contiguous
    values with zero padding. Both use ascending XOR reduction and FMA lanes.
    Other norms use a fixed striped scalar sum independent of live rows.
    """
    def __init__(self, width, heads, eps, zero_centered, subtract_mean, bias, rotary,
                 round_normalized_before_weight=False):
        if width <= 0 or heads <= 0 or rotary < 0 or rotary > width or rotary % 2:
            raise ValueError("invalid affine norm geometry")
        if width == 192 and rotary not in (0, 64, 192):
            raise ValueError("D192 Q/K rotary span must be 64 or 192")
        _positive("epsilon", eps)
        self.width, self.heads, self.eps = int(width), int(heads), float(eps)
        self.zero_centered, self.subtract_mean, self.bias = zero_centered, subtract_mean, bias
        self.rotary = int(rotary)
        self.round_normalized_before_weight = bool(round_normalized_before_weight)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, bias, cos, sin, positions, out).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(x, weight, bias, cos, sin, positions, out, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, bias, cos, sin, positions, out, rows, stream)

    @cute.jit
    def _normalized(self, x: cute.Tensor, weight: cute.Tensor, bias: cute.Tensor,
                    base: Int64, dim: Int32, mean: Float32, inv: Float32):
        w = Float32(weight[dim])
        if cutlass.const_expr(self.zero_centered):
            w = _add(w, Float32(1.0))
        if cutlass.const_expr(self.round_normalized_before_weight):
            normalized = _mul(_sub(Float32(x[base + Int64(dim)]), mean), inv)
            value = _mul(Float32(normalized.to(BFloat16)), w)
        else:
            value = _mul(_mul(_sub(Float32(x[base + Int64(dim)]), mean), inv), w)
        if cutlass.const_expr(self.bias):
            value = _add(value, Float32(bias[dim]))
        return _bf16(value)

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
               cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        x, weight, bias = _view(x), _view(weight), _view(bias)
        cos, sin, positions, out = _view(cos), _view(sin), _view(positions), _view(out)
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        head = Int64(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        base = (row * Int64(self.heads) + head) * Int64(self.width)
        squares, total = Float32(0.0), Float32(0.0)
        if cutlass.const_expr(self.width == 192 and self.rotary == 64):
            if lane < Int32(16):
                for block in cutlass.range_constexpr(3):
                    for element in cutlass.range_constexpr(4):
                        dim = Int64(block * 64 + element) + Int64(lane) * Int64(4)
                        v = Float32(x[base + dim])
                        squares = _fma(v, v, squares)
        elif cutlass.const_expr(self.width == 192 and self.rotary == 192):
            for element in cutlass.range_constexpr(8):
                dim = lane * Int32(8) + Int32(element)
                v = Float32(0.0)
                if dim < Int32(192):
                    v = Float32(x[base + Int64(dim)])
                squares = _fma(v, v, squares)
        else:
            for chunk in cutlass.range_constexpr((self.width + 31) // 32):
                dim = Int32(chunk * 32) + lane
                if dim < Int32(self.width):
                    v = Float32(x[base + Int64(dim)])
                    squares = _add(squares, _mul(v, v))
                    total = _add(total, v)
        squares = _warp_sum(squares)
        mean = Float32(0.0)
        variance = div_rn_f32(squares, Float32(self.width))
        if cutlass.const_expr(self.subtract_mean):
            mean = div_rn_f32(_warp_sum(total), Float32(self.width))
            variance = _sub(variance, _mul(mean, mean))
        inv = rsqrt_approx_ftz_f32(_add(variance, Float32(self.eps)))
        for chunk in cutlass.range_constexpr((self.width + 31) // 32):
            dim = Int32(chunk * 32) + lane
            if dim < Int32(self.width):
                value = self._normalized(x, weight, bias, base, dim, mean, inv)
                if cutlass.const_expr(self.rotary > 0):
                    half = Int32(self.rotary // 2)
                    if dim < Int32(self.rotary):
                        pair = dim % half
                        real = self._normalized(x, weight, bias, base, pair, mean, inv)
                        imag = self._normalized(x, weight, bias, base, pair + half, mean, inv)
                        position = Int64(positions[row])
                        cache_at = position * Int64(self.rotary // 2) + Int64(pair)
                        c, s = Float32(cos[cache_at]), Float32(sin[cache_at])
                        if dim < half:
                            value = _sub(_mul(real, c), _mul(imag, s))
                        else:
                            value = _fma(real, s, _mul(imag, c))
                out[base + Int64(dim)] = value.to(BFloat16)


class RuntimeAffineNorm(AffineNorm):
    """Runtime epsilon ABI; keep the legacy constant kernel unchanged for AOT users."""

    def __init__(self, width, heads, eps, zero_centered, subtract_mean, bias, rotary,
                 vector_io=False):
        super().__init__(width, heads, eps, zero_centered, subtract_mean, bias, rotary)
        self.vector_io = bool(vector_io)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                rows: Int32, epsilon: Float32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, bias, cos, sin, positions, out, epsilon).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(x, weight, bias, cos, sin, positions, out, epsilon, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                 rows: Int32, epsilon: Float32, stream: cuda.CUstream):
        self._launch(x, weight, bias, cos, sin, positions, out, rows, epsilon, stream)

    @cute.jit
    def _wide(self, x_addr: Int64, w_addr: Int64, out_addr: Int64, x: cute.Tensor,
              weight: cute.Tensor, out: cute.Tensor, base: Int64, lane: Int32,
              epsilon: Float32):
        # Keep the reduction's striped operands in registers before the chain;
        # the per-lane accumulation order is the generic path's, so the
        # reduction stays bit-identical.
        held = []
        squares, total = Float32(0.0), Float32(0.0)
        for chunk in cutlass.range_constexpr(self.width // 32):
            held.append(Float32(x[base + Int64(chunk * 32) + Int64(lane)]))
        for value in held:
            squares = _add(squares, _mul(value, value))
            if cutlass.const_expr(self.subtract_mean):
                total = _add(total, value)
        squares = _warp_sum(squares)
        mean = Float32(0.0)
        variance = div_rn_f32(squares, Float32(self.width))
        if cutlass.const_expr(self.subtract_mean):
            mean = div_rn_f32(_warp_sum(total), Float32(self.width))
            variance = _sub(variance, _mul(mean, mean))
        inv = rsqrt_approx_ftz_f32(_add(variance, epsilon))
        self._vector_rows(x_addr, w_addr, out_addr, x, weight, out, base, lane, mean, inv)

    @cute.jit
    def _vector_rows(self, x_addr: Int64, w_addr: Int64, out_addr: Int64, x: cute.Tensor,
                     weight: cute.Tensor, out: cute.Tensor, base: Int64, lane: Int32,
                     mean: Float32, inv: Float32):
        # Per-lane contiguous vector chunks; the per-element math and its
        # rounding are the scalar path's.  compile_program declares every
        # operand pointer 16-byte aligned, and width % 256 == 0 makes each row
        # base a multiple of 1024 B (F32) / 512 B (BF16), so this chunk's
        # accesses are 16-byte aligned.
        for chunk in cutlass.range_constexpr(self.width // 256):
            first = Int64(chunk * 256) + Int64(lane) * Int64(8)
            x0, x1, x2, x3 = ld_global_v4_f32(x_addr + (base + first) * Int64(4))
            x4, x5, x6, x7 = ld_global_v4_f32(x_addr + (base + first) * Int64(4) + Int64(16))
            w0, w1, w2, w3 = ld_global_v4_f32(w_addr + first * Int64(4))
            w4, w5, w6, w7 = ld_global_v4_f32(w_addr + first * Int64(4) + Int64(16))
            normalized = []
            for value, weight_value in ((x0, w0), (x1, w1), (x2, w2), (x3, w3),
                                        (x4, w4), (x5, w5), (x6, w6), (x7, w7)):
                if cutlass.const_expr(self.zero_centered):
                    weight_value = _add(weight_value, Float32(1.0))
                normalized.append(_mul(_mul(_sub(value, mean), inv), weight_value))
            st_global_v4_u32(out_addr + (base + first) * Int64(2),
                pack_f32x2_to_bfloat2(normalized[0], normalized[1]),
                pack_f32x2_to_bfloat2(normalized[2], normalized[3]),
                pack_f32x2_to_bfloat2(normalized[4], normalized[5]),
                pack_f32x2_to_bfloat2(normalized[6], normalized[7]))

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
               cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
               epsilon: Float32, rows: Int32 | None = None,
               live_rows_ptr: cute.Pointer | None = None):
        x_addr, w_addr, out_addr = (Int64(x.toint()), Int64(weight.toint()),
                                    Int64(out.toint()))
        x, weight, bias = _view(x), _view(weight), _view(bias)
        cos, sin, positions, out = _view(cos), _view(sin), _view(positions), _view(out)
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        head = Int64(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        base = (row * Int64(self.heads) + head) * Int64(self.width)
        wide = (self.vector_io and self.rotary == 0 and not self.bias
                and self.width % 256 == 0)
        if cutlass.const_expr(wide):
            self._wide(x_addr, w_addr, out_addr, x, weight, out, base, lane, epsilon)
        else:
            squares, total = Float32(0.0), Float32(0.0)
            if cutlass.const_expr(self.width == 192 and self.rotary == 64):
                if lane < Int32(16):
                    for block in cutlass.range_constexpr(3):
                        for element in cutlass.range_constexpr(4):
                            dim = Int64(block * 64 + element) + Int64(lane) * Int64(4)
                            v = Float32(x[base + dim])
                            squares = _fma(v, v, squares)
            elif cutlass.const_expr(self.width == 192 and self.rotary == 192):
                for element in cutlass.range_constexpr(8):
                    dim = lane * Int32(8) + Int32(element)
                    v = Float32(0.0)
                    if dim < Int32(192):
                        v = Float32(x[base + Int64(dim)])
                    squares = _fma(v, v, squares)
            else:
                for chunk in cutlass.range_constexpr((self.width + 31) // 32):
                    dim = Int32(chunk * 32) + lane
                    if dim < Int32(self.width):
                        v = Float32(x[base + Int64(dim)])
                        squares = _add(squares, _mul(v, v))
                        total = _add(total, v)
            squares = _warp_sum(squares)
            mean = Float32(0.0)
            variance = div_rn_f32(squares, Float32(self.width))
            if cutlass.const_expr(self.subtract_mean):
                mean = div_rn_f32(_warp_sum(total), Float32(self.width))
                variance = _sub(variance, _mul(mean, mean))
            inv = rsqrt_approx_ftz_f32(_add(variance, epsilon))
            for chunk in cutlass.range_constexpr((self.width + 31) // 32):
                dim = Int32(chunk * 32) + lane
                if dim < Int32(self.width):
                    value = self._normalized(x, weight, bias, base, dim, mean, inv)
                    if cutlass.const_expr(self.rotary > 0):
                        half = Int32(self.rotary // 2)
                        if dim < Int32(self.rotary):
                            pair = dim % half
                            real = self._normalized(x, weight, bias, base, pair, mean, inv)
                            imag = self._normalized(x, weight, bias, base, pair + half, mean, inv)
                            position = Int64(positions[row])
                            cache_at = position * Int64(self.rotary // 2) + Int64(pair)
                            c, s = Float32(cos[cache_at]), Float32(sin[cache_at])
                            if dim < half:
                                value = _sub(_mul(real, c), _mul(imag, s))
                            else:
                                value = _fma(real, s, _mul(imag, c))
                    out[base + Int64(dim)] = value.to(BFloat16)


class _Hy4Bf16RmsNormWide:
    """Single-pass 128-bit vectorized BF16 RMSNorm for Hy4 widths 3072 (384t) and 6144 (768t)."""

    def __init__(self, width: int, eps: float, *, use_pdl: bool):
        if width not in (3072, 6144):
            raise ValueError(f"unsupported Hy4 wide BF16 RMSNorm width {width}")
        self.width = int(width)
        self.eps = float(eps)
        self.use_pdl = bool(use_pdl)
        self.threads = self.width // 8  # 384 (12 warps) for 3072, 768 (24 warps) for 6144
        self.warps = self.threads // 32

    def _storage(self):
        warps = self.warps

        class NormStorage:
            pass

        NormStorage.__annotations__ = {
            "sums": cute.struct.Align[cute.struct.MemRange[Float32, warps], 16],
        }
        return cute.struct(NormStorage)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(Int64(x.toint()), Int64(weight.toint()), Int64(out.toint())).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)
        else:
            self.kernel(Int64(x.toint()), Int64(weight.toint()), Int64(out.toint()),
                        rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.kernel
    def kernel(self, x_addr: Int64, w_addr: Int64, out_addr: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        sums = storage.sums.get_tensor(cute.make_layout((self.warps,), stride=(1,)))

        col = Int64(tidx) * Int64(8)
        # Immutable weight load overlaps with prior PDL kernel.
        w0, w1, w2, w3 = ld_global_nc_v4_u32(w_addr + col * Int64(2))

        if cutlass.const_expr(self.use_pdl):
            if cutlass.const_expr(live_rows_ptr is None):
                cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        row_off = (row * Int64(self.width) + col) * Int64(2)
        xu0, xu1, xu2, xu3 = ld_global_v4_u32(x_addr + row_off)
        x0, x1 = _bf16_lo(xu0), _bf16_hi(xu0)
        x2, x3 = _bf16_lo(xu1), _bf16_hi(xu1)
        x4, x5 = _bf16_lo(xu2), _bf16_hi(xu2)
        x6, x7 = _bf16_lo(xu3), _bf16_hi(xu3)

        sq = ((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3)) + (
            (x4 * x4 + x5 * x5) + (x6 * x6 + x7 * x7)
        )
        sq = _warp_sum(sq)
        if lane == Int32(0):
            sums[warp] = sq
        cute.arch.sync_threads()

        total = Float32(0.0)
        for src in cutlass.range_constexpr(self.warps):
            total = _add(total, sums[src])
        inv = rsqrt_approx_ftz_f32(_add(div_rn_f32(total, Float32(float(self.width))), Float32(self.eps)))

        st_global_v4_u32(
            out_addr + row_off,
            pack_f32x2_to_bfloat2(_mul(_mul(x0, inv), _bf16_lo(w0)), _mul(_mul(x1, inv), _bf16_hi(w0))),
            pack_f32x2_to_bfloat2(_mul(_mul(x2, inv), _bf16_lo(w1)), _mul(_mul(x3, inv), _bf16_hi(w1))),
            pack_f32x2_to_bfloat2(_mul(_mul(x4, inv), _bf16_lo(w2)), _mul(_mul(x5, inv), _bf16_hi(w2))),
            pack_f32x2_to_bfloat2(_mul(_mul(x6, inv), _bf16_lo(w3)), _mul(_mul(x7, inv), _bf16_hi(w3))),
        )


class _Hy4Bf16RmsNorm3072(_Hy4Bf16RmsNormWide):
    """Single-pass 384-thread 128-bit vectorized BF16 RMSNorm for Hy4-flash width=3072."""

    def __init__(self, eps: float, *, use_pdl: bool):
        super().__init__(3072, eps, use_pdl=use_pdl)


class _Hy4Bf16RmsNorm128:
    """Single-pass 64-bit vectorized BF16 RMSNorm for Hy4-flash width=128 (1 warp per row)."""

    def __init__(self, eps: float, *, warps_per_cta: int):
        self.eps = float(eps)
        self.warps_per_cta = int(warps_per_cta)
        self.threads = self.warps_per_cta * 32

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        blocks = (rows + Int32(self.warps_per_cta - 1)) // Int32(self.warps_per_cta)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(Int64(x.toint()), Int64(weight.toint()), Int64(out.toint()), rows).launch(
                grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(Int64(x.toint()), Int64(weight.toint()), Int64(out.toint()), rows,
                        live_rows_ptr).launch(
                grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.kernel
    def kernel(self, x_addr: Int64, w_addr: Int64, out_addr: Int64, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        limit = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            limit = load_live_rows(rows, live_rows_ptr)
            if Int32(cute.arch.block_idx()[0]) * Int32(self.warps_per_cta) >= limit:
                exit_thread()
        row = Int32(cute.arch.block_idx()[0]) * Int32(self.warps_per_cta) + warp
        if row < limit:
            col = Int64(lane) * Int64(4)
            row_off = (Int64(row) * Int64(128) + col) * Int64(2)
            wu0, wu1 = ld_global_nc_v2_u32(w_addr + col * Int64(2))
            xu0, xu1 = ld_global_v2_u32(x_addr + row_off)
            x0, x1 = _bf16_lo(xu0), _bf16_hi(xu0)
            x2, x3 = _bf16_lo(xu1), _bf16_hi(xu1)
            sq = _warp_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3))
            inv = rsqrt_approx_ftz_f32(_add(div_rn_f32(sq, Float32(128.0)), Float32(self.eps)))
            st_global_v2_u32(
                out_addr + row_off,
                pack_f32x2_to_bfloat2(_mul(_mul(x0, inv), _bf16_lo(wu0)), _mul(_mul(x1, inv), _bf16_hi(wu0))),
                pack_f32x2_to_bfloat2(_mul(_mul(x2, inv), _bf16_lo(wu1)), _mul(_mul(x3, inv), _bf16_hi(wu1))),
            )


class _Hy4Bf16RmsNorm:
    """Hy4-only BF16 RMSNorm wrapper preserving the exact AffineNorm ABI."""

    def __init__(self, width: int, eps: float):
        self.width = int(width)
        self.eps = float(eps)
        if self.width in (3072, 6144):
            self.decode = _Hy4Bf16RmsNormWide(self.width, eps, use_pdl=True)
            self.prefill = _Hy4Bf16RmsNormWide(self.width, eps, use_pdl=False)
        else:
            self.decode = _Hy4Bf16RmsNorm128(eps, warps_per_cta=1)
            self.prefill = _Hy4Bf16RmsNorm128(eps, warps_per_cta=4)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if rows > Int32(0):
            if rows <= Int32(64):
                self.decode._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.prefill._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, bias, cos, sin, positions, out, rows, stream)


class _AffineNormLive:
    def __init__(self, launch):
        self.launch = launch

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.launch._launch(x, weight, bias, cos, sin, positions, out, rows, stream,
                            live_rows_ptr=live_rows_ptr)


class _RuntimeAffineNormLive:
    def __init__(self, launch: RuntimeAffineNorm):
        self.launch = launch

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, bias: cute.Pointer,
                 cos: cute.Pointer, sin: cute.Pointer, positions: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, epsilon: Float32, stream: cuda.CUstream):
        self.launch._launch(x, weight, bias, cos, sin, positions, out, rows, epsilon, stream,
                            live_rows_ptr=live_rows_ptr)


class ResidualAdd:
    def __init__(self, width):
        self.width = int(width)

    @cute.jit
    def _launch(self, residual: cute.Pointer, delta: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(residual, delta, out, Int64(rows) * Int64(self.width)).launch(
                grid=((Int64(rows) * Int64(self.width) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)
        else:
            self.kernel(residual, delta, out, Int64(rows) * Int64(self.width),
                        rows, live_rows_ptr).launch(
                grid=((Int64(rows) * Int64(self.width) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, residual: cute.Pointer, delta: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(residual, delta, out, rows, stream)

    @cute.kernel
    def kernel(self, residual: cute.Pointer, delta: cute.Pointer, out: cute.Pointer, count: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        residual, delta, out = _view(residual), _view(delta), _view(out)
        limit = count
        if cutlass.const_expr(live_rows_ptr is not None):
            limit = Int64(load_live_rows(rows, live_rows_ptr)) * Int64(self.width)
            if Int64(cute.arch.block_idx()[0]) * Int64(256) >= limit:
                exit_thread()
        i = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        if i < limit:
            out[i] = _add(Float32(residual[i]), Float32(delta[i]))


class _ResidualAddLive:
    def __init__(self, launch: ResidualAdd):
        self.launch = launch

    @cute.jit
    def __call__(self, residual: cute.Pointer, delta: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.launch._launch(residual, delta, out, rows, stream, live_rows_ptr=live_rows_ptr)


class GatedResidualBf16:
    def __init__(self, width):
        self.width = int(width)

    @cute.jit
    def _launch(self, residual: cute.Pointer, delta: cute.Pointer, gate: cute.Pointer,
                out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        count = Int64(rows) * Int64(self.width)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(residual, delta, gate, out, count).launch(
                grid=((count + Int64(255)) // Int64(256), 1, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(residual, delta, gate, out, count, rows, live_rows_ptr).launch(
                grid=((count + Int64(255)) // Int64(256), 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, residual: cute.Pointer, delta: cute.Pointer, gate: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(residual, delta, gate, out, rows, stream)

    @cute.kernel
    def kernel(self, residual: cute.Pointer, delta: cute.Pointer, gate: cute.Pointer,
               out: cute.Pointer, count: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        residual, delta, gate, out = _view(residual), _view(delta), _view(gate), _view(out)
        limit = count
        if cutlass.const_expr(live_rows_ptr is not None):
            limit = Int64(load_live_rows(rows, live_rows_ptr)) * Int64(self.width)
            if Int64(cute.arch.block_idx()[0]) * Int64(256) >= limit:
                exit_thread()
        i = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        if i < limit:
            col = i % Int64(self.width)
            out[i] = _add(Float32(residual[i]), _mul(Float32(delta[i]), Float32(gate[col]))).to(BFloat16)


class _GatedResidualBf16Live:
    def __init__(self, launch: GatedResidualBf16):
        self.launch = launch

    @cute.jit
    def __call__(self, residual: cute.Pointer, delta: cute.Pointer, gate: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.launch._launch(residual, delta, gate, out, rows, stream, live_rows_ptr=live_rows_ptr)


class HeadGate:
    def __init__(self, heads, dim):
        self.heads, self.dim = int(heads), int(dim)

    @cute.jit
    def _launch(self, x: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, logits, out).launch(grid=(rows, self.heads, 1), block=(256, 1, 1), stream=stream)
        else:
            self.kernel(x, logits, out, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, logits, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        x, logits, out = _view(x), _view(logits), _view(out)
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int64(cute.arch.block_idx()[0]) >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        head = Int64(cute.arch.block_idx()[0]) * Int64(self.heads) + Int64(cute.arch.block_idx()[1])
        gate = _bf16(_sigmoid(Float32(logits[head])))
        for chunk in cutlass.range_constexpr((self.dim + 255) // 256):
            dim = Int64(chunk * 256) + Int64(cute.arch.thread_idx()[0])
            if dim < Int64(self.dim):
                out[head * Int64(self.dim) + dim] = _mul(Float32(x[head * Int64(self.dim) + dim]), gate).to(BFloat16)


class _HeadGateLive:
    def __init__(self, launch: HeadGate):
        self.launch = launch

    @cute.jit
    def __call__(self, x: cute.Pointer, logits: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.launch._launch(x, logits, out, rows, stream, live_rows_ptr=live_rows_ptr)


class RouteWeights:
    """Shared selector owns ids; retain the subtract-after-add mixture rounding."""
    def __init__(self, experts, topk, epsilon, factor):
        self.experts, self.topk = int(experts), int(topk)
        self.epsilon, self.factor = float(epsilon), float(factor)

    @cute.jit
    def _launch(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer,
                out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(logits, bias, ids, out).launch(grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(logits, bias, ids, out, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(logits, bias, ids, out, rows, stream)

    @cute.kernel
    def kernel(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        logits, bias, ids, out = _view(logits), _view(bias), _view(ids), _view(out)
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        if Int32(cute.arch.thread_idx()[0]) == Int32(0):
            values = cute.make_rmem_tensor(cute.make_layout((self.topk,), stride=(1,)), Float32)
            denominator = Float32(0.0)
            for slot in cutlass.range_constexpr(self.topk):
                expert = Int64(ids[row * Int64(self.topk) + Int64(slot)])
                b = Float32(bias[expert])
                p = _sigmoid(Float32(logits[row * Int64(self.experts) + expert]))
                values[slot] = _sub(_add(p, b), b)
                denominator = _add(denominator, values[slot])
            denominator = _add(denominator, Float32(self.epsilon))
            for slot in cutlass.range_constexpr(self.topk):
                out[row * Int64(self.topk) + Int64(slot)] = _mul(div_rn_f32(values[slot], denominator), Float32(self.factor))


class _RouteWeightsLive:
    def __init__(self, launch: RouteWeights):
        self.launch = launch

    @cute.jit
    def __call__(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer,
                 out: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.launch._launch(logits, bias, ids, out, rows, stream, live_rows_ptr=live_rows_ptr)


class PostSilu:
    def __init__(self, width, limit):
        self.width, self.limit = int(width), float(limit)

    @cute.jit
    def _launch(self, gate_up: cute.Pointer, out: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(gate_up, out, Int64(rows) * Int64(self.width)).launch(
                grid=((Int64(rows) * Int64(self.width) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)
        else:
            self.kernel(gate_up, out, Int64(rows) * Int64(self.width), rows, live_rows_ptr).launch(
                grid=((Int64(rows) * Int64(self.width) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, gate_up: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(gate_up, out, rows, stream)

    @cute.kernel
    def kernel(self, gate_up: cute.Pointer, out: cute.Pointer, count: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        gate_up, out = _view(gate_up), _view(out)
        limit = count
        if cutlass.const_expr(live_rows_ptr is not None):
            limit = Int64(load_live_rows(rows, live_rows_ptr)) * Int64(self.width)
            if Int64(cute.arch.block_idx()[0]) * Int64(256) >= limit:
                exit_thread()
        i = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        if i < limit:
            row, col = i // Int64(self.width), i % Int64(self.width)
            base = row * Int64(2 * self.width) + col
            out[i] = Float32(_post_silu_product(Float32(gate_up[base]),
                Float32(gate_up[base + Int64(self.width)]), self.limit)).to(BFloat16)


class _PostSiluLive:
    def __init__(self, launch: PostSilu):
        self.launch = launch

    @cute.jit
    def __call__(self, gate_up: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.launch._launch(gate_up, out, rows, stream, live_rows_ptr=live_rows_ptr)


class PostSiluSplit:
    """``PostSilu`` over separate gate and up planes: independently calibrated
    native projections write separate rows; the arithmetic is identical."""
    def __init__(self, width, limit):
        self.width, self.limit = int(width), float(limit)

    @cute.jit
    def _launch(self, gate: cute.Pointer, up: cute.Pointer, out: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(gate, up, out, Int64(rows) * Int64(self.width)).launch(
                grid=((Int64(rows) * Int64(self.width) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)
        else:
            self.kernel(gate, up, out, Int64(rows) * Int64(self.width),
                        rows, live_rows_ptr).launch(
                grid=((Int64(rows) * Int64(self.width) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, gate: cute.Pointer, up: cute.Pointer, out: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self._launch(gate, up, out, rows, stream)

    @cute.kernel
    def kernel(self, gate: cute.Pointer, up: cute.Pointer, out: cute.Pointer, count: Int64,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        gate, up, out = _view(gate), _view(up), _view(out)
        limit = count
        if cutlass.const_expr(live_rows_ptr is not None):
            limit = Int64(load_live_rows(rows, live_rows_ptr)) * Int64(self.width)
            if Int64(cute.arch.block_idx()[0]) * Int64(256) >= limit:
                exit_thread()
        i = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        if i < limit:
            out[i] = Float32(_post_silu_product(Float32(gate[i]), Float32(up[i]), self.limit)).to(BFloat16)


class _PostSiluSplitLive:
    def __init__(self, launch: PostSiluSplit):
        self.launch = launch

    @cute.jit
    def __call__(self, gate: cute.Pointer, up: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.launch._launch(gate, up, out, rows, stream, live_rows_ptr=live_rows_ptr)


class ScaleProjection:
    def __init__(self, width, outputs, prescale):
        from ._glm_kernels import glm_projection

        self.outputs, self.prescale = int(outputs), float(prescale)
        self.projection = glm_projection(outputs, width)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.projection(x, weight, scratch, rows, stream)
            self.scale(scratch, out, Int64(rows) * Int64(self.outputs)).launch(
                grid=((Int64(rows) * Int64(self.outputs) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)
        else:
            self.projection(x, weight, scratch, rows, stream, live_rows_ptr=live_rows_ptr)
            self.scale(scratch, out, Int64(rows) * Int64(self.outputs),
                       rows, live_rows_ptr).launch(
                grid=((Int64(rows) * Int64(self.outputs) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, scratch, rows, stream)

    @cute.kernel
    def scale(self, projected: cute.Pointer, out: cute.Pointer, count: Int64,
              rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        projected, out = _view(projected), _view(out)
        limit = count
        if cutlass.const_expr(live_rows_ptr is not None):
            limit = Int64(load_live_rows(rows, live_rows_ptr)) * Int64(self.outputs)
            if Int64(cute.arch.block_idx()[0]) * Int64(256) >= limit:
                exit_thread()
        i = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        if i < limit:
            out[i] = _mul(Float32(projected[i]), Float32(self.prescale))


class _ScaleProjectionLive:
    def __init__(self, launch: ScaleProjection):
        self.launch = launch

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self.launch._launch(x, weight, out, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


def fp8_kv_plane_bytes(kv_heads, head_dim):
    """One planar K or V token: E4M3 heads, FP32 descales, zero alignment tail."""
    if kv_heads <= 0 or head_dim not in (128, 192, 256):
        raise ValueError("positive KV heads and D128/D192/D256 required")
    return (int(kv_heads) * (int(head_dim) + 4) + 15) // 16 * 16


class PackBf16KvPlane:
    """Native BF16 single-plane token records; one warp copies one head via 16B vectors."""

    def __init__(self, kv_heads, head_dim):
        if head_dim not in (64, 128, 192, 256) or (head_dim * 2) % 16:
            raise ValueError("BF16 plane requires D64/128/192/256 aligned to 16B")
        self.heads, self.dim = int(kv_heads), int(head_dim)
        self.head_bytes = self.dim * 2
        self.row_bytes = self.heads * self.head_bytes
        self.vectors = self.head_bytes // 16

    @cute.jit
    def _launch(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, out).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(x, out, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane, _, _ = cute.arch.thread_idx()
        self.pack_row(x, out, row, head, lane, Int64(row))

    @cute.jit
    def pack_row(self, x: cute.Pointer, out: cute.Pointer, row, head, lane, slot: Int64):
        src_base = Int64(x.toint()) + (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(self.head_bytes)
        dst_base = Int64(out.toint()) + slot * Int64(self.row_bytes) + Int64(head) * Int64(self.head_bytes)
        for it in cutlass.range_constexpr((self.vectors + 31) // 32):
            vec = Int32(lane) + Int32(it * 32)
            if vec < Int32(self.vectors):
                offset = Int64(vec) * Int64(16)
                w0, w1, w2, w3 = ld_global_v4_u32(src_base + offset)
                st_global_v4_u32(dst_base + offset, w0, w1, w2, w3)


class PackFp8KvPlane:
    """Qwen's per-token/head FP8 contract with a planar, aligned storage owner."""

    def __init__(self, kv_heads, head_dim, page_rows=0):
        self.page_rows = int(page_rows)
        self.heads, self.dim = int(kv_heads), int(head_dim)
        self.row_bytes = fp8_kv_plane_bytes(kv_heads, head_dim)
        self.payload_bytes = self.heads * self.dim
        self.values_per_lane = self.dim // 32

    @cute.jit
    def _launch(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, out).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(x, out, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane, _, _ = cute.arch.thread_idx()
        self.pack_row(x, out, row, head, lane, Int64(row))

    @cute.jit
    def pack_row(self, x: cute.Pointer, out: cute.Pointer, row, head, lane, slot: Int64):
        source = _view(x)
        values = cute.make_rmem_tensor(cute.make_layout((self.values_per_lane,)), Float32)
        base = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(self.dim)
        amax = Float32(0.0)
        for item in cutlass.range_constexpr(self.values_per_lane):
            values[item] = Float32(source[base + Int64(lane) + Int64(item * 32)])
            amax = cutlass.max(amax, cute.math.abs(values[item]))
        scale = _fp8_scale(_warp_max(amax))
        inverse = div_rn_f32(Float32(1.0), scale)
        row_address = Int64(out.toint()) + slot * Int64(self.row_bytes)
        scale_address = row_address + Int64(self.payload_bytes)
        if cutlass.const_expr(self.page_rows > 0):
            page = slot // Int64(self.page_rows)
            token = slot % Int64(self.page_rows)
            page_address = Int64(out.toint()) + page * Int64(self.page_rows * self.row_bytes)
            row_address = page_address + token * Int64(self.payload_bytes)
            scale_address = page_address + Int64(self.page_rows * self.payload_bytes) + token * Int64(self.row_bytes - self.payload_bytes)
        if lane == Int32(0):
            scales = cute.make_tensor(cute.make_ptr(Float32,
                scale_address, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((self.heads,)))
            scales[head] = scale
        words = cute.make_tensor(cute.make_ptr(Uint32,
            row_address + Int64(head) * Int64(self.dim), cute.AddressSpace.gmem, assumed_align=4),
            cute.make_layout((self.dim // 4,)))
        # A lane owns one dimension in each 32-wide stripe; shuffle groups of four
        # into one packed store without requiring D192 to divide into eight lanes.
        for item in cutlass.range_constexpr(self.values_per_lane):
            value = values[item] * inverse
            v1 = cute.arch.shuffle_sync_bfly(value, offset=1)
            v2 = cute.arch.shuffle_sync_bfly(value, offset=2)
            v3 = cute.arch.shuffle_sync_bfly(v1, offset=2)
            if lane % Int32(4) == Int32(0):
                words[(lane + Int32(item * 32)) // Int32(4)] = cvt_f32x4_to_e4m3x4(value, v1, v2, v3)
        if head == Int32(0):
            tail = self.row_bytes - self.payload_bytes - self.heads * 4
            if lane < Int32(tail):
                padding = cute.make_tensor(cute.make_ptr(Uint8,
                    scale_address + Int64(self.heads * 4),
                    cute.AddressSpace.gmem, assumed_align=1), cute.make_layout((max(1, tail),)))
                padding[lane] = Uint8(0)


class PackIntKvPlane:
    """K1 single-plane token records; one warp owns all metadata for a head."""

    def __init__(self, kv_heads, head_dim, kv_format):
        from b12x.attention._shared.kv_int_quant import gqa_record_layout
        if kv_format not in ("i8", "i4") or head_dim not in (64, 128, 192, 256):
            raise ValueError("integer plane requires i8/i4 and D64/128/192/256")
        self.heads, self.dim = int(kv_heads), int(head_dim)
        self.layout = gqa_record_layout(self.heads, self.dim, 0, kv_format)
        self.row_bytes = self.layout.record_bytes

    @cute.jit
    def _launch(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, out).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(x, out, rows, live_rows_ptr).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        lane, _, _ = cute.arch.thread_idx()
        self.pack_row(x, out, row, head, lane, Int64(row))

    @cute.jit
    def pack_row(self, x: cute.Pointer, out: cute.Pointer, row, head, lane, slot: Int64):
        values = cute.make_rmem_tensor(cute.make_layout((self.dim // 32,)), Float32)
        source = _view(x)
        base = (Int64(row) * Int64(self.heads) + Int64(head)) * Int64(self.dim)
        for item in cutlass.range_constexpr(self.dim // 32):
            values[item] = Float32(source[base + Int64(lane) + Int64(item * 32)])
        record = Int64(out.toint()) + slot * Int64(self.row_bytes)
        store_int_head_strided32(values, record, Int32(head), Int32(lane), self.layout, True)
        if head == Int32(0):
            zero_record_pad(record, Int32(lane), self.layout)


class _PackKvPlaneLive:
    def __init__(self, launch):
        self.launch = launch

    @cute.jit
    def __call__(self, x: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.launch._launch(x, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _Bf16ProjectionLive:
    def __init__(self, projection):
        self.projection = projection

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.projection(x, w, out, rows, stream, live_rows_ptr=live_rows_ptr)


def _check_live_rows(live_rows):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be boolean")


def compile_pack_int_kv_plane_aot(*, kv_heads, head_dim=192, kv_format="i8",
                                  live_rows: bool = False):
    """Native contiguous staging writer used by separate K/V cache owners."""
    _check_live_rows(live_rows)
    launch = PackIntKvPlane(kv_heads, head_dim, kv_format)
    callable_ = _PackKvPlaneLive(launch) if live_rows else launch
    return compile_program(callable_, name="pack_int_kv_plane", operands=with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{kv_heads},{head_dim}]"),
        Operand("out", torch.uint8, f"[rows,{launch.row_bytes}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(int(kv_heads), int(head_dim), kv_format) + (("live_rows",) if live_rows else ()),
        geometry=dict(kv_heads=int(kv_heads), head_dim=int(head_dim), kv_format=kv_format,
                      record_bytes=launch.row_bytes, scale_offset=launch.layout.k_scales_offset,
                      zp_offset=launch.layout.k_zps_offset,
                      **({"live_rows": True} if live_rows else {})))


def compile_pack_fp8_kv_plane_aot(*, kv_heads, head_dim=192, live_rows: bool = False):
    _check_live_rows(live_rows)
    launch = PackFp8KvPlane(kv_heads, head_dim)
    callable_ = _PackKvPlaneLive(launch) if live_rows else launch
    return compile_program(callable_, name="pack_fp8_kv_plane", operands=with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{kv_heads},{head_dim}]"),
        Operand("out", torch.uint8, f"[rows,{launch.row_bytes}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(int(kv_heads), int(head_dim)) + (("live_rows",) if live_rows else ()),
        geometry=dict(kv_heads=int(kv_heads), head_dim=int(head_dim), kv_format="fp8",
                      record_bytes=launch.row_bytes, scale_offset=launch.payload_bytes,
                      **({"live_rows": True} if live_rows else {})))


def compile_post_silu_aot(*, width, limit, live_rows: bool = False):
    if width <= 0:
        raise ValueError("width must be positive")
    _positive("limit", limit)
    _check_live_rows(live_rows)
    launch = PostSilu(width, limit)
    callable_ = _PostSiluLive(launch) if live_rows else launch
    return compile_program(callable_, name="post_silu_product", operands=with_live_rows((
        Operand("gate_up", torch.bfloat16, f"[rows,{2 * width}] (gate first)"),
        Operand("out", torch.bfloat16, f"[rows,{width}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(width, limit) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, limit=limit, **({"live_rows": True} if live_rows else {})))


def compile_post_silu_split_aot(*, width, limit, live_rows: bool = False):
    if width <= 0:
        raise ValueError("width must be positive")
    _positive("limit", limit)
    _check_live_rows(live_rows)
    launch = PostSiluSplit(width, limit)
    callable_ = _PostSiluSplitLive(launch) if live_rows else launch
    return compile_program(callable_, name="post_silu_split", operands=with_live_rows((
        Operand("gate", torch.bfloat16, f"[rows,{width}]"),
        Operand("up", torch.bfloat16, f"[rows,{width}]"),
        Operand("out", torch.bfloat16, f"[rows,{width}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(width, limit) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, limit=limit, **({"live_rows": True} if live_rows else {})))


def compile_bf16_projection_aot(*, width, outputs, output_dtype=torch.bfloat16, compensated=False,
                                wide=False, live_rows=False):
    """Canonical BF16 MMA projection, with one explicit output boundary.

    FP32 output preserves the accumulator (router/partial sums); BF16 output
    materializes projection rows before norm, activation or residual updates.
    ``compensated`` opts into K16 compensated FP32 accumulation, with the
    measured live-row tiles of ``COMPENSATED_TILES_BY_ROWS`` where the weight
    shape has them (the entries retile the same canonical accumulation, so
    they emit the canonical kernel's bits) and fixed prefill tiles otherwise;
    the default route and its compile identity stay unchanged.
    ``wide`` adds the measured wide prefill route from the shape's floor
    (``WIDE_PREFILL_MIN_ROWS_BY_SHAPE``), still the same ordered-K16
    uncompensated fold.
    """
    from b12x.gemm.bf16_gemv._skinny import (
        COMPENSATED_TILES_BY_ROWS,
        RoutedBf16Projection,
        TmaBf16Projection,
        wide_prefill_min_rows,
    )

    if width <= 0 or outputs <= 0 or width % 8 or outputs % 8:
        raise ValueError("projection dimensions must be positive multiples of eight")
    if output_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("projection output is BF16 or FP32")
    if not isinstance(compensated, bool) or not isinstance(wide, bool) or not isinstance(live_rows, bool):
        raise ValueError("projection compensated, wide and live_rows must be boolean")
    if compensated and wide:
        raise ValueError("the wide prefill route is uncompensated")
    dtype = BFloat16 if output_dtype == torch.bfloat16 else Float32
    tiles_by_rows = COMPENSATED_TILES_BY_ROWS.get((int(outputs), int(width)), ()) if compensated else ()
    wide_min_rows = wide_prefill_min_rows(outputs, width, 2**31 - 1) if wide else None
    if wide and wide_min_rows is None:
        raise ValueError(f"no measured wide prefill floor for {outputs}x{width}")
    launch = TmaBf16Projection(outputs, width, out_dtype=dtype, tiles_by_rows=tiles_by_rows,
                               compensated=True) \
        if compensated else RoutedBf16Projection(outputs, width, out_dtype=dtype, max_skinny_rows=0,
                                                 wide=wide, wide_min_rows=wide_min_rows)
    launch_key = launch.key()
    exact_row_cap = 2**31 - 1 if compensated else launch.exact_row_cap
    geometry = dict(width=width, outputs=outputs, output_dtype=str(output_dtype), skinny_rows=0)
    if compensated:
        geometry["compensated"] = True
        if tiles_by_rows:
            geometry["tiles_by_rows"] = tiles_by_rows
    if wide:
        geometry["wide"] = True
        geometry["wide_min_rows"] = wide_min_rows
    operands = (
        Operand("x", torch.bfloat16, f"[rows,{width}]"),
        Operand("w", torch.bfloat16, f"[{outputs},{width}]"),
        Operand("out", output_dtype, f"[rows,{outputs}]", "out"),
    )
    if live_rows:
        from ._live_rows import with_live_rows
        if compensated:
            # The 4-warp 64x128 compensated fallback tile already exceeds 255
            # registers (STACK>0) for large K; use the spill-free 4-warp 64x64
            # compensated tile (same ordered-K16 Kahan fold, bitwise identical).
            spill_free = TmaBf16Projection(outputs, width, out_dtype=dtype, tiles_by_rows=(),
                                           compute_warps=4, tile_n=64, num_stages=4,
                                           compensated=True)
            if launch.row_tiled is not None:
                launch.row_tiled.default = spill_free
                launch.kernel = spill_free.kernel
            else:
                launch = spill_free
        operands = with_live_rows(operands, True)
        launch = _Bf16ProjectionLive(launch)
        geometry["live_rows"] = True
    return compile_program(launch, name="bf16_projection", operands=operands,
        scalars=(Scalar("rows"),),
        key=(width, outputs, str(output_dtype), launch_key) + (("live_rows",) if live_rows else ()),
        geometry={**geometry, "exact_row_cap": exact_row_cap})


def compile_bf16_scaled_projection_aot(*, width, outputs, prescale, live_rows: bool = False):
    if width <= 0 or outputs <= 0:
        raise ValueError("projection dimensions must be positive")
    _positive("prescale", prescale)
    _check_live_rows(live_rows)
    launch = ScaleProjection(width, outputs, prescale)
    callable_ = _ScaleProjectionLive(launch) if live_rows else launch
    return compile_program(callable_, name="bf16_scaled_projection", operands=with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{width}]"),
        Operand("weight", torch.bfloat16, f"[{outputs},{width}] (rounded checkpoint weight)"),
        Operand("out", torch.float32, f"[rows,{outputs}]", "out"),
        Operand("scratch", torch.bfloat16, f"[rows,{outputs}]", "scratch")), live_rows),
        scalars=(Scalar("rows"),),
        key=(width, outputs, prescale) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: int(rows) * int(outputs) * 2},
        geometry=dict(width=width, outputs=outputs, prescale=prescale,
                      **({"live_rows": True} if live_rows else {})))


def compile_affine_norm_aot(*, width, heads=1, eps=1e-5, zero_centered=False,
                            subtract_mean=False, bias=False, rotary=0,
                            input_dtype=torch.float32, parameter_dtype=torch.float32,
                            round_normalized_before_weight=False, live_rows: bool = False):
    _check_live_rows(live_rows)
    if round_normalized_before_weight:
        if (eps is None or zero_centered or subtract_mean or bias or rotary
                or input_dtype is not torch.bfloat16 or parameter_dtype is not torch.bfloat16):
            raise ValueError("BF16-before-gamma requires constant-epsilon plain BF16 RMSNorm")
        launch = AffineNorm(width, heads, eps, False, False, False, 0,
                            round_normalized_before_weight=True)
        callable_ = _AffineNormLive(launch) if live_rows else launch
        return compile_program(callable_, name="affine_norm_bf16_before_gamma", operands=with_live_rows((
            Operand("x", torch.bfloat16, f"[rows,{heads},{width}]"),
            Operand("weight", torch.bfloat16, f"[{width}]"),
            Operand("bias", torch.bfloat16, "ignored"),
            Operand("cos", torch.bfloat16, "ignored"),
            Operand("sin", torch.bfloat16, "ignored"),
            Operand("positions", torch.int64, "ignored"),
            Operand("out", torch.bfloat16, f"[rows,{heads},{width}]", "out")), live_rows),
            scalars=(Scalar("rows"),),
            key=(width, heads, eps) + (("live_rows",) if live_rows else ()),
            geometry=dict(width=width, heads=heads, eps=eps,
                          round_normalized_before_weight=True,
                          **({"live_rows": True} if live_rows else {})))
    # None explicitly selects the scalar ABI; the historical default stays constant.
    hy4_bf16_rms = (
        eps == 1e-5
        and width in (128, 3072, 6144)
        and heads == 1
        and not zero_centered
        and not subtract_mean
        and not bias
        and rotary == 0
        and input_dtype is torch.bfloat16
        and parameter_dtype is torch.bfloat16
    )
    launch = (RuntimeAffineNorm(width, heads, 1.0, zero_centered, subtract_mean, bias, rotary,
                                vector_io=input_dtype is torch.float32
                                and parameter_dtype is torch.float32)
              if eps is None else
              _Hy4Bf16RmsNorm(width, eps) if hy4_bf16_rms else
              AffineNorm(width, heads, eps, zero_centered, subtract_mean, bias, rotary))
    if width == 192 and rotary and (subtract_mean or bias):
        raise ValueError("fixed D192 Q/K reduction requires RMSNorm without bias")
    operands = with_live_rows((Operand("x", _dtype(input_dtype), f"[rows,{heads},{width}]"),
        Operand("weight", _dtype(parameter_dtype), f"[{width}]"),
        Operand("bias", parameter_dtype, f"[{width}] (ignored unless bias)"),
        Operand("cos", torch.bfloat16, f"[positions,{rotary // 2}] (ignored unless rotary)"),
        Operand("sin", torch.bfloat16, f"[positions,{rotary // 2}] (ignored unless rotary)"),
        Operand("positions", torch.int64, "[rows] (ignored unless rotary)"),
        Operand("out", torch.bfloat16, f"[rows,{heads},{width}]", "out")), live_rows)
    if eps is None:
        callable_ = _RuntimeAffineNormLive(launch) if live_rows else launch
        return compile_program(callable_, name="affine_norm_runtime_eps", operands=operands,
            scalars=(Scalar("rows"), Scalar("epsilon", "float32")),
            key=(width, heads, zero_centered, subtract_mean, bias, rotary, input_dtype, parameter_dtype)
                + (("live_rows",) if live_rows else ()),
            version=2,
            geometry=dict(width=width, heads=heads, epsilon="runtime_float32", zero_centered=zero_centered,
                subtract_mean=subtract_mean, bias=bias, rotary=rotary,
                **({"live_rows": True} if live_rows else {})))
    callable_ = _AffineNormLive(launch) if live_rows else launch
    return compile_program(callable_, name="affine_norm", operands=operands, scalars=(Scalar("rows"),),
        key=(width, heads, eps, zero_centered, subtract_mean, bias, rotary, input_dtype, parameter_dtype)
            + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, heads=heads, eps=eps, zero_centered=zero_centered,
            subtract_mean=subtract_mean, bias=bias, rotary=rotary,
            **({"live_rows": True} if live_rows else {})))


def compile_residual_add_aot(*, width, delta_dtype=torch.bfloat16, live_rows: bool = False):
    if width <= 0:
        raise ValueError("width must be positive")
    _check_live_rows(live_rows)
    launch = ResidualAdd(width)
    callable_ = _ResidualAddLive(launch) if live_rows else launch
    return compile_program(callable_, name="residual_add_f32", operands=with_live_rows((
        Operand("residual", torch.float32, f"[rows,{width}]"),
        Operand("delta", _dtype(delta_dtype), f"[rows,{width}]"),
        Operand("out", torch.float32, f"[rows,{width}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(width, delta_dtype) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, **({"live_rows": True} if live_rows else {})))


def compile_gated_residual_bf16_aot(*, width, live_rows: bool = False):
    """BF16 residual plus a per-channel BF16 gate times a BF16 update, in F32."""
    if width <= 0:
        raise ValueError("width must be positive")
    _check_live_rows(live_rows)
    launch = GatedResidualBf16(width)
    callable_ = _GatedResidualBf16Live(launch) if live_rows else launch
    return compile_program(callable_, name="gated_residual_bf16", operands=with_live_rows((
        Operand("residual", torch.bfloat16, f"[rows,{width}]"),
        Operand("delta", torch.bfloat16, f"[rows,{width}]"),
        Operand("gate", torch.bfloat16, f"[{width}]"),
        Operand("out", torch.bfloat16, f"[rows,{width}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(width,) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, **({"live_rows": True} if live_rows else {})))


def compile_head_gate_aot(*, heads, dim, logits_dtype=torch.bfloat16, live_rows: bool = False):
    if heads <= 0 or dim <= 0:
        raise ValueError("head gate dimensions must be positive")
    _check_live_rows(live_rows)
    launch = HeadGate(heads, dim)
    callable_ = _HeadGateLive(launch) if live_rows else launch
    return compile_program(callable_, name="head_sigmoid_gate", operands=with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{heads},{dim}]"),
        Operand("logits", _dtype(logits_dtype), f"[rows,{heads}]"),
        Operand("out", torch.bfloat16, f"[rows,{heads},{dim}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(heads, dim, logits_dtype) + (("live_rows",) if live_rows else ()),
        geometry=dict(heads=heads, dim=dim, **({"live_rows": True} if live_rows else {})))


def compile_route_weights_aot(*, experts, topk, epsilon=1e-20, factor=3.0, live_rows: bool = False):
    if topk <= 0 or experts < topk:
        raise ValueError("invalid router dimensions")
    _positive("epsilon", epsilon)
    _positive("factor", factor)
    _check_live_rows(live_rows)
    launch = RouteWeights(experts, topk, epsilon, factor)
    callable_ = _RouteWeightsLive(launch) if live_rows else launch
    return compile_program(callable_, name="sigmoid_route_weights",
        operands=with_live_rows((Operand("logits", torch.float32, f"[rows,{experts}]"),
            Operand("bias", torch.float32, f"[{experts}]"),
            Operand("ids", torch.int32, f"[rows,{topk}] (valid ids from shared selector)"),
            Operand("out", torch.float32, f"[rows,{topk}]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=(experts, topk, epsilon, factor) + (("live_rows",) if live_rows else ()),
        geometry=dict(experts=experts, topk=topk, epsilon=epsilon, factor=factor,
                      **({"live_rows": True} if live_rows else {})))
