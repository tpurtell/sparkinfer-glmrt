"""Readers of the unweighted tensor-parallel expert reply records."""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import cvt_e4m3_to_f32_via_f16
from b12x.moe._shared.kernels.w4a16.expert_partial import INTEGER_FORMATS, decode_fp4, partial_row_bytes
from .pointwise import _add, _mul, _view


@dsl_user_op
def _ue8m0_scale(code, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(T.f32(), [Uint32(code).ir_value()],
        "{ .reg .b32 bits; .reg .pred zero; shl.b32 bits, $1, 23; "
        "setp.eq.u32 zero, $1, 0; @zero mov.b32 bits, 4194304; mov.b32 $0, bits; }",
        "=f,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


class PartialReader:
    # A reader of the "i8" / "i8r" records sums whole 128-column blocks (and undoes the
    # rotation itself); partial() and rank_sum() read one column at a time.
    reads_integer = False

    def __init__(self, width, topk, format):
        if format in INTEGER_FORMATS and not self.reads_integer:
            raise ValueError(f"{type(self).__name__} has no reader for the {format} record")
        self.width, self.topk, self.format = width, topk, format
        self.stride = partial_row_bytes(width, format)

    @cute.jit
    def partial(self, data: cute.Tensor, base: Int64, col: Int64):
        value = Float32(0.0)
        if cutlass.const_expr(self.format == "bf16"):
            value = Float32(data[base + col])
        elif cutlass.const_expr(self.format == "nvfp4"):
            code = Uint32(data[base + col // Int64(2)])
            code = (code >> (Uint32(col % Int64(2)) * Uint32(4))) & Uint32(15)
            scale = cvt_e4m3_to_f32_via_f16(Uint32(data[base + Int64(self.width // 2) + col // Int64(16)]))
            value = _mul(decode_fp4(code), scale)
        elif cutlass.const_expr(self.format == "nvfp4r"):
            # Row-scaled NVFP4 (expert_partial.py): this is the block value only. The record's
            # value also needs its row scale, which rank_sum applies once per rank; a new
            # caller of partial() must do the same.
            code = Uint32(data[base + col // Int64(2)])
            code = (code >> (Uint32(col % Int64(2)) * Uint32(4))) & Uint32(15)
            scale = cvt_e4m3_to_f32_via_f16(Uint32(data[base + Int64(self.width // 2) + col // Int64(16)]))
            value = _mul(decode_fp4(code), scale)
        else:
            code = Uint32(data[base + col])
            scale = _ue8m0_scale(Uint32(data[base + Int64(self.width) + col // Int64(32)]))
            value = _mul(cvt_e4m3_to_f32_via_f16(code), scale)
        return value

    @cute.jit
    def rank_sum(self, regions, region, route, col, ranks):
        summed = Float32(0.0)
        stride = self.width if self.format == "bf16" else self.stride
        base = (region * Int64(self.topk) + Int64(route)) * Int64(stride)
        for rank in cutlass.range(ranks, unroll=1):
            data = _view(cute.make_ptr(BFloat16 if self.format == "bf16" else Uint8,
                Int64(regions[Int64(rank)]), cute.AddressSpace.gmem, assumed_align=16))
            value = self.partial(data, base, col)
            if cutlass.const_expr(self.format == "nvfp4r"):
                # Exact: E2M1 * E4M3 has six significant bits and the row scale is a power of two.
                row_scales = _view(cute.make_ptr(Float32, Int64(regions[Int64(rank)]) + base
                    + Int64(self.width // 2 + self.width // 16), cute.AddressSpace.gmem, assumed_align=16))
                value = _mul(value, Float32(row_scales[Int64(0)]))
            summed = _add(summed, value)
        return summed
