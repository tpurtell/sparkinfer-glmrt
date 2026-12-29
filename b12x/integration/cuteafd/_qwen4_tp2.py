"""FP32 partial outputs of one GPU's Qwen4 / Qwen4 MoE half programs (``qwen4_tp2_half``).

Each GPU's out projections (GDN, attention) and gated shared down keep their FP32 accumulators;
the engine adds the two GPUs' partials in rank order and rounds to BF16 once.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from b12x.gemm.bf16_gemv._skinny import RoutedBf16Projection, TmaBf16Projection

from ._common import Qwen4Geometry, QwenHybridGeometry
from ._fp8_weights import _Bf16Projection
from ._live_rows import exit_thread, load_live_rows
from ._qwen4_kernels import VEC, Qwen4SharedGate, _bf16, _sigmoid


def fp32_output(g: QwenHybridGeometry, output_dtype: str, fp8: bool = False) -> bool:
    """Whether ``output_dtype`` asks for the FP32 partial, which BF16 Qwen4 / Qwen4 MoE projections give."""
    if output_dtype not in ("bfloat16", "float32"):
        raise ValueError("output_dtype must be bfloat16 or float32")
    if output_dtype == "float32" and (fp8 or not isinstance(g, Qwen4Geometry)):
        raise ValueError("FP32 partials require Qwen4/Qwen4 MoE BF16 projections")
    return output_dtype == "float32"


class Fp32Projection(_Bf16Projection):
    """The BF16 out projection with its FP32 accumulators unrounded, behind the same call."""

    def __init__(self, n: int, k: int, *, fixed_tma: bool = False, fixed_tiles: tuple = ()):
        if fixed_tiles and not fixed_tma:
            raise ValueError("fixed_tiles retile the fixed TMA route only")
        self.inner = (
            TmaBf16Projection(n, k, out_dtype=cutlass.Float32, tiles_by_rows=fixed_tiles)
            if fixed_tma
            else RoutedBf16Projection(n, k, out_dtype=cutlass.Float32, max_skinny_rows=0)
        )
        self.fixed_tma = fixed_tma


class Fp32SharedGate(Qwen4SharedGate):
    """``out = bf16(sigmoid(g)) * o`` over FP32 ``o`` and ``out`` ``[rows, H]``; they may be the same rows."""

    @cute.kernel
    def kernel(self, gate_up: cute.Tensor, o: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        at = (row * Int64(self.hidden) + Int64(cute.arch.thread_idx()[0]) * Int64(VEC)) * Int64(4)
        layout = cute.make_layout((VEC,), stride=(1,))
        gmem = cute.AddressSpace.gmem
        source = cute.make_tensor(cute.make_ptr(Float32, Int64(o.toint()) + at, gmem, assumed_align=16), layout)
        target = cute.make_tensor(cute.make_ptr(Float32, Int64(out.toint()) + at, gmem, assumed_align=16), layout)
        g = _bf16(_sigmoid(Float32(gate_up[row, Int64(self.gate_col)])))
        for k in cutlass.range_constexpr(VEC):
            target[k] = g * source[k]
