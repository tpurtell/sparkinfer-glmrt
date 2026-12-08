"""Native trellis linear for the MC-FITQ codebooks.

The decode kernels are those of :class:`NativeTrellisLinear`, with FITQ decode
selected at compile time. Every route stores the integer-code GEMM; one
trailing kernel then applies the per-output row scale and the code unit, so the
result is independent of the route and of the row count.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from b12x._lib.intrinsics import u32_as_f32
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq import FITQ_BITS, FITQ_OUTPUT_UNIT_BITS, is_fitq
from ._native import (
    _PREFILL_BM, _PREFILL_BN, _PREFILL_MIN_ROWS, NativeTrellisLinear, _kernel_rows,
)


@cute.jit
def fitq_row_scale(row_scales: Int64, col: Int32, unit_bits: cutlass.Constexpr) -> Float32:
    """FP32 factor of output feature ``col``: ``fp32(srow[col]) * unit``.

    ``row_scales`` addresses the FP16 vector after the payload tiles. The
    unfused ``scale_rows`` and the fused K8 egress share it bit for bit.
    """
    return _side_value(row_scales, col) * u32_as_f32(cutlass.Uint32(unit_bits))


def native_trellis_linear(g):
    """The native trellis core for a geometry, FITQ codebooks included."""
    return FitqTrellisLinear(g) if is_fitq(g["codebook"]) else NativeTrellisLinear(g)


class FitqTrellisLinear(NativeTrellisLinear):
    def __init__(self, g):
        if g["bits"] != FITQ_BITS[g["codebook"]]:
            raise ValueError(f"{g['codebook']} requires K{FITQ_BITS[g['codebook']]}")
        if g.get("compact_head_shard"):
            raise ValueError("fitq codebooks have no compact head shard route")
        super().__init__(g)
        # FP16 row scales follow the tiles in every payload operand.
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq]

    @cute.jit
    def __call__(self, inputs: cute.Tensor, payload: cute.Tensor,
                 scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                 rows: Int32, rotation_id: Int32, cta_limit: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None and self.live_unsupported is not None):
            raise ValueError(f"NativeTrellisLinear live_rows_ptr: {self.live_unsupported}")
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id < Int32(self.rotations) and cta_limit > Int32(0):
            if cutlass.const_expr(self.max_rows >= _PREFILL_MIN_ROWS):
                if rows >= Int32(_PREFILL_MIN_ROWS):
                    prefill_tiles = ((rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)) * Int32(self.n // _PREFILL_BN)
                    self._launch_multiply_prefill(
                        inputs, payload, scales, output, rows, rotation_id,
                        Int32(0), Int32(0), Int32(0), prefill_tiles, cta_limit, stream)
                else:
                    self._fitq_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            else:
                self._fitq_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            self.scale_rows(payload, output, rows, live_rows_ptr).launch(
                grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)

    @cute.jit
    def _fitq_decode(self, inputs: cute.Tensor, payload: cute.Tensor,
                     scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                     rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                     live_rows_ptr: cute.Pointer | None = None):
        # plain8 words need no neighbour lane, so every K8 decode route serves them,
        # the GLM Flash K8 routes included (same dispatch as NativeTrellisLinear._decode).
        if cutlass.const_expr(self.bits == 8 and self.glmf_k8 is not None):
            if rows <= Int32(64):
                if cutlass.const_expr(self.glmf_k8.stock_narrow):
                    if rows <= Int32(8):
                        self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    else:
                        self.glmf_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream)
                else:
                    self.glmf_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream)
            else:
                self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        elif cutlass.const_expr(self.bits == 8):
            self._decode_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        else:
            self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def call_grouped(self, inputs: cute.Tensor,
                     payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     scales: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     partial: cute.Tensor,
                     outputs: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                     rows: Int32, rotation_id: Int32, cta_limit: Int32,
                     stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None and self.live_unsupported is not None):
            raise ValueError(f"NativeTrellisLinear live_rows_ptr: {self.live_unsupported}")
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id + Int32(3) < Int32(self.rotations) and cta_limit > Int32(0):
            self._generic_grouped(inputs, payloads, scales, partial, outputs, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            self.scale_rows_grouped(payloads, outputs, rows, live_rows_ptr).launch(
                grid=(min(rows * Int32(4 * (self.n // 128)), cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)

    def _refuse(self, *args, **kwargs):
        raise ValueError("this trellis route has no FITQ decode")

    # Routes whose kernels decode MCG/MUL1 only; the dispatch above never selects them.
    _generic_call = _decode = _decode_existing = _gemini_decode = _refuse
    _decode_k6 = _decode_k6_astra = _launch_parallel_k128 = _launch_head_tile = _refuse
    _launch_p128_swizzled = _launch_p128x96_swizzled = _launch_p64_swizzled = _refuse
    call_static_prefill = _refuse

    @cute.jit
    def _row_scale(self, payload_ptr: Int64, col: Int32) -> Float32:
        return fitq_row_scale(payload_ptr + Int64(self.row_scale_offset), col, self.output_unit_bits)

    @cute.kernel
    def scale_rows(self, payload: cute.Tensor, output: cute.Tensor, rows: Int32,
                   live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        while task < rows * Int32(self.n // 128):
            row, col = task // Int32(self.n // 128), (task % Int32(self.n // 128)) * Int32(128) + Int32(tid)
            index = row.to(Int64) * Int64(self.n) + col.to(Int64)
            output[index] = output[index] * self._row_scale(payload.iterator.toint(), col)
            task += step

    @cute.kernel
    def scale_rows_grouped(self, payloads: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                           outputs: tuple[cute.Tensor, cute.Tensor, cute.Tensor, cute.Tensor],
                           rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        n_blocks = Int32(self.n // 128)
        group_blocks = Int32(4 * (self.n // 128))
        while task < rows * group_blocks:
            row = task // group_blocks
            rem = task % group_blocks
            proj = rem // n_blocks
            col = (rem % n_blocks) * Int32(128) + Int32(tid)
            index = row.to(Int64) * Int64(self.n) + col.to(Int64)
            if proj == Int32(0):
                outputs[0][index] = outputs[0][index] * self._row_scale(payloads[0].iterator.toint(), col)
            elif proj == Int32(1):
                outputs[1][index] = outputs[1][index] * self._row_scale(payloads[1].iterator.toint(), col)
            elif proj == Int32(2):
                outputs[2][index] = outputs[2][index] * self._row_scale(payloads[2].iterator.toint(), col)
            else:
                outputs[3][index] = outputs[3][index] * self._row_scale(payloads[3].iterator.toint(), col)
            task += step
