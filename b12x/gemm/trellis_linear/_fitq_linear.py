"""Native trellis linear for the MC-FITQ codebooks.

With ``fitq_lane`` the decode rows run :meth:`FitqTrellisLinear.multiply_lane`: every lane decodes one
whole 16x16 tile from registers (a warp covers 128 outputs x 64 inputs), so the
trellis window needs no neighbour lane and no shared-memory staging, and each
lane loads its tile in 16-byte pieces. The geometry follows the FITQ kernels of
TensorFold (https://github.com/ashhart/TensorFold with the Morrowmake FITQ
patch, Apache-2.0), on exact FP16/BF16 tensor cores instead of int8. Prefill and
grouped rows keep the kernels of :class:`NativeTrellisLinear` with FITQ decode
selected at compile time. Every route stores the integer-code GEMM and then
applies the per-output row scale and the code unit.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    ld_global_nc_v4_u32, ld_global_nc_v4_u32_l2hint, ld_shared_v4_f32, shared_ptr_to_u32,
    st_shared_f32, u32_as_f32, weight_stream_policy,
)
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq import (
    FITQ_BITS, FITQ_OUTPUT_UNIT_BITS, fitq_lane_step, fitq_lane_tile_words, is_fitq,
)
from ._native import (
    _PREFILL_BM, _PREFILL_BN, _PREFILL_MIN_ROWS, NativeTrellisLinear, _kernel_rows,
)

# Warps of a lane-decode CTA: one K128 block each, a whole K split per CTA.
_LANE_WARPS = 8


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
        # Opt-in decode route: its FP32 summation order differs from the other FITQ routes
        # (grouped, fused K8, prefill), so a program selects it for all its decode rows.
        # "tiles" reads the native payload; "packed" reads fitq_lane_pack's load order.
        self.lane_decode = g.get("fitq_lane") or None
        if self.lane_decode is not None and g.get("groups", 1) != 1:
            raise ValueError("fitq_lane has no grouped route")

    @cute.jit
    def __call__(self, inputs: cute.Tensor, payload: cute.Tensor,
                 scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                 rows: Int32, rotation_id: Int32, cta_limit: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None and self.live_unsupported is not None):
            raise ValueError(f"NativeTrellisLinear live_rows_ptr: {self.live_unsupported}")
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id < Int32(self.rotations) and cta_limit > Int32(0):
            if cutlass.const_expr(self.lane_decode == "packed"):
                # Only the lane kernel reads the packed load order: it serves every row count.
                self._lane_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr)
            elif cutlass.const_expr(self.wide_prefill is not None):
                # BF16 programs above 64 rows: the wide prefill kernels of the MCG/MUL1 routes.
                if rows > Int32(64):
                    self._generic_call(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    self._launch_scale_rows(payload, output, rows, cta_limit, stream, live_rows_ptr)
                else:
                    self._decode_rows(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr)
            elif cutlass.const_expr(self.max_rows >= _PREFILL_MIN_ROWS):
                if rows >= Int32(_PREFILL_MIN_ROWS):
                    prefill_tiles = ((rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)) * Int32(self.n // _PREFILL_BN)
                    self._launch_multiply_prefill(
                        inputs, payload, scales, output, rows, rotation_id,
                        Int32(0), Int32(0), Int32(0), prefill_tiles, cta_limit, stream)
                    self._launch_scale_rows(payload, output, rows, cta_limit, stream, live_rows_ptr)
                else:
                    self._decode_rows(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr)
            else:
                self._decode_rows(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def _launch_scale_rows(self, payload: cute.Tensor, output: cute.Tensor, rows: Int32,
                           cta_limit: Int32, stream: cuda.CUstream,
                           live_rows_ptr: cute.Pointer | None = None):
        self.scale_rows(payload, output, rows, live_rows_ptr).launch(
            grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
            block=(128, 1, 1), stream=stream)

    @cute.jit
    def _decode_rows(self, inputs: cute.Tensor, payload: cute.Tensor,
                     scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                     rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                     live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.lane_decode is not None):
            self._lane_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr)
        else:
            self._fitq_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
            self._launch_scale_rows(payload, output, rows, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def _lane_decode(self, inputs: cute.Tensor, payload: cute.Tensor,
                     scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                     rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                     live_rows_ptr: cute.Pointer | None = None):
        """Lane-owned-tile decode, then one kernel for the split sum and the row scale.

        The arithmetic of a row depends on neither the row count nor the grid.
        """
        units = Int32(self.n // 128 * self.splits)
        self.multiply_lane(inputs, payload, scales, partial, rows, rotation_id, live_rows_ptr).launch(
            grid=(min(((rows + Int32(15)) // Int32(16)) * units, cta_limit), 1, 1),
            block=(32 * _LANE_WARPS, 1, 1), min_blocks_per_mp=1, stream=stream)
        self.reduce_scaled(payload, partial, output, rows, live_rows_ptr).launch(
            grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
            block=(128, 1, 1), stream=stream)

    def _lane_storage(self):
        class Storage:
            pass
        Storage.__annotations__ = {
            "sums": cute.struct.Align[cute.struct.MemRange[Float32, _LANE_WARPS * 16 * 128], 16],
        }
        return cute.struct(Storage)

    @cute.kernel
    def multiply_lane(self, inputs: cute.Tensor, payload: cute.Tensor,
                      scales: cute.Tensor, partial: cute.Tensor,
                      rows: Int32, rotation_id: Int32, live_rows_ptr: cute.Pointer | None = None):
        """One CTA per (16-row group, 128 outputs, K split); warp ``w`` owns K block ``w``.

        Lane ``(nu, t) = (lane >> 2, lane & 3)`` holds tile ``(output tile nu,
        input tile t)`` of each 64-input chunk. Step ``s`` of that tile is one B
        fragment pair: output ``8*(s&1) + (s>>3)`` of the tile, input columns
        ``{2g, 2g+1, 8+2g, 9+2g}`` with ``g = (s>>1) & 3``. The MMA output rows
        are then the 8 output tiles at one in-tile output, and the A fragment
        of lane ``(m, t)`` is its token's 16 inputs of input tile ``t``.
        Summation order per output: the block's 8 MMAs in K order, the block
        scale, the 8 blocks of the split in order.
        """
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        nu, t = lane >> Int32(2), lane & Int32(3)
        x = inputs[rotation_id]
        words_per_tile = fitq_lane_tile_words(self.fitq)
        units = Int32(self.n // 128 * self.splits)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._lane_storage())
        sums = shared_ptr_to_u32(storage.sums.data_ptr())
        groups = (rows + Int32(15)) // Int32(16)
        while task < groups * units:
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            group = task // units
            # Each 16-row group re-reads the weights; the last one evicts them first.
            policy = weight_stream_policy((group + Int32(1) == groups).to(Int32))
            kb = split * Int32(8) + warp
            row0 = group * Int32(16) + nu
            row1 = row0 + Int32(8)
            acc = cute.make_rmem_tensor((16, 4), Float32)
            acc.fill(Float32(0.0))
            if kb < Int32(self.k // 128):
                for chunk in cutlass.range(2, unroll=1):
                    k_tile = kb * Int32(8) + chunk * Int32(4) + t
                    tile = nb * Int32(self.k // 16 * 8) + k_tile * Int32(8) + nu
                    if cutlass.const_expr(self.input_units):
                        tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + (chunk * Int32(4) + t) * Int32(8) + nu
                    words = []
                    if cutlass.const_expr(self.lane_decode == "packed"):
                        # Warp tile in load order: piece p of this lane's tile at (32 p + lane) * 16.
                        base = payload.iterator.toint() + (tile - nu - t * Int32(8)).to(Int64) * Int64(4 * words_per_tile) + lane.to(Int64) * Int64(16)
                        for piece in cutlass.range_constexpr(words_per_tile // 4):
                            words.extend(ld_global_nc_v4_u32_l2hint(base + Int64(512 * piece), policy, no_allocate=True))
                    else:
                        base = payload.iterator.toint() + tile.to(Int64) * Int64(4 * words_per_tile)
                        for piece in cutlass.range_constexpr(words_per_tile // 4):
                            words.extend(ld_global_nc_v4_u32_l2hint(base + Int64(16 * piece), policy))
                    a = cute.make_rmem_tensor((4, 4), Uint32)
                    a.fill(Uint32(0))
                    k_col = k_tile * Int32(16)
                    if row0 < rows:
                        addr = x + (row0.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                        a[0, 0], a[0, 1], a[0, 2], a[0, 3] = ld_global_nc_v4_u32(addr)
                        a[2, 0], a[2, 1], a[2, 2], a[2, 3] = ld_global_nc_v4_u32(addr + Int64(16))
                    if row1 < rows:
                        addr = x + (row1.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                        a[1, 0], a[1, 1], a[1, 2], a[1, 3] = ld_global_nc_v4_u32(addr)
                        a[3, 0], a[3, 1], a[3, 2], a[3, 3] = ld_global_nc_v4_u32(addr + Int64(16))
                    for s in cutlass.range_constexpr(64):
                        g, o = (s >> 1) & 3, 8 * (s & 1) + (s >> 3)
                        b0, b1 = fitq_lane_step(words, s, self.fitq)
                        d0, d1, d2, d3 = self.mma(
                            acc[o, 0], acc[o, 1], acc[o, 2], acc[o, 3],
                            a[0, g], a[1, g], a[2, g], a[3, g], b0, b1)
                        acc[o, 0], acc[o, 1], acc[o, 2], acc[o, 3] = d0, d1, d2, d3
                scale = _side_value(scales.iterator.toint(), kb)
                for o in cutlass.range_constexpr(16):
                    for v in cutlass.range_constexpr(4):
                        acc[o, v] = acc[o, v] * scale
            # sums[warp][row][o][output tile]: this lane has rows nu, nu + 8 and tiles 2t, 2t + 1.
            slot = sums + ((warp * Int32(16) + nu) * Int32(128) + t * Int32(2)) * Int32(4)
            for o in cutlass.range_constexpr(16):
                st_shared_f32(slot + Int32(o * 32), acc[o, 0])
                st_shared_f32(slot + Int32(o * 32 + 4), acc[o, 1])
                st_shared_f32(slot + Int32(8 * 128 * 4 + o * 32), acc[o, 2])
                st_shared_f32(slot + Int32(8 * 128 * 4 + o * 32 + 4), acc[o, 3])
            cute.arch.sync_threads()
            for half in cutlass.range_constexpr(2):
                # 512 pieces of four output tiles: (row, o, half) = (piece >> 5, (piece >> 1) & 15, piece & 1).
                row, o = tid >> Int32(4), tid & Int32(15)
                piece = sums + ((row * Int32(16) + o) * Int32(8) + Int32(4 * half)) * Int32(4)
                t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                for w in cutlass.range_constexpr(_LANE_WARPS):
                    p0, p1, p2, p3 = ld_shared_v4_f32(piece + Int32(w * 16 * 128 * 4))
                    t0, t1, t2, t3 = t0 + p0, t1 + p1, t2 + p2, t3 + p3
                out_row = group * Int32(16) + row
                if out_row < rows:
                    index = (out_row.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + (nb * Int32(128) + Int32(64 * half) + o).to(Int64)
                    partial[index] = t0
                    partial[index + Int64(16)] = t1
                    partial[index + Int64(32)] = t2
                    partial[index + Int64(48)] = t3
            cute.arch.sync_threads()
            task += step

    @cute.kernel
    def reduce_scaled(self, payload: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                      rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        """``reduce`` then ``scale_rows`` in one launch, with the same FP32 operations."""
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        while task < rows * Int32(self.n // 128):
            row, col = task // Int32(self.n // 128), (task % Int32(self.n // 128)) * Int32(128) + Int32(tid)
            total = Float32(0.0)
            for split in cutlass.range(self.splits):
                total += partial[(row.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)]
            output[row.to(Int64) * Int64(self.n) + col.to(Int64)] = total * self._row_scale(payload.iterator.toint(), col)
            task += step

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
    _decode_existing = _gemini_decode = _refuse
    _decode_k6 = _decode_k6_astra = _launch_parallel_k128 = _launch_head_tile = _refuse
    call_static_prefill = _refuse

    @cute.jit
    def _decode(self, inputs: cute.Tensor, payload: cute.Tensor,
                scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        # ``_generic_call`` below 65 rows; ``__call__`` routes those rows itself.
        self._fitq_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

    @property
    def exact_row_cap(self):
        """Rows that share one arithmetic: the lane route below the wide prefill kernels."""
        if self.lane_decode == "packed":
            return self.max_rows
        if self.lane_decode is not None and self.wide_prefill is not None:
            return 64
        return super().exact_row_cap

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
