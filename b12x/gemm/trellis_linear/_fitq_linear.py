"""Native trellis linear for the FITQ codebooks.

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

from b12x._lib.intrinsics import ld_global_nc_u32, u32_as_f32
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq import FITQ_BITS, dense_unit_bits, FITQ_PLANAR, FITQ_Q4K6, fitq_tile_bytes, is_fitq
from ._fitq_decode import FitqDecode
from ._native import (
    _PREFILL_BM, _PREFILL_BN, _PREFILL_MIN_ROWS, _WS_CONSUMER_THREADS, _WS_PRODUCER_THREADS,
    NativeTrellisLinear, _kernel_rows,
)


@cute.jit
def fitq_row_scale(row_scales: Int64, col: Int32, unit_bits: cutlass.Constexpr,
                   width: cutlass.Constexpr) -> Float32:
    """FP32 factor of output feature ``col``: ``fp32(srow[col]) * unit``.

    ``row_scales`` addresses the native scale vector after the payload tiles. The
    unfused ``scale_rows`` and the fused K8 egress share it bit for bit.
    """
    if cutlass.const_expr(width == 4):
        scale = u32_as_f32(ld_global_nc_u32(row_scales + col.to(Int64) * Int64(4)))
        return scale * u32_as_f32(cutlass.Uint32(unit_bits))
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
        # Native row scales follow the tiles in every payload operand.
        self.tile_bytes = fitq_tile_bytes(self.fitq)
        self.row_scale_offset = self.k * self.n // 256 * self.tile_bytes
        self.output_unit_bits = dense_unit_bits(self.fitq)
        self.planar = self.fitq in FITQ_PLANAR
        self.fitq_decode = None if self.planar else FitqDecode(g)
        self.sm120_decode = None
        from ._sm120_decode import Sm120Decode, supports_sm120_decode
        if supports_sm120_decode(g):
            self.sm120_decode = Sm120Decode(g)
        self.fitq_wide_prefill_enabled = (
            not self.planar and self.input_bf16 and g.get("groups", 1) == 1 and self.max_rows > 64
        )
        self.fitq_wide = None
        self.fitq_p128x64 = None
        self.fitq_p128x96_full = None
        self.fitq_tail_sk = None
        if self.fitq_wide_prefill_enabled:
            from ._fitq_prefill import FitqPrefill128x64, FitqPrefill128x96Full, FitqPrefillSplitKTail
            from ._prefill_wide import WidePrefillK8K6
            self.fitq_wide = WidePrefillK8K6(self)
            self.fitq_p128x64 = FitqPrefill128x64(self)
            self.fitq_p128x96_full = FitqPrefill128x96Full(self)
            if self.splits > 1:
                self.fitq_tail_sk = FitqPrefillSplitKTail(self, self.fitq_wide)

    @cute.jit
    def _fitq_launch_p128(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        swizzle_cfg: Int32, m_tiles_lim: Int32, task_limit: Int32,
        cut_row_tiles: Int32, m_split: Int32,
        sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.fitq_wide.prefill_128_swizzled(
            inputs, payload, scales, output, rows, rotation_id,
            swizzle_cfg, m_tiles_lim, task_limit, cut_row_tiles, m_split,
        ).launch(
            grid=(min(task_limit, min(sms, cta_limit)), 1, 1),
            block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _fitq_launch_p128x96(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        m_split: Int32, part_96_groups: Int32, n96_full: Int32, m_main: Int32,
        total_tasks: Int32, sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.fitq_wide.prefill_128x96_swizzled(
            inputs, payload, scales, output, rows, rotation_id,
            m_split, part_96_groups, n96_full, m_main, total_tasks,
        ).launch(
            grid=(min(total_tasks, min(sms, cta_limit)), 1, 1),
            block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _fitq_launch_p64(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        group_m: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
        grid_tasks: Int32, sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.fitq_wide.prefill_64_swizzled(
            inputs, payload, scales, output, rows, rotation_id,
            group_m, prefix_128, m_main, swizzle_128,
        ).launch(
            grid=(min(grid_tasks, min(sms * Int32(2), cta_limit)), 1, 1),
            block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)

    @cute.jit
    def _fitq_launch_p128x64(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
        total_tiles: Int32, sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        self.fitq_p128x64.prefill_128x64_swizzled(
            inputs, payload, scales, output, rows, rotation_id,
            prefix_128, m_main, swizzle_128, total_tiles,
        ).launch(
            grid=(min(total_tiles, min(sms, cta_limit)), 1, 1),
            block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _fitq_launch_p128x96_full(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32,
        m_start: Int32, m_rows_128: Int32, total_tasks: Int32,
        sms: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        gm = min(m_rows_128, Int32(4))
        self.fitq_p128x96_full.prefill_128x96_full(
            inputs, payload, scales, output, rows, rotation_id,
            m_start, m_rows_128, gm,
        ).launch(
            grid=(min(total_tasks, min(sms, cta_limit)), 1, 1),
            block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
            min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def _fitq_wide_prefill(
        self, inputs: cute.Tensor, payload: cute.Tensor,
        scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        """Wide-prefill dispatch for BF16 FITQ (rows > 64) with fused row-scale epilogue."""
        sms = max(Int32(1), cta_limit // Int32(4))
        m128 = (rows + Int32(127)) // Int32(128)
        m_main = rows // Int32(128)
        m64 = (rows + Int32(63)) // Int32(64)
        n128 = Int32(self.n // 128)
        n64 = Int32(self.n // 64)
        n96 = Int32((self.n + 95) // 96)
        tiles128 = m128 * n128
        tiles64 = m64 * n64
        wave_64 = m128 * n64
        wave_96 = m128 * n96
        w_bits = self.k * self.n * self.bits
        # mode: 0=p128 (+optional tail), 1=p128x64, 2=p64_only, 3=p128x96, 4=p64_splitk, 5=p128x96_full
        # tail_mode (when mode==0): 0=none, 1=p64, 2=p128x64, 3=p128x96, 4=p64_splitk_tail, 5=p128x96_full
        mode = Int32(0)
        tail_mode = Int32(0)
        p128_mlim = m128
        p128_tasks = tiles128
        p128_sw = Int32(0)
        p128_cut = Int32(-1)
        p128_msplit = Int32(0)
        p64_prefix = Int32(0)
        p64_tasks = tiles64
        p128x64_prefix = Int32(0)
        p128x64_tasks = wave_64
        p96_msplit = Int32(-1)
        p96_part = Int32(0)
        p96_nfull = Int32(0)
        p96_mmain = m128
        p96_tasks = Int32(0)
        p96f_mstart = Int32(0)
        p96f_mrows = m128
        p96f_tasks = wave_96
        if rows < Int32(_PREFILL_MIN_ROWS):
            use_splitk = Int32(0)
            if cutlass.const_expr(self.splits > 1):
                if tiles64 < sms:
                    use_splitk = Int32(1)
                elif sms > Int32(64) and tiles64 <= sms * Int32(2):
                    sk_per_cta = (tiles64 * Int32(self.splits) + sms * Int32(2) - Int32(1)) // (sms * Int32(2))
                    if sk_per_cta < Int32(self.splits):
                        use_splitk = Int32(1)
            if use_splitk > Int32(0):
                mode = Int32(4)
            elif rows <= Int32(128):
                if sms > Int32(64):
                    if tiles64 > sms * Int32(2):
                        if cutlass.const_expr(self.n % 384 == 0) and Int32(self.n // 96) <= sms:
                            mode = Int32(3)
                        else:
                            mode = Int32(0)
                    else:
                        mode = Int32(2)
                else:
                    if cutlass.const_expr(w_bits >= 12 * 1024 * 1024 * 8 and self.n >= 4096):
                        mode = Int32(0)
                    elif cutlass.const_expr(w_bits >= 12 * 1024 * 1024 * 8) and n64 <= sms:
                        mode = Int32(1)
                    else:
                        mode = Int32(2)
            else:
                mode = Int32(2)
        else:
            if sms > Int32(64):
                if (
                    cutlass.const_expr(
                        ((self.splits > 1 and self.n <= 1536) or (self.splits >= 4 and self.n >= 512))
                        if self.is_sm120
                        else (self.splits > 1 and self.n <= 1536)
                    )
                    and tiles64 < sms
                ):
                    # Narrow/underfilled multi-split prefill shapes (e.g. qwen4_o 4096x2048 m=256)
                    # saturate SM120 occupancy via split-K + fused-srow reduce.
                    mode = Int32(4)
                elif tiles64 <= sms + Int32(8) and cutlass.const_expr(w_bits <= 24 * 1024 * 1024 * 8):
                    # Single-wave 64x64 (e.g. q_a N=1536 m=512 -> 192 CTAs <= 196, zero split-K).
                    mode = Int32(2)
                elif wave_64 <= sms:
                    mode = Int32(1)
                elif tiles128 < sms and wave_96 <= sms:
                    # Underfilled single 128x128 wave (e.g. N=4096 m=512 -> 172 CTAs,
                    # N=1024 m=2048 -> 176 CTAs) fits one full 128x96 wave on 188 SMs.
                    mode = Int32(5)
                elif tiles128 < sms and tiles128 * Int32(10) <= sms * Int32(6) and tiles64 <= sms * Int32(2):
                    mode = Int32(2)
                else:
                    mode = Int32(0)
            else:
                if tiles64 <= sms and cutlass.const_expr(w_bits <= 6 * 1024 * 1024 * 8):
                    mode = Int32(2)
                elif wave_64 <= sms:
                    mode = Int32(1)
                elif tiles128 < sms and wave_96 <= sms:
                    # Single-wave 128x96 (e.g. shared_gu N=1024 m=512 -> 44 CTAs on 48 SMs).
                    mode = Int32(5)
                elif (
                    cutlass.const_expr(self.n <= 512)
                    or cutlass.const_expr(self.splits == 1 and w_bits <= 4 * 1024 * 1024 * 8)
                ):
                    mode = Int32(1)
                else:
                    mode = Int32(0)
        if mode == Int32(0):
            full_tiles = m_main * n128
            prefix_128 = (full_tiles // sms) * sms
            rem_full = full_tiles - prefix_128
            m_tail64 = m64 - m_main * Int32(2)
            has_tail_row = (rows > m_main * Int32(128)).to(Int32)
            need_q = rem_full * Int32(4) + m_tail64 * n64
            need_64 = rem_full * Int32(2) + has_tail_row * n64
            w128 = (tiles128 + sms - Int32(1)) // sms
            q_two = sms * Int32(2)
            q_full = need_q // q_two
            q_rem = need_q - q_full * q_two
            if prefix_128 > Int32(0) and (rem_full > Int32(0) or has_tail_row > Int32(0)):
                fw_cost = (prefix_128 // sms) * Int32(100)
                if sms <= Int32(64):
                    if need_q <= sms and fw_cost + Int32(28 + 5 + 8) < w128 * Int32(100):
                        tail_mode = Int32(1)
                    elif need_64 <= sms and fw_cost + Int32(52 + 5 + 8) < w128 * Int32(100):
                        tail_mode = Int32(2)
                    else:
                        q_rem_c = Int32(54) if q_rem > sms else (Int32(28) if q_rem > Int32(0) else Int32(0))
                        cost_sp = fw_cost + q_full * Int32(54) + q_rem_c + Int32(5)
                        if need_q <= q_two and rem_full * Int32(2) <= sms and cost_sp + Int32(10) < w128 * Int32(100):
                            tail_mode = Int32(1)
                else:
                    if (
                        cutlass.const_expr(self.splits > 1)
                        and need_q <= sms
                        and need_q * Int32(self.splits) >= sms // Int32(3)
                    ):
                        # Small tail waves (e.g. dense_gu m=512/2048, q_a m=2048: 4..16 tiles
                        # past full 188-SM waves) use bit-exact 64x64 split-K tail + tile reduce.
                        tail_mode = Int32(4)
                    elif need_q <= sms and fw_cost + Int32(42 + 6 + 8) < w128 * Int32(100):
                        tail_mode = Int32(1)
                    elif need_64 <= sms and fw_cost + Int32(54 + 6 + 8) < w128 * Int32(100):
                        tail_mode = Int32(2)
                    else:
                        picked_96 = Int32(0)
                        if cutlass.const_expr(self.n >= 384):
                            g_per_row = Int32(self.n // 384)
                            max_groups = m_main * g_per_row
                            need_groups = (rem_full + Int32(2)) // Int32(3)
                            t128_96 = full_tiles - need_groups * Int32(3)
                            n96_full = need_groups * Int32(4)
                            need_96 = n96_full + has_tail_row * Int32((self.n + 95) // 96)
                            w128_96 = (t128_96 + sms - Int32(1)) // sms
                            if (
                                need_groups <= max_groups
                                and need_96 <= sms
                                and t128_96 <= prefix_128
                                and w128_96 * Int32(100) + Int32(76 + 6 + 8) < w128 * Int32(100)
                            ):
                                picked_96 = Int32(1)
                                tail_mode = Int32(3)
                                p128_tasks = t128_96
                                p128_mlim = m_main
                                if need_groups > Int32(0):
                                    full_96_rows = need_groups // g_per_row
                                    part_96_groups = need_groups - full_96_rows * g_per_row
                                    m_split = m_main - Int32(1) - full_96_rows
                                    p128_cut = m_split * n128 + n128 - part_96_groups * Int32(3)
                                    p128_msplit = m_split
                                    p96_msplit = m_split
                                    p96_part = part_96_groups
                                else:
                                    p128_cut = Int32(-1)
                                    p96_msplit = m_main
                                    p96_part = Int32(0)
                                p96_nfull = n96_full
                                p96_mmain = m_main
                                p96_tasks = need_96
                        if picked_96 == Int32(0):
                            q_rem_c = Int32(72) if q_rem > sms else (Int32(42) if q_rem > Int32(0) else Int32(0))
                            cost_sp = fw_cost + q_full * Int32(72) + q_rem_c + Int32(6)
                            if cost_sp + Int32(8) < w128 * Int32(100):
                                tail_mode = Int32(1)
            if tail_mode == Int32(1) or tail_mode == Int32(4):
                p128_mlim = m_main
                p128_tasks = prefix_128
                p64_prefix = prefix_128
                p64_tasks = need_q
            elif tail_mode == Int32(2):
                p128_mlim = m_main
                p128_tasks = prefix_128
                p128x64_prefix = prefix_128
                p128x64_tasks = need_64
            p128_sw = self._swizzle_128_cfg(p128_mlim, sms)
            if p128_tasks > Int32(0):
                self._fitq_launch_p128(
                    inputs, payload, scales, output, rows, rotation_id,
                    p128_sw, p128_mlim, p128_tasks, p128_cut, p128_msplit,
                    sms, cta_limit, stream,
                )
        elif mode == Int32(3):
            if cutlass.const_expr(self.n % 384 == 0):
                p96_msplit = Int32(-1)
                p96_part = Int32(0)
                p96_nfull = m128 * Int32(self.n // 96)
                p96_mmain = m128
                p96_tasks = p96_nfull
        elif mode == Int32(4):
            if cutlass.const_expr(self.splits > 1):
                gm64 = min(m64, Int32(8))
                self.fitq_wide.prefill_64_splitk(
                    inputs, payload, scales, partial, rows, rotation_id, gm64,
                ).launch(
                    grid=(min(tiles64 * Int32(self.splits), min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
                self.fitq_decode.launch_reduce(partial, payload, output, rows, cta_limit, stream)
        if mode == Int32(1) or tail_mode == Int32(2):
            self._fitq_launch_p128x64(
                inputs, payload, scales, output, rows, rotation_id,
                p128x64_prefix, m_main, p128_sw, p128x64_tasks,
                sms, cta_limit, stream,
            )
        if mode == Int32(5) or tail_mode == Int32(5):
            self._fitq_launch_p128x96_full(
                inputs, payload, scales, output, rows, rotation_id,
                p96f_mstart, p96f_mrows, p96f_tasks, sms, cta_limit, stream,
            )
        if cutlass.const_expr(self.n >= 384):
            if mode == Int32(3) or tail_mode == Int32(3):
                self._fitq_launch_p128x96(
                    inputs, payload, scales, output, rows, rotation_id,
                    p96_msplit, p96_part, p96_nfull, p96_mmain,
                    p96_tasks, sms, cta_limit, stream,
                )
        if mode == Int32(2) or tail_mode == Int32(1):
            gm64 = min(m64, Int32(8))
            self._fitq_launch_p64(
                inputs, payload, scales, output, rows, rotation_id,
                gm64, p64_prefix, m_main, p128_sw,
                p64_tasks, sms, cta_limit, stream,
            )
        if cutlass.const_expr(self.splits > 1):
            if tail_mode == Int32(4):
                self.fitq_tail_sk.prefill_64_splitk_tail(
                    inputs, payload, scales, partial, rows, rotation_id,
                    p64_prefix, m_main, p128_sw,
                ).launch(
                    grid=(min(p64_tasks * Int32(self.splits), min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                )
                self.fitq_tail_sk.reduce_64_splitk_tail(
                    partial, payload, output, rows, p64_prefix, m_main, p128_sw,
                ).launch(
                    grid=(p64_tasks, 1, 1), block=(256, 1, 1), stream=stream,
                )

    @cute.jit
    def __call__(self, inputs: cute.Tensor, payload: cute.Tensor,
                 scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                 rows: Int32, rotation_id: Int32, cta_limit: Int32,
                 stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None and self.live_unsupported is not None):
            raise ValueError(f"NativeTrellisLinear live_rows_ptr: {self.live_unsupported}")
        if rows > Int32(0) and rows <= Int32(self.max_rows) and rotation_id >= Int32(0) and rotation_id < Int32(self.rotations) and cta_limit > Int32(0):
            # Wide prefill has no live mask. For buckets above 64 the decode
            # path below tiles the rows and masks multiply, reduction and scale.
            if cutlass.const_expr(self.fitq_wide_prefill_enabled and live_rows_ptr is None):
                if rows > Int32(64):
                    self._fitq_wide_prefill(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    )
                else:
                    self._fitq_decode(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
            elif cutlass.const_expr(self.max_rows >= _PREFILL_MIN_ROWS):
                if rows >= Int32(_PREFILL_MIN_ROWS):
                    prefill_tiles = ((rows + Int32(_PREFILL_BM - 1)) // Int32(_PREFILL_BM)) * Int32(self.n // _PREFILL_BN)
                    self._launch_multiply_prefill(
                        inputs, payload, scales, output, rows, rotation_id,
                        Int32(0), Int32(0), Int32(0), prefill_tiles, cta_limit, stream)
                    self.scale_rows(payload, output, rows, live_rows_ptr).launch(
                        grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                        block=(128, 1, 1), stream=stream)
                elif rows <= Int32(64):
                    self._fitq_decode(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                else:
                    if cutlass.const_expr(self.bits == 8):
                        self._fitq_k8_wide(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    else:
                        self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    self.scale_rows(payload, output, rows, live_rows_ptr).launch(
                        grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                        block=(128, 1, 1), stream=stream)
            elif cutlass.const_expr(self.max_rows <= 64):
                self._fitq_decode(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    live_rows_ptr=live_rows_ptr,
                )
            else:
                if rows <= Int32(64):
                    self._fitq_decode(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        live_rows_ptr=live_rows_ptr,
                    )
                else:
                    if cutlass.const_expr(self.bits == 8):
                        self._fitq_k8_wide(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    else:
                        self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                    self.scale_rows(payload, output, rows, live_rows_ptr).launch(
                        grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                        block=(128, 1, 1), stream=stream)

    @cute.jit
    def _fitq_k8_wide(self, inputs: cute.Tensor, payload: cute.Tensor,
                      scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                      rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                      live_rows_ptr: cute.Pointer | None = None):
        """plain8 rows > 64: the route ``_decode_k8`` takes there (``multiply_wide(4, 4)`` + ``reduce_gemini``), and
        only that one, so the other ``_decode_k8`` kernels (MC epilogues) are never compiled for FITQ."""
        r_blocks = Int32(self.n // 512) if cutlass.const_expr(self.n % 512 == 0) else Int32(self.n // 128)
        tiles = Int32(self.n // 128 * self.splits)
        self.multiply_wide(inputs, payload, scales, partial, rows, rotation_id, 4, 4, live_rows_ptr).launch(
            grid=(min(((rows + Int32(63)) // Int32(64)) * tiles, cta_limit), 1, 1),
            block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        self.reduce_gemini(partial, output, rows, live_rows_ptr).launch(
            grid=(min(rows * r_blocks, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _fitq_decode(self, inputs: cute.Tensor, payload: cute.Tensor,
                     scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                     rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
                     live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.planar):
            self._legacy(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                         live_rows_ptr=live_rows_ptr)
            self.scale_rows(payload, output, rows, live_rows_ptr).launch(
                grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)
        elif cutlass.const_expr(self.bits == 8 and self.glmf_k8 is not None and live_rows_ptr is None):
            if cutlass.const_expr(self.glmf_k8.stock_narrow):
                if rows <= Int32(8):
                    self.fitq_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
                else:
                    self.glmf_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream)
            else:
                self.glmf_k8(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream)
        elif cutlass.const_expr(self.sm120_decode is not None):
            if cutlass.const_expr(self.fitq == FITQ_Q4K6 and 2048 < self.n <= 12288 and live_rows_ptr is None):
                if rows > Int32(48):
                    self.fitq_decode._launch_bucket(
                        inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                        4, ("smem4",), None,
                    )
                else:
                    self.sm120_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=None)
            else:
                self.sm120_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)
        else:
            self.fitq_decode(inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream, live_rows_ptr=live_rows_ptr)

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
        return fitq_row_scale(payload_ptr + Int64(self.row_scale_offset), col, self.output_unit_bits, self.fitq_srow_bytes)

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
