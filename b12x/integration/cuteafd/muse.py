"""Muse Spark coordinator boundaries; fixed arithmetic independent of live rows.

BF16 materialization is intentional at each checkpoint tensor-operation boundary.
All pool/row offsets are 64-bit. Compile before capture; launch allocates nothing.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import cvt_f32x4_to_e4m3x4, div_rn_f32, ld_global_nc_v2_u32
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS, GQA_INT_FORMATS,
    integer_bms_channels, integer_page_layout, integer_record_layout,
    store_bms_open_head_strided32, store_int_head_strided32, zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_SEAL_ROWS, is_bms_fmt, zero_bms_page_headers,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _fp8_scale, _warp_sum, _warp_max
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4_kernels import _sigmoid
from .gqa_bms_seal import (
    compile_gqa_bms_seal_aot,
    compile_gqa_bms_seal_from_launch_rows_aot,
    validate_launch_rows_stride,
    validate_staging_slot_stride,
)
from .pointwise import _add, _mul, _sqrt_rn, _view


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


# Router tile geometry. The grid is derived from the live row count only, so one
# compiled program serves every SM120/SM121 card; nothing here depends on an SM
# count, L2 size or wave size. The dispatch threshold is the measured crossover
# between the scalar GEMV and the register tile (16 rows scalar beats tiled by
# 1.5x, 64 rows tiled beats scalar by 1.6x on RTX PRO 6000 and Max-Q).
ROUTER_SCALAR_MAX_ROWS = 16
ROUTER_TILE_ROWS = 8
ROUTER_TILE_EXPERTS = 8
ROUTER_BLOCK_WARPS = 8
ROUTER_BLOCK_ROW_GROUPS = 4
ROUTER_MAX_LIVE_CTAS = 2048


class _RouterScalar:
    """Native F32 checkpoint weights; BF16 input widened before each product."""
    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, out).launch(grid=(rows, 32, 1), block=(256, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                grid_x = Int32(min(Int64(rows) * Int64(32), Int64(ROUTER_MAX_LIVE_CTAS)))
                self.kernel(x, weight, out, rows, live_rows_ptr).launch(
                    grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            x, weight, out = _view(x), _view(weight), _view(out)
            row = Int64(cute.arch.block_idx()[0])
            tid = Int32(cute.arch.thread_idx()[0])
            expert = Int64(cute.arch.block_idx()[1]) * Int64(8) + Int64(tid // Int32(32))
            lane = Int64(tid % Int32(32))
            total = Float32(0.0)
            for chunk in cutlass.range(256, unroll=1):
                col = Int64(chunk) * Int64(32) + lane
                total = _add(total, _mul(Float32(x[row * Int64(8192) + col]),
                                         Float32(weight[expert * Int64(8192) + col])))
            total = _warp_sum(total)
            if lane == Int64(0):
                out[row * Int64(256) + expert] = total
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_tiles = Int64(live) * Int64(32)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_tiles:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            x, weight, out = _view(x), _view(weight), _view(out)
            tid = Int32(cute.arch.thread_idx()[0])
            warp_exp = Int64(tid // Int32(32))
            lane = Int64(tid % Int32(32))
            t = bid
            while t < active_tiles:
                row = t // Int64(32)
                exp_tile = t - row * Int64(32)
                expert = exp_tile * Int64(8) + warp_exp
                total = Float32(0.0)
                for chunk in cutlass.range(256, unroll=1):
                    col = Int64(chunk) * Int64(32) + lane
                    total = _add(total, _mul(Float32(x[row * Int64(8192) + col]),
                                             Float32(weight[expert * Int64(8192) + col])))
                total = _warp_sum(total)
                if lane == Int64(0):
                    out[row * Int64(256) + expert] = total
                t += stride


class _RouterTiled:
    """Register-tiled router: one warp owns a ROWS x EXPERTS output tile.

    Warps of a CTA stack ``row_groups`` tiles deep on rows and
    ``block_warps // row_groups`` wide on experts, so the CTA re-reads the same
    input lines and the same weight lines from L1 instead of L2.

    Bit-identical to :class:`_RouterScalar` by construction: for every
    ``(row, expert)`` pair, lane ``l`` still sums the columns ``32*k + l`` for
    ``k = 0..255`` in ascending order, each term a separate IEEE ``mul.rn.f32``
    followed by a separate ``add.rn.f32`` from the accumulator's initial
    ``+0.0``, and the five-stage butterfly warp sum is the shared
    ``_warp_sum``. Tiling only changes which loaded value a lane reuses; the
    per-product and per-addition rounding sequence is unchanged, so the stored
    bits are the same as the scalar kernel's for the same rows.
    """

    def __init__(self, rows_per_warp: int = ROUTER_TILE_ROWS,
                 experts_per_warp: int = ROUTER_TILE_EXPERTS,
                 block_warps: int = ROUTER_BLOCK_WARPS,
                 row_groups: int = ROUTER_BLOCK_ROW_GROUPS,
                 unroll_k: int = 1):
        self.rows, self.experts = int(rows_per_warp), int(experts_per_warp)
        self.warps, self.row_groups = int(block_warps), int(row_groups)
        self.unroll_k = int(unroll_k)
        self.expert_groups = self.warps // self.row_groups
        if self.row_groups * self.expert_groups != self.warps:
            raise ValueError("router block warps must split into row groups")
        if 256 % (self.experts * self.expert_groups):
            raise ValueError("router expert groups must divide 256 experts")
        if self.unroll_k <= 0 or 256 % self.unroll_k:
            raise ValueError("router unroll_k must divide 256 chunks")

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        block_rows = self.rows * self.row_groups
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, out, rows).launch(
                grid=((rows + Int32(block_rows - 1)) // Int32(block_rows),
                      256 // (self.experts * self.expert_groups), 1),
                block=(32 * self.warps, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                row_tiles = (Int64(rows) + Int64(block_rows - 1)) // Int64(block_rows)
                expert_tiles = Int64(256 // (self.experts * self.expert_groups))
                grid_x = Int32(min(row_tiles * expert_tiles, Int64(ROUTER_MAX_LIVE_CTAS)))
                self.kernel(x, weight, out, rows, live_rows_ptr).launch(
                    grid=(grid_x, 1, 1),
                    block=(32 * self.warps, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            x, weight, out = _view(x), _view(weight), _view(out)
            tid = Int32(cute.arch.thread_idx()[0])
            warp = Int64(tid) // Int64(32)
            lane = Int64(tid % Int32(32))
            row_base = (Int64(cute.arch.block_idx()[0]) * Int64(self.row_groups)
                        + warp // Int64(self.expert_groups)) * Int64(self.rows)
            expert_base = (Int64(cute.arch.block_idx()[1]) * Int64(self.expert_groups)
                           + warp % Int64(self.expert_groups)) * Int64(self.experts)
            live, last = Int64(rows), Int64(rows) - Int64(1)
            # Clamp every row slot to the last live row so a partial tile never reads
            # or writes outside `x`; the clamped slots are computed and not stored.
            col_at = cute.make_rmem_tensor(cute.make_layout((self.rows,), stride=(1,)), Int64)
            weight_at = cute.make_rmem_tensor(cute.make_layout((self.experts,), stride=(1,)), Int64)
            x_value = cute.make_rmem_tensor(cute.make_layout((self.unroll_k * self.rows,), stride=(1,)), Float32)
            w_value = cute.make_rmem_tensor(cute.make_layout((self.unroll_k * self.experts,), stride=(1,)), Float32)
            acc = cute.make_rmem_tensor(cute.make_layout((self.rows * self.experts,), stride=(1,)), Float32)
            for r in cutlass.range_constexpr(self.rows):
                col_at[r] = cutlass.min(row_base + Int64(r), last) * Int64(8192) + lane
            for e in cutlass.range_constexpr(self.experts):
                weight_at[e] = (expert_base + Int64(e)) * Int64(8192) + lane
            for i in cutlass.range_constexpr(self.rows * self.experts):
                acc[i] = Float32(0.0)
            for group in cutlass.range(256 // self.unroll_k, unroll=1):
                base_offset = Int64(group * self.unroll_k) * Int64(32)
                # Issue unroll_k independent loads per row/expert to hide memory latency,
                # then accumulate in exact ascending chunk order for bitwise identity.
                for u in cutlass.range_constexpr(self.unroll_k):
                    offset = base_offset + Int64(u * 32)
                    for r in cutlass.range_constexpr(self.rows):
                        x_value[u * self.rows + r] = Float32(x[col_at[r] + offset])
                    for e in cutlass.range_constexpr(self.experts):
                        w_value[u * self.experts + e] = Float32(weight[weight_at[e] + offset])
                for u in cutlass.range_constexpr(self.unroll_k):
                    for r in cutlass.range_constexpr(self.rows):
                        xv = x_value[u * self.rows + r]
                        for e in cutlass.range_constexpr(self.experts):
                            at = r * self.experts + e
                            acc[at] = _add(acc[at], _mul(xv, w_value[u * self.experts + e]))
            for i in cutlass.range_constexpr(self.rows * self.experts):
                acc[i] = _warp_sum(acc[i])
            if lane == Int64(0):
                for r in cutlass.range_constexpr(self.rows):
                    if row_base + Int64(r) < live:
                        for e in cutlass.range_constexpr(self.experts):
                            at = (row_base + Int64(r)) * Int64(256) + expert_base + Int64(e)
                            out[at] = acc[r * self.experts + e]
        else:
            live_rows = load_live_rows(rows, live_rows_ptr)
            if live_rows <= Int32(0):
                exit_thread()
            block_rows: cutlass.Constexpr = self.rows * self.row_groups
            expert_tiles: cutlass.Constexpr = 256 // (self.experts * self.expert_groups)
            live_row_tiles = (Int64(live_rows) + Int64(block_rows - 1)) // Int64(block_rows)
            active_tiles = live_row_tiles * Int64(expert_tiles)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_tiles:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            x, weight, out = _view(x), _view(weight), _view(out)
            tid = Int32(cute.arch.thread_idx()[0])
            warp = Int64(tid) // Int64(32)
            lane = Int64(tid % Int32(32))
            warp_row = (warp // Int64(self.expert_groups)) * Int64(self.rows)
            warp_exp = (warp % Int64(self.expert_groups)) * Int64(self.experts)
            live, last = Int64(live_rows), Int64(live_rows) - Int64(1)
            col_at = cute.make_rmem_tensor(cute.make_layout((self.rows,), stride=(1,)), Int64)
            weight_at = cute.make_rmem_tensor(cute.make_layout((self.experts,), stride=(1,)), Int64)
            x_value = cute.make_rmem_tensor(cute.make_layout((self.unroll_k * self.rows,), stride=(1,)), Float32)
            w_value = cute.make_rmem_tensor(cute.make_layout((self.unroll_k * self.experts,), stride=(1,)), Float32)
            acc = cute.make_rmem_tensor(cute.make_layout((self.rows * self.experts,), stride=(1,)), Float32)
            t = bid
            while t < active_tiles:
                row_tile = t // Int64(expert_tiles)
                exp_tile = t - row_tile * Int64(expert_tiles)
                row_base = row_tile * Int64(block_rows) + warp_row
                if row_base < live:
                    expert_base = exp_tile * Int64(self.expert_groups * self.experts) + warp_exp
                    for r in cutlass.range_constexpr(self.rows):
                        col_at[r] = cutlass.min(row_base + Int64(r), last) * Int64(8192) + lane
                    for e in cutlass.range_constexpr(self.experts):
                        weight_at[e] = (expert_base + Int64(e)) * Int64(8192) + lane
                    for i in cutlass.range_constexpr(self.rows * self.experts):
                        acc[i] = Float32(0.0)
                    for group in cutlass.range(256 // self.unroll_k, unroll=1):
                        base_offset = Int64(group * self.unroll_k) * Int64(32)
                        for u in cutlass.range_constexpr(self.unroll_k):
                            offset = base_offset + Int64(u * 32)
                            for r in cutlass.range_constexpr(self.rows):
                                x_value[u * self.rows + r] = Float32(x[col_at[r] + offset])
                            for e in cutlass.range_constexpr(self.experts):
                                w_value[u * self.experts + e] = Float32(weight[weight_at[e] + offset])
                        for u in cutlass.range_constexpr(self.unroll_k):
                            for r in cutlass.range_constexpr(self.rows):
                                xv = x_value[u * self.rows + r]
                                for e in cutlass.range_constexpr(self.experts):
                                    at = r * self.experts + e
                                    acc[at] = _add(acc[at], _mul(xv, w_value[u * self.experts + e]))
                    for i in cutlass.range_constexpr(self.rows * self.experts):
                        acc[i] = _warp_sum(acc[i])
                    if lane == Int64(0):
                        for r in cutlass.range_constexpr(self.rows):
                            if row_base + Int64(r) < live:
                                for e in cutlass.range_constexpr(self.experts):
                                    at = (row_base + Int64(r)) * Int64(256) + expert_base + Int64(e)
                                    out[at] = acc[r * self.experts + e]
                t += stride


@dsl_user_op
def _ld_stream_f32x4(address: Int64, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


class _RouterSmemTiled:
    """Four-warp SMEM-staged F32 router; 100% bit-identical to :class:`_RouterScalar`.

    All 4 warps (128 threads) cooperatively load ``BK = 512`` (16 chunks of 32)
    ``rows_per_cta`` BF16 activation slices into shared memory once per K tile,
    then stream ``experts_per_cta`` F32 weight tiles through a 2 KiB SMEM staging
    buffer using 128-bit non-allocating loads. Each warp accumulates its owned
    rows across the 16 chunks in exact ascending ``col = 32*chunk + lane`` order
    with ``_add(acc, _mul(x, w))`` and ``_warp_sum``.
    """

    warps = 4
    threads = 128
    bk = 512
    tiles = 8192 // 512

    def __init__(self, rows_per_cta: int, experts_per_cta: int = 1):
        self.rows_per_cta = int(rows_per_cta)
        self.experts_per_cta = int(experts_per_cta)
        if self.rows_per_cta != 1 and self.rows_per_cta % self.warps != 0:
            raise ValueError("rows_per_cta must be 1 or a multiple of 4")
        if self.experts_per_cta <= 0 or 256 % self.experts_per_cta != 0:
            raise ValueError("experts_per_cta must divide 256")
        self.rows_per_warp = 1 if self.rows_per_cta == 1 else self.rows_per_cta // self.warps

    def _storage(self):
        rows_cta = self.rows_per_cta
        bk = self.bk

        class Storage:
            pass

        Storage.__annotations__ = {
            "w": cute.struct.Align[cute.struct.MemRange[Float32, bk], 16],
            "x": cute.struct.Align[cute.struct.MemRange[Float32, rows_cta * bk], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        grid_m = (rows + Int32(self.rows_per_cta - 1)) // Int32(self.rows_per_cta)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, out, rows).launch(
                grid=(grid_m, 256 // self.experts_per_cta, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(x, weight, out, rows, live_rows_ptr).launch(
                    grid=(grid_m, 256 // self.experts_per_cta, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        live_rows = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live_rows = load_live_rows(rows, live_rows_ptr)
            if Int32(cute.arch.block_idx()[0]) * Int32(self.rows_per_cta) >= live_rows:
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        row_base32 = Int32(cute.arch.block_idx()[0]) * Int32(self.rows_per_cta)
        row_base = Int64(cute.arch.block_idx()[0]) * Int64(self.rows_per_cta)
        expert_base = Int64(cute.arch.block_idx()[1]) * Int64(self.experts_per_cta)
        live, last = Int64(rows), Int64(rows) - Int64(1)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        s_w = storage.w.get_tensor(cute.make_layout((self.bk,), stride=(1,)))
        s_x = storage.x.get_tensor(cute.make_layout((self.rows_per_cta, self.bk), stride=(self.bk, 1)))
        n_acc = self.experts_per_cta * self.rows_per_warp
        acc = cute.make_rmem_tensor(cute.make_layout((n_acc,), stride=(1,)), Float32)
        for i in cutlass.range_constexpr(n_acc):
            acc[i] = Float32(0.0)
        w_base_addr = Int64(weight.toint()) + expert_base * Int64(8192 * 4) + Int64(tid) * Int64(16)
        x_addr = Int64(x.toint()) + Int64(tid) * Int64(8)
        dst = tid * Int32(4)
        for tile in cutlass.range(self.tiles, unroll=1):
            x_tile_addr = x_addr + Int64(tile * self.bk * 2)
            for r in cutlass.range_constexpr(self.rows_per_cta):
                if cutlass.const_expr(live_rows_ptr is None):
                    src_row = cutlass.min(row_base + Int64(r), last)
                else:
                    src_row = Int64(cutlass.min(row_base32 + Int32(r), live_rows - Int32(1)))
                u0, u1 = ld_global_nc_v2_u32(x_tile_addr + src_row * Int64(8192 * 2))
                s_x[r, dst] = _bf16_lo(u0)
                s_x[r, dst + Int32(1)] = _bf16_hi(u0)
                s_x[r, dst + Int32(2)] = _bf16_lo(u1)
                s_x[r, dst + Int32(3)] = _bf16_hi(u1)
            w_tile_off = Int64(tile * self.bk * 4)
            for e in cutlass.range_constexpr(self.experts_per_cta):
                w0, w1, w2, w3 = _ld_stream_f32x4(w_base_addr + Int64(e * 8192 * 4) + w_tile_off)
                s_w[dst] = w0
                s_w[dst + Int32(1)] = w1
                s_w[dst + Int32(2)] = w2
                s_w[dst + Int32(3)] = w3
                cute.arch.sync_threads()
                if cutlass.const_expr(self.rows_per_cta == 1):
                    if warp == Int32(0):
                        for c in cutlass.range_constexpr(16):
                            idx = Int32(c * 32) + lane
                            acc[e] = _add(acc[e], _mul(s_x[0, idx], s_w[idx]))
                else:
                    for c in cutlass.range_constexpr(16):
                        idx = Int32(c * 32) + lane
                        wv = s_w[idx]
                        for j in cutlass.range_constexpr(self.rows_per_warp):
                            r_idx = warp * Int32(self.rows_per_warp) + Int32(j)
                            at = e * self.rows_per_warp + j
                            acc[at] = _add(acc[at], _mul(s_x[r_idx, idx], wv))
                cute.arch.sync_threads()
        out_t = _view(out)
        if cutlass.const_expr(self.rows_per_cta == 1):
            if warp == Int32(0):
                for e in cutlass.range_constexpr(self.experts_per_cta):
                    total = _warp_sum(acc[e])
                    in_bounds = (
                        row_base < live
                        if cutlass.const_expr(live_rows_ptr is None)
                        else row_base32 < live_rows
                    )
                    if lane == Int32(0) and in_bounds:
                        out_t[row_base * Int64(256) + expert_base + Int64(e)] = total
        else:
            for e in cutlass.range_constexpr(self.experts_per_cta):
                for j in cutlass.range_constexpr(self.rows_per_warp):
                    total = _warp_sum(acc[e * self.rows_per_warp + j])
                    out_row = row_base + Int64(warp * Int32(self.rows_per_warp) + Int32(j))
                    in_bounds = (
                        out_row < live
                        if cutlass.const_expr(live_rows_ptr is None)
                        else (row_base32 + warp * Int32(self.rows_per_warp) + Int32(j)) < live_rows
                    )
                    if lane == Int32(0) and in_bounds:
                        out_t[out_row * Int64(256) + expert_base + Int64(e)] = total


class RouterProjection:
    """Bit-exact F32 router with SMEM-staged warps for decode/verify and tiled prefill.

    Every band executes the exact same per-lane ascending ``col = 32*k + lane``
    ``mul.rn.f32`` / ``add.rn.f32`` and ``_warp_sum`` sequence as
    :class:`_RouterScalar`, so an arbitrary row's logits are bit-identical
    whether it is launched alone (M=1), inside a verify step (M=2..64), or
    inside a wide prefill unit (M=2752..4096).
    """

    def __init__(self, scalar_max_rows: int = ROUTER_SCALAR_MAX_ROWS,
                 rows_per_warp: int = ROUTER_TILE_ROWS,
                 experts_per_warp: int = ROUTER_TILE_EXPERTS,
                 block_warps: int = ROUTER_BLOCK_WARPS,
                 row_groups: int = ROUTER_BLOCK_ROW_GROUPS):
        self.scalar_max_rows = int(scalar_max_rows)
        self.multiband = (
            self.scalar_max_rows == ROUTER_SCALAR_MAX_ROWS
            and (int(rows_per_warp), int(experts_per_warp), int(block_warps), int(row_groups))
            == (ROUTER_TILE_ROWS, ROUTER_TILE_EXPERTS, ROUTER_BLOCK_WARPS, ROUTER_BLOCK_ROW_GROUPS)
        )
        self.scalar = _RouterScalar()
        self.tiled = _RouterTiled(rows_per_warp, experts_per_warp, block_warps, row_groups, unroll_k=1)
        if self.multiband:
            self.m1 = _RouterSmemTiled(1, 1)
            self.m4 = _RouterSmemTiled(4, 1)
            self.m8 = _RouterSmemTiled(8, 1)
            self.m16 = _RouterSmemTiled(8, 4)
            self.m64 = _RouterSmemTiled(16, 4)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.multiband):
            if rows <= Int32(1):
                self.m1._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(4):
                self.m4._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(8):
                self.m8._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(16):
                self.m16._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(64):
                self.m64._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.tiled._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
        else:
            if rows <= Int32(self.scalar_max_rows):
                self.scalar._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.tiled._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)


class _RouterProjectionLive:
    def __init__(self, inner: RouterProjection):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_router_aot(*, scalar_max_rows: int = ROUTER_SCALAR_MAX_ROWS,
                       rows_per_warp: int = ROUTER_TILE_ROWS,
                       experts_per_warp: int = ROUTER_TILE_EXPERTS,
                       block_warps: int = ROUTER_BLOCK_WARPS,
                       row_groups: int = ROUTER_BLOCK_ROW_GROUPS,
                       live_rows: bool = False):
    """Compile the router program; the tile geometry only changes load reuse.

    Every geometry stores the same bits, so the geometry is a launch-time
    choice, never a numerics choice.
    """
    _validate_live_rows(live_rows)
    inner = RouterProjection(scalar_max_rows, rows_per_warp, experts_per_warp, block_warps, row_groups)
    launch = _RouterProjectionLive(inner) if live_rows else inner
    key = (8192, 256, int(scalar_max_rows), int(rows_per_warp), int(experts_per_warp),
           int(block_warps), int(row_groups))
    if inner.multiband:
        key += ("smem_multiband_v4",)
    if live_rows:
        key += ("live_rows",)
    return compile_program(
        launch,
        name="muse_router", operands=with_live_rows((
            Operand("x", torch.bfloat16, "[rows,8192]"),
            Operand("weight", torch.float32, "[256,8192]"),
            Operand("out", torch.float32, "[rows,256]", "out")), live_rows),
        scalars=(Scalar("rows"),),
        key=key,
        geometry=dict(width=8192, outputs=256, weight_dtype="f32",
                      scalar_max_rows=int(scalar_max_rows), tile_rows=int(rows_per_warp),
                      tile_experts=int(experts_per_warp), block_warps=int(block_warps),
                      block_row_groups=int(row_groups),
                      **({"live_rows": True} if live_rows else {})))


POINTWISE_MAX_LIVE_CTAS = 2048
# 864 = 3 * 288 (exact 3 waves on 48-SM GB10, 1 persistent wave <= 1020/1128 on
# 170-SM RTX 5090 & 188-SM RTX PRO 6000): zero wave-quantization tail while
# launching 234x fewer CTAs than bucket=256 (202,048 CTAs) at vocab=202,048.
SOFTCAP_MAX_LIVE_CTAS = 864


@dsl_user_op
def _ld_f32x4(address: Int64, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_f32x4(address: Int64, v0: Float32, v1: Float32, v2: Float32, v3: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip)


@cute.jit
def _softcap_f32(x: Float32) -> Float32:
    value = _bf16(_mul(_bf16(x), Float32(0.17677669529663687)))
    value = _bf16(div_rn_f32(value, Float32(20.0)))
    value = _bf16(cute.math.tanh(value, fastmath=False))
    return _bf16(_mul(value, Float32(20.0)))


class Softcap:
    def __init__(self, vocab):
        self.vocab = int(vocab)

    @cute.jit
    def _launch(self, logits: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(logits, out, rows).launch(
                grid=((Int64(rows) * Int64(self.vocab) + Int64(255)) // Int64(256), 1, 1),
                block=(256, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                total_vec4_blocks = (Int64(rows) * Int64(self.vocab) + Int64(1023)) // Int64(1024)
                grid_x = Int32(min(total_vec4_blocks, Int64(SOFTCAP_MAX_LIVE_CTAS)))
                self.kernel(logits, out, rows, live_rows_ptr).launch(
                    grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, logits: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(logits, out, rows, stream)

    @cute.kernel
    def kernel(self, logits: cute.Pointer, out: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            logits, out = _view(logits), _view(out)
            i = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
            if i < Int64(rows) * Int64(self.vocab):
                value = _bf16(_mul(_bf16(Float32(logits[i])), Float32(0.17677669529663687)))
                value = _bf16(div_rn_f32(value, Float32(20.0)))
                value = _bf16(cute.math.tanh(value, fastmath=False))
                out[i] = _bf16(_mul(value, Float32(20.0)))
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_elems = Int64(live) * Int64(self.vocab)
            bid = Int64(cute.arch.block_idx()[0])
            if bid * Int64(1024) >= active_elems:
                exit_thread()
            vec4_count = active_elems // Int64(4)
            tid = Int64(cute.arch.thread_idx()[0])
            stride = Int64(cute.arch.grid_dim()[0]) * Int64(256)
            logits_addr = Int64(logits.toint())
            out_addr = Int64(out.toint())
            idx4 = bid * Int64(256) + tid
            while idx4 < vec4_count:
                byte_off = idx4 * Int64(16)
                v0, v1, v2, v3 = _ld_f32x4(logits_addr + byte_off)
                _st_f32x4(
                    out_addr + byte_off,
                    _softcap_f32(v0),
                    _softcap_f32(v1),
                    _softcap_f32(v2),
                    _softcap_f32(v3),
                )
                idx4 += stride
            if cutlass.const_expr(self.vocab % 4 != 0):
                if bid == Int64(0):
                    tail_i = vec4_count * Int64(4) + tid
                    if tail_i < active_elems:
                        logits_t, out_t = _view(logits), _view(out)
                        out_t[tail_i] = _softcap_f32(Float32(logits_t[tail_i]))


class _SoftcapLive:
    def __init__(self, inner: Softcap):
        self.inner = inner

    @cute.jit
    def __call__(self, logits: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(logits, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_softcap_aot(*, vocab=202048, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if vocab <= 0:
        raise ValueError("Muse vocab must be positive")
    inner = Softcap(vocab)
    launch = _SoftcapLive(inner) if live_rows else inner
    return compile_program(launch, name="muse_softcap", operands=with_live_rows((
        Operand("logits", torch.float32, f"[rows,{vocab}]"),
        Operand("out", torch.float32, f"[rows,{vocab}]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(vocab,) + (("live_rows",) if live_rows else ()),
        geometry=dict(vocab=vocab, multiplier=0.17677669529663687, softcap=20.0,
                      **({"live_rows": True} if live_rows else {})))


class ResidualGate:
    @cute.jit
    def _launch(self, residual: cute.Pointer, x: cute.Pointer, alpha: cute.Pointer,
                beta: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(residual, x, alpha, beta, out, rows).launch(
                grid=((rows * Int32(8192) + Int32(255)) // Int32(256), 1, 1),
                block=(256, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                total_blocks = (Int64(rows) * Int64(8192) + Int64(255)) // Int64(256)
                grid_x = Int32(min(total_blocks, Int64(POINTWISE_MAX_LIVE_CTAS)))
                self.kernel(residual, x, alpha, beta, out, rows, live_rows_ptr).launch(
                    grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, residual: cute.Pointer, x: cute.Pointer, alpha: cute.Pointer,
                 beta: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(residual, x, alpha, beta, out, rows, stream)

    @cute.kernel
    def kernel(self, residual: cute.Pointer, x: cute.Pointer, alpha: cute.Pointer,
               beta: cute.Pointer, out: cute.Pointer, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            residual, x, alpha, beta, out = _view(residual), _view(x), _view(alpha), _view(beta), _view(out)
            i = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
            if i < Int64(rows) * Int64(8192):
                col = i % Int64(8192)
                out[i] = BFloat16(_add(_mul(Float32(alpha[col]), Float32(residual[i])),
                                       _mul(Float32(beta[col]), Float32(x[i]))))
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_elems = Int64(live) * Int64(8192)
            bid = Int64(cute.arch.block_idx()[0])
            if bid * Int64(256) >= active_elems:
                exit_thread()
            residual, x, alpha, beta, out = _view(residual), _view(x), _view(alpha), _view(beta), _view(out)
            stride = Int64(cute.arch.grid_dim()[0]) * Int64(256)
            i = bid * Int64(256) + Int64(cute.arch.thread_idx()[0])
            while i < active_elems:
                col = i % Int64(8192)
                out[i] = BFloat16(_add(_mul(Float32(alpha[col]), Float32(residual[i])),
                                       _mul(Float32(beta[col]), Float32(x[i]))))
                i += stride


class _ResidualGateLive:
    def __init__(self, inner: ResidualGate):
        self.inner = inner

    @cute.jit
    def __call__(self, residual: cute.Pointer, x: cute.Pointer, alpha: cute.Pointer,
                 beta: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(residual, x, alpha, beta, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_residual_gate_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = ResidualGate()
    launch = _ResidualGateLive(inner) if live_rows else inner
    return compile_program(launch, name="muse_residual_gate", operands=with_live_rows((
        Operand("residual", torch.bfloat16, "[rows,8192]"),
        Operand("x", torch.bfloat16, "[rows,8192]"),
        Operand("alpha", torch.float32, "[8192]"),
        Operand("beta", torch.float32, "[8192]"),
        Operand("out", torch.bfloat16, "[rows,8192]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(8192, 0.3) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=8192, temperature=0.3, **({"live_rows": True} if live_rows else {})))


class RouteSelect:
    """Eight deterministic warp argmax passes; sum in descending selected order."""
    @cute.jit
    def _launch(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer,
                weights: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(logits, bias, ids, weights).launch(grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(logits, bias, ids, weights, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer,
                 weights: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(logits, bias, ids, weights, rows, stream)

    @cute.kernel
    def kernel(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer, weights: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        logits, bias, ids, weights = _view(logits), _view(bias), _view(ids), _view(weights)
        row = Int64(cute.arch.block_idx()[0])
        lane = Int32(cute.arch.thread_idx()[0])
        scores = cute.make_rmem_tensor((8,), Float32)
        biased = cute.make_rmem_tensor((8,), Float32)
        selected = cute.make_rmem_tensor((8,), Int32)
        values = cute.make_rmem_tensor((8,), Float32)
        for j in cutlass.range_constexpr(8):
            expert = lane + Int32(j * 32)
            scaled = _mul(Float32(logits[row * Int64(256) + Int64(expert)]), Float32(0.1767766952966369))
            # Widen only exp to avoid the device expf approximation moving top-k ties.
            exponent = Float32(cute.math.exp(Float64(-scaled), fastmath=False))
            scores[j] = div_rn_f32(Float32(1.0), _add(Float32(1.0), exponent))
            biased[j] = _add(scores[j], Float32(bias[expert]))
        total = Float32(0.0)
        for slot in cutlass.range_constexpr(8):
            best = -Float32.inf
            for j in cutlass.range_constexpr(8):
                best = cutlass.max(best, biased[j])
            best = _warp_max(best)
            expert = Int32(256)
            value = Float32(0.0)
            for j in cutlass.range_constexpr(8):
                candidate = lane + Int32(j * 32)
                if (biased[j] == best) & (candidate < expert):
                    expert = candidate
                    value = scores[j]
            # The lower id wins exact ties, including across lanes.
            for delta in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_bfly(expert, 1 << delta)
                expert = cutlass.min(expert, other)
            for j in cutlass.range_constexpr(8):
                if lane + Int32(j * 32) == expert:
                    value = scores[j]
                    biased[j] = -Float32.inf
            value = cute.arch.shuffle_sync(value, expert % Int32(32))
            selected[slot], values[slot] = expert, value
            total = _add(total, value)
        total = _add(total, Float32(1e-15))
        if lane == Int32(0):
            for slot in cutlass.range_constexpr(8):
                at = row * Int64(8) + Int64(slot)
                ids[at] = selected[slot]
                weights[at] = div_rn_f32(values[slot], total)


class _RouteSelectLive:
    def __init__(self, inner: RouteSelect):
        self.inner = inner

    @cute.jit
    def __call__(self, logits: cute.Pointer, bias: cute.Pointer, ids: cute.Pointer,
                 weights: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(logits, bias, ids, weights, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_route_select_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = RouteSelect()
    launch = _RouteSelectLive(inner) if live_rows else inner
    return compile_program(launch, name="muse_route_select", operands=with_live_rows((
        Operand("logits", torch.float32, "[rows,256]"),
        Operand("bias", torch.float32, "[256]"),
        Operand("ids", torch.int32, "[rows,8]", "out", align=4),
        Operand("weights", torch.float32, "[rows,8]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(256, 8, 0.1767766952966369) + (("live_rows",) if live_rows else ()),
        geometry=dict(experts=256, topk=8, multiplier=0.1767766952966369, epsilon=1e-15,
                      **({"live_rows": True} if live_rows else {})))


class RowNorm:
    def __init__(self, width, mode, eps):
        self.width, self.mode, self.eps = int(width), mode, float(eps)

    @cute.jit
    def _launch(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, weight, out).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(x, weight, out, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, weight, out, rows, stream)

    @cute.jit
    def value(self, x: cute.Tensor, w: cute.Tensor, base: Int64, col: Int64):
        v = Float32(x[base + col])
        if cutlass.const_expr(self.mode == "input_scaled"):
            v = _bf16(_mul(v, _bf16(_add(Float32(1.0), Float32(w[col])))))
        return v

    @cute.kernel
    def kernel(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        x, weight, out = _view(x), _view(weight), _view(out)
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp, lane = tid // Int32(32), tid % Int32(32)
        base = row * Int64(self.width)
        squares = Float32(0.0)
        for slab_group in cutlass.range_constexpr((self.width + 1023) // 1024):
            for j in cutlass.range_constexpr(4):
                col = Int64(slab_group * 1024) + Int64(warp) * Int64(128) + Int64(lane) * Int64(4) + Int64(j)
                if col < Int64(self.width):
                    value = self.value(x, weight, base, col)
                    squares = _add(squares, _mul(value, value))
        squares = _warp_sum(squares)
        totals = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)))
        if lane == Int32(0):
            totals[warp] = squares
        cute.arch.sync_threads()
        total = Float32(0.0)
        for w in cutlass.range_constexpr(8):
            total = _add(total, Float32(totals[w]))
        variance = _add(div_rn_f32(total, Float32(self.width)), Float32(self.eps))
        inv = div_rn_f32(Float32(1.0), _sqrt_rn(variance))
        for chunk in cutlass.range_constexpr((self.width + 255) // 256):
            col = Int64(chunk * 256) + Int64(tid)
            if col < Int64(self.width):
                value = _mul(self.value(x, weight, base, col), inv)
                if cutlass.const_expr(self.mode == "centered"):
                    value = _mul(value, _bf16(_add(Float32(1.0), Float32(weight[col]))))
                elif cutlass.const_expr(self.mode == "scaled"):
                    value = _mul(value, Float32(weight[col]))
                out[base + col] = BFloat16(value)


class WeightlessNorm:
    def __init__(self, width, eps):
        self.norm = RowNorm(width, "weightless", eps)

    @cute.jit
    def _launch(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.norm._launch(x, x, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, out, rows, stream)


class _RowNormLive:
    def __init__(self, inner: RowNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, weight: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, weight, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _WeightlessNormLive:
    def __init__(self, inner: WeightlessNorm):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, out, rows, stream, live_rows_ptr=live_rows_ptr)


NORMS = {
    "embed_norm": (8192, "weightless", 1e-5),
    "input_norm": (8192, "centered", 1e-5),
    "pre_ffn_norm": (8192, "centered", 1e-5),
    "pre_expert_norm": (4096, "centered", 1e-5),
    "post_attn_norm": (8192, "weightless", 1e-8),
    "post_ffn_norm": (8192, "input_scaled", 1e-8),
    "final_norm": (8192, "scaled", 1e-5),
}


def compile_norm_aot(*, op, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if op not in NORMS:
        raise ValueError(f"unknown Muse norm: {op}")
    width, mode, eps = NORMS[op]
    operands = (Operand("x", torch.bfloat16, f"[rows,{width}]"),)
    if mode != "weightless":
        operands += (Operand("weight", torch.bfloat16, f"[{width}]"),)
    operands = with_live_rows(operands + (Operand("out", torch.bfloat16, f"[rows,{width}]", "out"),), live_rows)
    if mode == "weightless":
        inner = WeightlessNorm(width, eps)
        launch = _WeightlessNormLive(inner) if live_rows else inner
    else:
        inner = RowNorm(width, mode, eps)
        launch = _RowNormLive(inner) if live_rows else inner
    return compile_program(launch, name=f"muse_{op}", operands=operands, scalars=(Scalar("rows"),),
        key=(width, mode, eps) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, mode=mode, eps=eps, **({"live_rows": True} if live_rows else {})))


class HeadNorm:
    def __init__(self, heads, *, scale=1.0, rotary=False, gate=False):
        self.heads, self.scale = int(heads), float(scale)
        self.rotary, self.gate = bool(rotary), bool(gate)

    @cute.jit
    def _launch(self, x: cute.Pointer, positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
                gate: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(x, positions, cos, sin, gate, out).launch(
                grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                grid_x = Int32(min(Int64(rows) * Int64(self.heads), Int64(POINTWISE_MAX_LIVE_CTAS)))
                self.kernel(x, positions, cos, sin, gate, out, rows, live_rows_ptr).launch(
                    grid=(grid_x, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
                 gate: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(x, positions, cos, sin, gate, out, rows, stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
               gate: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            x, positions, cos, sin, gate, out = _view(x), _view(positions), _view(cos), _view(sin), _view(gate), _view(out)
            row, head = Int64(cute.arch.block_idx()[0]), Int64(cute.arch.block_idx()[1])
            lane = Int64(cute.arch.thread_idx()[0])
            base = (row * Int64(self.heads) + head) * Int64(64)
            a, b = Float32(x[base + lane]), Float32(x[base + lane + Int64(32)])
            squares = Float32(0.0)
            if lane < Int64(16):
                for j in cutlass.range_constexpr(4):
                    value = Float32(x[base + lane * Int64(4) + Int64(j)])
                    squares = _add(squares, _mul(value, value))
            squares = _warp_sum(squares)
            inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(_mul(squares, Float32(1.0 / 64)), Float32(1e-5))))
            a, b = _bf16(_mul(a, inv)), _bf16(_mul(b, inv))
            if cutlass.const_expr(self.scale != 1.0):
                a, b = _bf16(_mul(a, Float32(self.scale))), _bf16(_mul(b, Float32(self.scale)))
            if cutlass.const_expr(self.rotary):
                at = Int64(positions[row]) * Int64(32) + lane
                ra = _bf16(_add(_bf16(_mul(a, Float32(cos[at]))), _bf16(_mul(-b, Float32(sin[at])))))
                rb = _bf16(_add(_bf16(_mul(b, Float32(cos[at]))),
                                _bf16(_mul(a, Float32(sin[at])))))
                a, b = ra, rb
            if cutlass.const_expr(self.gate):
                a = _bf16(_mul(a, _bf16(_sigmoid(Float32(gate[base + lane])))))
                b = _bf16(_mul(b, _bf16(_sigmoid(Float32(gate[base + lane + Int64(32)])))))
            out[base + lane], out[base + lane + Int64(32)] = BFloat16(a), BFloat16(b)
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_work = live.to(Int64) * Int64(self.heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            x, positions, cos, sin, gate, out = _view(x), _view(positions), _view(cos), _view(sin), _view(gate), _view(out)
            lane = Int64(cute.arch.thread_idx()[0])
            work_idx = bid
            while work_idx < active_work:
                row = work_idx // Int64(self.heads)
                base = work_idx * Int64(64)
                a, b = Float32(x[base + lane]), Float32(x[base + lane + Int64(32)])
                squares = Float32(0.0)
                if lane < Int64(16):
                    for j in cutlass.range_constexpr(4):
                        value = Float32(x[base + lane * Int64(4) + Int64(j)])
                        squares = _add(squares, _mul(value, value))
                squares = _warp_sum(squares)
                inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(_mul(squares, Float32(1.0 / 64)), Float32(1e-5))))
                a, b = _bf16(_mul(a, inv)), _bf16(_mul(b, inv))
                if cutlass.const_expr(self.scale != 1.0):
                    a, b = _bf16(_mul(a, Float32(self.scale))), _bf16(_mul(b, Float32(self.scale)))
                if cutlass.const_expr(self.rotary):
                    at = Int64(positions[row]) * Int64(32) + lane
                    ra = _bf16(_add(_bf16(_mul(a, Float32(cos[at]))), _bf16(_mul(-b, Float32(sin[at])))))
                    rb = _bf16(_add(_bf16(_mul(b, Float32(cos[at]))),
                                    _bf16(_mul(a, Float32(sin[at])))))
                    a, b = ra, rb
                if cutlass.const_expr(self.gate):
                    a = _bf16(_mul(a, _bf16(_sigmoid(Float32(gate[base + lane])))))
                    b = _bf16(_mul(b, _bf16(_sigmoid(Float32(gate[base + lane + Int64(32)])))))
                out[base + lane], out[base + lane + Int64(32)] = BFloat16(a), BFloat16(b)
                work_idx += stride


class KvRecordNorm:
    """Muse QK-norm KV record writer (BF16, FP8, K1 int, or Design B BMS ``sealkv_i4``).

    BMS open-page writer (``kv_cache in ("i4m", "i8:i4m")``, ``rotary=False``, 64-row pages):
    addresses ``dst`` in strict ``Int64`` via ``(slot // 64) * page_stride_bytes + (slot % 64)
    * record_bytes``, zeros the 4 ``sealkv_i4`` page headers on ``slot % 64 == 0`` (head 0 CTA
    only, zero cross-CTA races), writes K1-identical open-page records via
    ``store_bms_open_head_strided32``, and mirrors post-norm BF16 BMS channels (``[K | V]`` for
    ``i4m``, ``[V]`` for ``i8:i4m``) into persistent open-page ``staging`` (when
    ``staging_slots[row] >= 0``, zero deref when ``< 0``) and reusable per-launch ``launch_rows``
    (when ``launch_rows_stride > 0``, zero deref on decode when ``launch_rows_stride == 0``).

    Precondition (I1): a single launch must never write tokens from two distinct 64-token pages
    to the same persistent ``staging_slot >= 0`` before sealing; callers must split page-crossing
    decode/replay/prefill chunks and seal between chunks, setting ``staging_slots[row] = -1`` for
    complete interior prefill pages sealed from ``launch_rows``.
    """

    def __init__(self, heads, rotary, kv_cache="bf16"):
        if kv_cache in ("i4mr", "i8:i4mr"):
            raise ValueError(
                f"rotated BMS KV format {kv_cache!r} (+RHT_128) is not supported for Muse head_dim=64"
            )
        if rotary and kv_cache in GQA_BMS_FORMATS:
            raise ValueError(f"Muse SWA (rotary=True) does not support BMS format {kv_cache!r}")
        self.heads, self.rotary, self.fp8 = heads, rotary, kv_cache == "fp8"
        self.is_bms = kv_cache in GQA_BMS_FORMATS
        self.int_layout = (integer_record_layout(heads, 64, 64, kv_cache, swa=rotary)
                           if kv_cache in GQA_ALL_INT_FORMATS else None)
        if self.is_bms:
            self.page_layout = integer_page_layout(
                heads, 64, 64, kv_cache, page_rows=KV_BMS_SEAL_ROWS, swa=False
            )
            self.page_stride_bytes = self.page_layout.page_stride_bytes
            self.k_is_bms = is_bms_fmt(self.int_layout.k_fmt)
            self.v_is_bms = is_bms_fmt(self.int_layout.v_fmt)
            self.bms_channels = integer_bms_channels(self.int_layout)
            self.k_stage_bytes = (heads * 64 * 2) if self.k_is_bms else 0
            self.v_stage_bytes = (heads * 64 * 2) if self.v_is_bms else 0
            self.stage_row_bytes = self.k_stage_bytes + self.v_stage_bytes
        else:
            self.page_layout = None
            self.page_stride_bytes = 0
            self.k_is_bms = False
            self.v_is_bms = False
            self.bms_channels = 0
            self.k_stage_bytes = 0
            self.v_stage_bytes = 0
            self.stage_row_bytes = 0

    @cute.jit
    def _write_bms_row_head(
        self,
        k_raw: cute.Tensor,
        v: cute.Tensor,
        slots: cute.Tensor,
        destination: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Tensor,
        launch_rows: cute.Pointer,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        row: Int64,
        head: Int64,
        lane: Int64,
        vals: cute.Tensor,
    ):
        slot = Int64(slots[row])
        if slot >= Int64(0):
            base = (row * Int64(self.heads) + head) * Int64(64)
            a, b = Float32(k_raw[base + lane]), Float32(k_raw[base + lane + Int64(32)])
            squares = Float32(0.0)
            if lane < Int64(16):
                for j in cutlass.range_constexpr(4):
                    value = Float32(k_raw[base + lane * Int64(4) + Int64(j)])
                    squares = _add(squares, _mul(value, value))
            squares = _warp_sum(squares)
            inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(_mul(squares, Float32(1.0 / 64)), Float32(1e-5))))
            a, b = _bf16(_mul(a, inv)), _bf16(_mul(b, inv))
            page_id = slot // Int64(KV_BMS_SEAL_ROWS)
            in_page = slot - page_id * Int64(KV_BMS_SEAL_ROWS)
            page_base = Int64(destination.toint()) + page_id * Int64(self.page_stride_bytes)
            record = page_base + in_page * Int64(self.int_layout.record_bytes)
            vals[0], vals[1] = a, b
            store_bms_open_head_strided32(vals, record, Int32(head), Int32(lane), self.int_layout, True)
            va = Float32(v[base + lane])
            vb = Float32(v[base + lane + Int64(32)])
            vals[0], vals[1] = va, vb
            store_bms_open_head_strided32(vals, record, Int32(head), Int32(lane), self.int_layout, False)
            if head == Int64(0):
                zero_record_pad(record, Int32(lane), self.int_layout)
                if in_page == Int64(0):
                    zero_bms_page_headers(
                        page_base,
                        self.page_layout.headers_offset,
                        self.page_layout.headers_per_page * self.page_layout.header_bytes,
                        Int32(lane),
                        32,
                    )
            stage_slot = Int64(staging_slots[row])
            stage_valid = stage_slot >= Int64(0)
            stage_row = (
                Int64(staging.toint())
                + stage_slot * (staging_slot_stride * Int64(2))
                + in_page * Int64(self.stage_row_bytes)
            )
            launch_valid = launch_rows_stride > Int64(0)
            launch_row = Int64(launch_rows.toint()) + row * (launch_rows_stride * Int64(2))
            if cutlass.const_expr(self.k_is_bms):
                if stage_valid:
                    dst_sk = cute.make_tensor(
                        cute.make_ptr(BFloat16, stage_row + head * Int64(64 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((64,)),
                    )
                    dst_sk[Int32(lane)] = BFloat16(a)
                    dst_sk[Int32(lane) + Int32(32)] = BFloat16(b)
                if launch_valid:
                    dst_lk = cute.make_tensor(
                        cute.make_ptr(BFloat16, launch_row + head * Int64(64 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((64,)),
                    )
                    dst_lk[Int32(lane)] = BFloat16(a)
                    dst_lk[Int32(lane) + Int32(32)] = BFloat16(b)
            if cutlass.const_expr(self.v_is_bms):
                if stage_valid:
                    dst_sv = cute.make_tensor(
                        cute.make_ptr(BFloat16,
                                      stage_row + Int64(self.k_stage_bytes) + head * Int64(64 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((64,)),
                    )
                    dst_sv[Int32(lane)] = BFloat16(va)
                    dst_sv[Int32(lane) + Int32(32)] = BFloat16(vb)
                if launch_valid:
                    dst_lv = cute.make_tensor(
                        cute.make_ptr(BFloat16,
                                      launch_row + Int64(self.k_stage_bytes) + head * Int64(64 * 2),
                                      cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((64,)),
                    )
                    dst_lv[Int32(lane)] = BFloat16(va)
                    dst_lv[Int32(lane) + Int32(32)] = BFloat16(vb)

    @cute.kernel
    def bms_kernel(
        self,
        k_raw: cute.Pointer,
        v: cute.Pointer,
        slots: cute.Pointer,
        dst: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is None):
            k_raw_t, v_t, slots_t, stage_slots_t = (
                _view(p) for p in (k_raw, v, slots, staging_slots)
            )
            row, head = Int64(cute.arch.block_idx()[0]), Int64(cute.arch.block_idx()[1])
            lane = Int64(cute.arch.thread_idx()[0])
            vals = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
            self._write_bms_row_head(
                k_raw_t, v_t, slots_t, dst, staging, stage_slots_t, launch_rows,
                staging_slot_stride, launch_rows_stride, row, head, lane, vals,
            )
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_work = live.to(Int64) * Int64(self.heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            k_raw_t, v_t, slots_t, stage_slots_t = (
                _view(p) for p in (k_raw, v, slots, staging_slots)
            )
            lane = Int64(cute.arch.thread_idx()[0])
            vals = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
            work_idx = bid
            while work_idx < active_work:
                row = work_idx // Int64(self.heads)
                head = work_idx - row * Int64(self.heads)
                self._write_bms_row_head(
                    k_raw_t, v_t, slots_t, dst, staging, stage_slots_t, launch_rows,
                    staging_slot_stride, launch_rows_stride, row, head, lane, vals,
                )
                work_idx += stride

    @cute.kernel
    def kernel(self, k_raw: cute.Pointer, v: cute.Pointer, positions: cute.Pointer,
               cos: cute.Pointer, sin: cute.Pointer, slots: cute.Pointer, dst: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            destination = dst
            k_raw, v, positions, cos, sin, slots, dst = (
                _view(p) for p in (k_raw, v, positions, cos, sin, slots, dst))
            row, head = Int64(cute.arch.block_idx()[0]), Int64(cute.arch.block_idx()[1])
            lane = Int64(cute.arch.thread_idx()[0])
            slot = Int64(slots[row])
            if slot >= Int64(0):
                base = (row * Int64(self.heads) + head) * Int64(64)
                a, b = Float32(k_raw[base + lane]), Float32(k_raw[base + lane + Int64(32)])
                # Match HeadNorm's arithmetic and BF16 boundaries before scattering.
                squares = Float32(0.0)
                if lane < Int64(16):
                    for j in cutlass.range_constexpr(4):
                        value = Float32(k_raw[base + lane * Int64(4) + Int64(j)])
                        squares = _add(squares, _mul(value, value))
                squares = _warp_sum(squares)
                inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(_mul(squares, Float32(1.0 / 64)), Float32(1e-5))))
                a, b = _bf16(_mul(a, inv)), _bf16(_mul(b, inv))
                if cutlass.const_expr(self.rotary):
                    at = Int64(positions[row]) * Int64(32) + lane
                    ra = _bf16(_add(_bf16(_mul(a, Float32(cos[at]))), _bf16(_mul(-b, Float32(sin[at])))))
                    rb = _bf16(_add(_bf16(_mul(b, Float32(cos[at]))),
                                    _bf16(_mul(a, Float32(sin[at])))))
                    a, b = ra, rb
                if cutlass.const_expr(self.int_layout is not None):
                    record = Int64(destination.toint()) + slot * Int64(self.int_layout.record_bytes)
                    vals = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
                    vals[0], vals[1] = a, b
                    store_int_head_strided32(vals, record, Int32(head), Int32(lane), self.int_layout, True)
                    vals[0], vals[1] = Float32(v[base + lane]), Float32(v[base + lane + Int64(32)])
                    store_int_head_strided32(vals, record, Int32(head), Int32(lane), self.int_layout, False)
                    if head == Int64(0):
                        zero_record_pad(record, Int32(lane), self.int_layout)
                elif cutlass.const_expr(self.fp8):
                    va, vb = Float32(v[base + lane]), Float32(v[base + lane + Int64(32)])
                    ks = _fp8_scale(_warp_max(cutlass.max(cute.math.abs(a), cute.math.abs(b))))
                    vs = _fp8_scale(_warp_max(cutlass.max(cute.math.abs(va), cute.math.abs(vb))))
                    ki, vi = div_rn_f32(Float32(1.0), ks), div_rn_f32(Float32(1.0), vs)
                    record = Int64(destination.toint()) + slot * Int64(self.heads * 136)
                    scales = cute.make_tensor(cute.make_ptr(Float32, record + Int64(self.heads * 128),
                        cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((self.heads * 2,)))
                    if lane == Int64(0):
                        scales[head], scales[head + Int64(self.heads)] = ks, vs
                    words = cute.make_tensor(cute.make_ptr(Uint32, record, cute.AddressSpace.gmem,
                        assumed_align=16), cute.make_layout((self.heads * 32,)))
                    for item in cutlass.range_constexpr(4):
                        value = a * ki
                        if cutlass.const_expr(item == 1):
                            value = b * ki
                        elif cutlass.const_expr(item == 2):
                            value = va * vi
                        elif cutlass.const_expr(item == 3):
                            value = vb * vi
                        v1 = cute.arch.shuffle_sync_bfly(value, offset=1)
                        v2 = cute.arch.shuffle_sync_bfly(value, offset=2)
                        v3 = cute.arch.shuffle_sync_bfly(v1, offset=2)
                        word_at = head * Int64(16) + lane // Int64(4) + Int64((item % 2) * 8)
                        if cutlass.const_expr(item >= 2):
                            word_at += Int64(self.heads * 16)
                        if lane % Int64(4) == Int64(0):
                            words[word_at] = cvt_f32x4_to_e4m3x4(value, v1, v2, v3)
                else:
                    at = slot * Int64(self.heads * 128) + head * Int64(64) + lane
                    dst[at], dst[at + Int64(32)] = BFloat16(a), BFloat16(b)
                    dst[at + Int64(self.heads * 64)] = v[base + lane]
                    dst[at + Int64(self.heads * 64 + 32)] = v[base + lane + Int64(32)]
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_work = live.to(Int64) * Int64(self.heads)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            destination = dst
            k_raw, v, positions, cos, sin, slots, dst = (
                _view(p) for p in (k_raw, v, positions, cos, sin, slots, dst))
            lane = Int64(cute.arch.thread_idx()[0])
            if cutlass.const_expr(self.int_layout is not None):
                vals = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
            work_idx = bid
            while work_idx < active_work:
                row = work_idx // Int64(self.heads)
                head = work_idx - row * Int64(self.heads)
                slot = Int64(slots[row])
                if slot >= Int64(0):
                    base = work_idx * Int64(64)
                    a, b = Float32(k_raw[base + lane]), Float32(k_raw[base + lane + Int64(32)])
                    # Match HeadNorm's arithmetic and BF16 boundaries before scattering.
                    squares = Float32(0.0)
                    if lane < Int64(16):
                        for j in cutlass.range_constexpr(4):
                            value = Float32(k_raw[base + lane * Int64(4) + Int64(j)])
                            squares = _add(squares, _mul(value, value))
                    squares = _warp_sum(squares)
                    inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(_mul(squares, Float32(1.0 / 64)), Float32(1e-5))))
                    a, b = _bf16(_mul(a, inv)), _bf16(_mul(b, inv))
                    if cutlass.const_expr(self.rotary):
                        at = Int64(positions[row]) * Int64(32) + lane
                        ra = _bf16(_add(_bf16(_mul(a, Float32(cos[at]))), _bf16(_mul(-b, Float32(sin[at])))))
                        rb = _bf16(_add(_bf16(_mul(b, Float32(cos[at]))),
                                        _bf16(_mul(a, Float32(sin[at])))))
                        a, b = ra, rb
                    if cutlass.const_expr(self.int_layout is not None):
                        record = Int64(destination.toint()) + slot * Int64(self.int_layout.record_bytes)
                        vals[0], vals[1] = a, b
                        store_int_head_strided32(vals, record, Int32(head), Int32(lane), self.int_layout, True)
                        vals[0], vals[1] = Float32(v[base + lane]), Float32(v[base + lane + Int64(32)])
                        store_int_head_strided32(vals, record, Int32(head), Int32(lane), self.int_layout, False)
                        if head == Int64(0):
                            zero_record_pad(record, Int32(lane), self.int_layout)
                    elif cutlass.const_expr(self.fp8):
                        va, vb = Float32(v[base + lane]), Float32(v[base + lane + Int64(32)])
                        ks = _fp8_scale(_warp_max(cutlass.max(cute.math.abs(a), cute.math.abs(b))))
                        vs = _fp8_scale(_warp_max(cutlass.max(cute.math.abs(va), cute.math.abs(vb))))
                        ki, vi = div_rn_f32(Float32(1.0), ks), div_rn_f32(Float32(1.0), vs)
                        record = Int64(destination.toint()) + slot * Int64(self.heads * 136)
                        scales = cute.make_tensor(cute.make_ptr(Float32, record + Int64(self.heads * 128),
                            cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((self.heads * 2,)))
                        if lane == Int64(0):
                            scales[head], scales[head + Int64(self.heads)] = ks, vs
                        words = cute.make_tensor(cute.make_ptr(Uint32, record, cute.AddressSpace.gmem,
                            assumed_align=16), cute.make_layout((self.heads * 32,)))
                        for item in cutlass.range_constexpr(4):
                            value = a * ki
                            if cutlass.const_expr(item == 1):
                                value = b * ki
                            elif cutlass.const_expr(item == 2):
                                value = va * vi
                            elif cutlass.const_expr(item == 3):
                                value = vb * vi
                            v1 = cute.arch.shuffle_sync_bfly(value, offset=1)
                            v2 = cute.arch.shuffle_sync_bfly(value, offset=2)
                            v3 = cute.arch.shuffle_sync_bfly(v1, offset=2)
                            word_at = head * Int64(16) + lane // Int64(4) + Int64((item % 2) * 8)
                            if cutlass.const_expr(item >= 2):
                                word_at += Int64(self.heads * 16)
                            if lane % Int64(4) == Int64(0):
                                words[word_at] = cvt_f32x4_to_e4m3x4(value, v1, v2, v3)
                    else:
                        at = slot * Int64(self.heads * 128) + head * Int64(64) + lane
                        dst[at], dst[at + Int64(32)] = BFloat16(a), BFloat16(b)
                        dst[at + Int64(self.heads * 64)] = v[base + lane]
                        dst[at + Int64(self.heads * 64 + 32)] = v[base + lane + Int64(32)]
                work_idx += stride


class QkNormRope:
    def __init__(self, heads, kv_heads, rotary, kv_cache="bf16"):
        self.q = HeadNorm(heads, scale=5.4730064863875, rotary=rotary)
        self.kv = KvRecordNorm(kv_heads, rotary, kv_cache)

    @cute.jit
    def _launch(self, q_raw: cute.Pointer, k_raw: cute.Pointer, v: cute.Pointer,
                positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
                kv_slots: cute.Pointer, q: cute.Pointer, kv_dst: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None,
                staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None,
                staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None):
        if cutlass.const_expr(self.kv.is_bms):
            if cutlass.const_expr(
                staging is None
                or staging_slots is None
                or launch_rows is None
                or staging_slot_stride is None
                or launch_rows_stride is None
            ):
                raise ValueError(
                    "QkNormRope BMS requires staging, staging_slots, launch_rows, "
                    "staging_slot_stride, and launch_rows_stride"
                )
            if rows > Int32(0):
                self.q._launch(q_raw, positions, cos, sin, q_raw, q, rows, stream, live_rows_ptr=live_rows_ptr)
                if cutlass.const_expr(live_rows_ptr is None):
                    self.kv.bms_kernel(
                        k_raw, v, kv_slots, kv_dst, staging, staging_slots, launch_rows,
                        staging_slot_stride, launch_rows_stride,
                    ).launch(grid=(rows, self.kv.heads, 1), block=(32, 1, 1), stream=stream)
                else:
                    kv_grid = Int32(min(Int64(rows) * Int64(self.kv.heads), Int64(POINTWISE_MAX_LIVE_CTAS)))
                    self.kv.bms_kernel(
                        k_raw, v, kv_slots, kv_dst, staging, staging_slots, launch_rows,
                        staging_slot_stride, launch_rows_stride, rows, live_rows_ptr,
                    ).launch(grid=(kv_grid, 1, 1), block=(32, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.q._launch(q_raw, positions, cos, sin, q_raw, q, rows, stream, live_rows_ptr=live_rows_ptr)
                if cutlass.const_expr(live_rows_ptr is None):
                    self.kv.kernel(k_raw, v, positions, cos, sin, kv_slots, kv_dst).launch(
                        grid=(rows, self.kv.heads, 1), block=(32, 1, 1), stream=stream)
                else:
                    kv_grid = Int32(min(Int64(rows) * Int64(self.kv.heads), Int64(POINTWISE_MAX_LIVE_CTAS)))
                    self.kv.kernel(k_raw, v, positions, cos, sin, kv_slots, kv_dst, rows, live_rows_ptr).launch(
                        grid=(kv_grid, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, q_raw: cute.Pointer, k_raw: cute.Pointer, v: cute.Pointer,
                 positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
                 kv_slots: cute.Pointer, q: cute.Pointer, kv_dst: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst, rows, stream)


class _QkNormRopeLive:
    def __init__(self, inner: QkNormRope):
        self.inner = inner

    @cute.jit
    def __call__(self, q_raw: cute.Pointer, k_raw: cute.Pointer, v: cute.Pointer,
                 positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
                 kv_slots: cute.Pointer, q: cute.Pointer, kv_dst: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _QkNormRopeBms:
    def __init__(self, inner: QkNormRope):
        self.inner = inner

    @cute.jit
    def __call__(self, q_raw: cute.Pointer, k_raw: cute.Pointer, v: cute.Pointer,
                 positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
                 kv_slots: cute.Pointer, q: cute.Pointer, kv_dst: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 rows: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64,
                 stream: cuda.CUstream):
        self.inner._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst, rows, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _QkNormRopeBmsLive:
    def __init__(self, inner: QkNormRope):
        self.inner = inner

    @cute.jit
    def __call__(self, q_raw: cute.Pointer, k_raw: cute.Pointer, v: cute.Pointer,
                 positions: cute.Pointer, cos: cute.Pointer, sin: cute.Pointer,
                 kv_slots: cute.Pointer, q: cute.Pointer, kv_dst: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self.inner._launch(
            q_raw, k_raw, v, positions, cos, sin, kv_slots, q, kv_dst, rows, stream,
            live_rows_ptr=live_rows_ptr, staging=staging, staging_slots=staging_slots,
            launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
            launch_rows_stride=launch_rows_stride,
        )


def _heads(heads):
    if heads not in (64, 128):
        raise ValueError("Muse query heads must be 128 (whole) or 64 (TP2)")
    return heads, heads // 8


def _muse_bms_scalar_validator(channels: int):
    min_slot_stride = KV_BMS_SEAL_ROWS * channels

    def _validate(vals) -> None:
        slot_stride, launch_stride = vals[-2], vals[-1]
        validate_staging_slot_stride(slot_stride, min_stride=min_slot_stride)
        validate_launch_rows_stride(launch_stride, min_channels=channels)

    return _validate


def compile_qk_norm_rope_aot(*, heads=128, kind="swa", kv_cache="bf16", live_rows: bool = False):
    """Compile Muse QK-norm (+RoPE for SWA) KV writer.

    For BMS full layers (``kv_cache in ("i4m", "i8:i4m")``), appends Option (a)
    ``BmsLaunchRows`` operands (``staging``, ``staging_slots``, ``launch_rows``) and scalars
    (``staging_slot_stride``, ``launch_rows_stride``). Precondition (I1): a single launch must
    never write two distinct 64-token pages to the same persistent ``staging_slot >= 0`` before
    sealing.
    """
    _validate_live_rows(live_rows)
    heads, kv_heads = _heads(heads)
    if kind not in ("swa", "full"):
        raise ValueError("Muse attention kind must be swa or full")
    from ._muse_attention import _record_bytes, _page_stride_bytes, _integer_geometry

    record = _record_bytes(kv_heads, kind, kv_cache)
    is_bms = kv_cache in GQA_BMS_FORMATS
    inner = QkNormRope(heads, kv_heads, kind == "swa", kv_cache)
    if is_bms:
        channels = inner.kv.bms_channels
        page_stride = _page_stride_bytes(kv_heads, kind, kv_cache)
        launch = _QkNormRopeBmsLive(inner) if live_rows else _QkNormRopeBms(inner)
        kv_dst_shape = f"[pages,{page_stride}]"
        bms_operands = (
            Operand("staging", torch.bfloat16, f"[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand(
                "launch_rows", torch.bfloat16, f"[rows,{channels}]", "out",
                note="per-launch BF16 BMS rows [rows, C] for prefill sealing; ignored when launch_rows_stride == 0",
            ),
        )
        scalars = (
            Scalar("rows"),
            Scalar(
                "staging_slot_stride",
                "int64",
                f"BF16 elements between staging slots (multiple of 8, >= {KV_BMS_SEAL_ROWS * channels} even when staging_slots are -1)",
            ),
            Scalar(
                "launch_rows_stride", "int64",
                f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {channels} on prefill)",
            ),
        )
        key = (heads, kind, kv_cache, "bms_sealkv_i4_v2_launch_rows") + (("live_rows",) if live_rows else ())
        validate_scalars = _muse_bms_scalar_validator(channels)
    else:
        launch = _QkNormRopeLive(inner) if live_rows else inner
        kv_dst_shape = f"[records,{record // 2 if kv_cache == 'bf16' else record}]"
        bms_operands = ()
        scalars = (Scalar("rows"),)
        key = (heads, kind, kv_cache) + (("live_rows",) if live_rows else ())
        validate_scalars = None
    return compile_program(launch,
        name="muse_qk_norm_rope_swa" if kind == "swa" else "muse_qk_norm_nope_full",
        operands=with_live_rows((
            Operand("q_raw", torch.bfloat16, f"[rows,{heads},64]"),
            Operand("k_raw", torch.bfloat16, f"[rows,{kv_heads},64]"),
            Operand("v", torch.bfloat16, f"[rows,{kv_heads},64]"),
            Operand("positions", torch.int64, "[rows]", align=8),
            Operand("cos", torch.bfloat16, "[P,32]"), Operand("sin", torch.bfloat16, "[P,32]"),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("q", torch.bfloat16, f"[rows,{heads},64]", "out"),
            Operand("kv_dst", torch.bfloat16 if kv_cache == "bf16" else torch.uint8,
                    kv_dst_shape, "inout"),
            *bms_operands), live_rows),
        scalars=scalars, key=key,
        geometry=dict(heads=heads, kv_heads=kv_heads, kind=kind, kv_cache=kv_cache, record_bytes=record,
                      **_integer_geometry(kv_heads, kind, kv_cache),
                      **({"live_rows": True} if live_rows else {})),
        **({"validate_scalars": validate_scalars} if validate_scalars is not None else {}))


def compile_muse_bms_seal_aot(
    *,
    heads: int = 128,
    kv_format: str = "i4m",
    from_launch_rows: bool = False,
    name: str | None = None,
):
    """Compile a Muse Spark BMS page sealer (``muse[2]_bms_seal[_from]_kv_{i4m,i8_i4m}``).

    Delegates directly to :mod:`b12x.integration.cuteafd.gqa_bms_seal` (and #403's shared
    ``_GqaBmsSealKernel``) for ``head_dim=64`` combined K+V pages. Rotated ``+RHT_128`` formats
    are refused (head_dim=64 is not a multiple of 128).
    """
    _, kv_heads = _heads(heads)
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not supported for Muse head_dim=64"
        )
    if kv_format not in GQA_BMS_FORMATS:
        raise ValueError(f"Muse BMS sealer requires one of {GQA_BMS_FORMATS}, got {kv_format!r}")
    prefix = "muse" if heads == 128 else "muse2"
    suffix = "_kv_" + kv_format.replace(":", "_")
    stem = f"{prefix}_bms_seal_from" if from_launch_rows else f"{prefix}_bms_seal"
    resolved_name = f"{stem}{suffix}" if name is None else name
    compiler = compile_gqa_bms_seal_from_launch_rows_aot if from_launch_rows else compile_gqa_bms_seal_aot
    return compiler(
        kv_heads=kv_heads,
        head_dim=64,
        kv_format=kv_format,
        name=resolved_name,
    )


def compile_muse_bms_seal_from_aot(
    *,
    heads: int = 128,
    kv_format: str = "i4m",
    name: str | None = None,
):
    """Compile the Muse Spark ``BmsLaunchRows`` prefill sealer (``muse[2]_bms_seal_from_kv_*``)."""
    return compile_muse_bms_seal_aot(
        heads=heads, kv_format=kv_format, from_launch_rows=True, name=name
    )


def muse_bms_seal_programs(*, heads: int = 128) -> dict:
    """Opt-in Muse Spark BMS seal program builders keyed by canonical export name."""
    from functools import partial

    _heads(heads)
    prefix = "muse" if heads == 128 else "muse2"
    out = {}
    for kv_format in ("i4m", "i8:i4m"):
        suffix = "_kv_" + kv_format.replace(":", "_")
        out[f"{prefix}_bms_seal{suffix}"] = partial(
            compile_muse_bms_seal_aot, heads=heads, kv_format=kv_format, from_launch_rows=False
        )
        out[f"{prefix}_bms_seal_from{suffix}"] = partial(
            compile_muse_bms_seal_aot, heads=heads, kv_format=kv_format, from_launch_rows=True
        )
    return out


class AttentionOutput:
    def __init__(self, heads):
        self.norm = HeadNorm(heads, gate=True)

    @cute.jit
    def _launch(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        self.norm._launch(attn, attn, attn, attn, gate, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(attn, gate, out, rows, stream)


class _AttentionOutputLive:
    def __init__(self, inner: AttentionOutput):
        self.inner = inner

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(attn, gate, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_attention_output_aot(*, heads=128, live_rows: bool = False):
    _validate_live_rows(live_rows)
    heads, _ = _heads(heads)
    inner = AttentionOutput(heads)
    launch = _AttentionOutputLive(inner) if live_rows else inner
    return compile_program(launch, name="muse_attention_output", operands=with_live_rows((
        Operand("attn", torch.bfloat16, f"[rows,{heads},64]"),
        Operand("gate", torch.bfloat16, f"[rows,{heads * 64}]"),
        Operand("out", torch.bfloat16, f"[rows,{heads * 64}]", "out")), live_rows),
        scalars=(Scalar("rows"),), key=(heads,) + (("live_rows",) if live_rows else ()),
        geometry=dict(heads=heads, head_dim=64, eps=1e-5, **({"live_rows": True} if live_rows else {})))
