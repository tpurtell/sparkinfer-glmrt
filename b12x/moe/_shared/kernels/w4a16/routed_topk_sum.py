"""One-warp-per-unit PDL top-k sum for FITQ A16 and V4.1 MUL1.

Eliminates SMEM round-trip and 7/8 idle-warp barrier overhead in SM121's
8-warp ``kernel_pdl_full_rot`` by running one warp per ``(token, H128 block)``
unit with:
- Preloaded ``svh`` scales before ``griddepcontrol_wait()`` (PDL overlap).
- 4-route double-buffered ``evict_first`` ``ld.global.nc.v2.u32`` of ``fc2``.
- Branchless FMA H128 in exact ``r = 0..topk-1`` FP32 accumulation order
  (100% bitwise identical to ``W4A16TopKSumKernel`` and the ``#619`` oracle).
- Vectorized 64-bit BF16 / 128-bit FP32 ``evict_first`` output stores with
  full ``Int64`` pool-scaled offset arithmetic.
- 1-warp CTAs for small grids (``total <= 256``) and 4-warp CTAs for large
  grids, with zero live request dimensions in the compile/cache key.
"""

from __future__ import annotations

from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cutlass_dsl import Int32, Int64, Uint32
from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    st_global_v2_u32_l2hint,
)
from b12x._lib.live_rows import load_live_rows
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr

from .fitq_ws_a8 import _st_global_v4_f32_l2hint
from .fitq_ws_fc2_arrive import _discard_l2_line_pred
from .kernel import (
    W4A16TopKSumCompileResult,
    W4A16TopKSumKernel,
    _covering_count,
    _lane_bit_sign_f32,
    _ld_global_nc_i32_pred,
    _ld_global_nc_v2_u32_evict_first_pred_barrier,
    _ld_global_nc_v2_u32_pred,
    _pack_f32x2_to_bf16x2_exact,
    _vote_ballot_u32,
)

_ROUTED_TOPK_SUM_CACHE: dict[tuple[object, ...], W4A16TopKSumCompileResult] = {}


class W4A16RoutedTopKSumKernel(W4A16TopKSumKernel):
    """SM121 routed 1-warp-per-unit zero-SMEM PDL top-k sum kernel."""

    ROUTED_TOPK_VERSION = 1

    def __init__(
        self,
        *,
        topk: int,
        hidden_size: int,
        full_rotation_output_dtype: str = "bf16",
        num_experts: int = 0,
        route_num_experts: int = 0,
        use_expert_map: bool = True,
        broadcast_svh: bool = False,
        in_kernel_finalize: bool = False,
        live_rows: bool = False,
        discard_fc2: bool = False,
    ):
        super().__init__(
            topk=topk,
            hidden_size=hidden_size,
            element_dtype="fp16",
            full_rotation=True,
            full_rotation_output_dtype=full_rotation_output_dtype,
            coupled_hadamard=False,
            num_experts=num_experts,
            route_num_experts=route_num_experts,
            use_expert_map=use_expert_map,
            broadcast_svh=broadcast_svh,
            float32_output=False,
            reply_format=0,
            row_addresses=False,
            sm120_pdl=False,
            sm120_pdl_shfl=False,
            sm121_pdl_full_rot=False,
            live_rows=live_rows,
        )
        self.routed_warps_per_cta = 4
        self.routed_cta_threads = self.routed_warps_per_cta * 32
        self.routed_1warp_max_units = 256
        self.in_kernel_finalize = bool(in_kernel_finalize)
        self.discard_fc2 = bool(discard_fc2)

    @cute.jit
    def __call__(
        self,
        fc2_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        route_expert_ids_ptr: cute.Pointer,
        expert_map_ptr: cute.Pointer,
        svh_ptr: cute.Pointer,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(self.in_kernel_finalize):
            return
        fc2_flat = cute.make_tensor(
            fc2_ptr,
            layout=cute.make_layout(
                (Int64(active_m) * Int64(self.topk * self.hidden_size),), stride=(1,)
            ),
        )
        output_flat = cute.make_tensor(
            output_ptr,
            layout=cute.make_layout(
                (Int64(active_m) * Int64(self.hidden_size),), stride=(1,)
            ),
        )
        topk_weights_flat = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        route_expert_ids_flat = cute.make_tensor(
            route_expert_ids_ptr,
            layout=cute.make_layout((Int64(active_m) * Int64(self.topk),), stride=(1,)),
        )
        expert_map_flat = cute.make_tensor(
            expert_map_ptr,
            layout=cute.make_layout(
                (Int64(route_num_experts) + Int64(1),), stride=(1,)
            ),
        )
        svh_rows = Int64(1) if cutlass.const_expr(self.broadcast_svh) else Int64(weight_num_experts)
        svh_flat = cute.make_tensor(
            svh_ptr,
            layout=cute.make_layout((svh_rows * Int64(self.hidden_size),), stride=(1,)),
        )
        total = active_m * Int32(self.hidden_size // 128)
        if total <= Int32(self.routed_1warp_max_units):
            self.kernel_1warp(
                fc2_flat,
                output_flat,
                topk_weights_flat,
                route_expert_ids_flat,
                expert_map_flat,
                svh_flat,
                weight_num_experts,
                route_num_experts,
                active_m,
                live_rows_ptr,
            ).launch(
                grid=(total, 1, 1),
                block=[32, 1, 1],
                use_pdl=True,
                stream=stream,
            )
        else:
            grid = (_covering_count(total, self.routed_warps_per_cta), 1, 1)
            self.kernel_4warp(
                fc2_flat,
                output_flat,
                topk_weights_flat,
                route_expert_ids_flat,
                expert_map_flat,
                svh_flat,
                weight_num_experts,
                route_num_experts,
                active_m,
                live_rows_ptr,
            ).launch(
                grid=grid,
                block=[self.routed_cta_threads, 1, 1],
                use_pdl=True,
                stream=stream,
            )

    @cute.jit
    def _run_routed_topk_sum(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        active_m: Int32,
        tid: Int32,
        cta: Int32,
        warps_per_cta: cutlass.Constexpr[int],
    ):
        lane = tid & Int32(31)
        warp = Int32(0) if cutlass.const_expr(warps_per_cta == 1) else (tid >> Int32(5))
        unit = cta if cutlass.const_expr(warps_per_cta == 1) else (cta * Int32(warps_per_cta) + warp)
        nblk = Int32(self.hidden_size // 128)
        total_units = active_m * nblk
        fc2_policy = create_l2_evict_first_policy()

        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        in_bounds = (unit < total_units).to(Int32)
        token = Int32(0)
        col0 = Int32(0)
        my_valid = Int32(0)
        my_expert = Int32(0)
        my_weight = cutlass.Float32(0.0)
        if in_bounds != Int32(0):
            token = unit // nblk
            blk = unit - token * nblk
            col0 = blk * Int32(128) + lane * Int32(4)
            if lane < Int32(self.topk):
                row_l = Int64(token) * Int64(self.topk) + Int64(lane)
                raw_expert = route_expert_ids_flat[row_l].to(Int32)
                ex = raw_expert
                if cutlass.const_expr(self.use_expert_map):
                    in_map = (raw_expert >= Int32(0) and raw_expert < route_num_experts).to(Int32)
                    safe_raw = cutlass.select_(in_map != Int32(0), raw_expert, Int32(0))
                    ex = _ld_global_nc_i32_pred(
                        get_ptr_as_int64(expert_map_flat, Int64(safe_raw)),
                        in_map,
                    )
                    if in_map == Int32(0):
                        ex = Int32(-1)
                if ex >= Int32(0) and ex < weight_num_experts:
                    my_valid = Int32(1)
                    my_expert = ex
                    my_weight = topk_weights_flat[row_l].to(cutlass.Float32)

        valid_mask = _vote_ballot_u32(my_valid)
        preload_n = min(self.topk, 10)
        sp01_pre = []
        sp23_pre = []
        for r in cutlass.range_constexpr(preload_n):
            v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
            if cutlass.const_expr(self.broadcast_svh):
                s_r = Int64(col0)
            else:
                ex_r = cute.arch.shuffle_sync(my_expert, Int32(r))
                s_r = Int64(ex_r) * Int64(self.hidden_size) + Int64(col0)
            sp01_r, sp23_r = _ld_global_nc_v2_u32_pred(
                get_ptr_as_int64(svh_flat, s_r), v_r
            )
            sp01_pre.append(sp01_r)
            sp23_pre.append(sp23_r)

        cute.arch.griddepcontrol_wait()

        if in_bounds != Int32(0):
            acc0 = cutlass.Float32(0.0)
            acc1 = cutlass.Float32(0.0)
            acc2 = cutlass.Float32(0.0)
            acc3 = cutlass.Float32(0.0)
            base_row0 = Int64(token) * Int64(self.topk * self.hidden_size) + Int64(col0)
            groups = [(start, min(start + 4, self.topk)) for start in range(0, self.topk, 4)]

            def _fetch_fc2_group(start_r: int, stop_r: int):
                p01_q = []
                p23_q = []
                for r in cutlass.range_constexpr(start_r, stop_r):
                    v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                    row_r = base_row0 + Int64(r * self.hidden_size)
                    p01_r, p23_r = _ld_global_nc_v2_u32_evict_first_pred_barrier(
                        get_ptr_as_int64(fc2_flat, row_r), v_r, fc2_policy
                    )
                    p01_q.append(p01_r)
                    p23_q.append(p23_r)
                return p01_q, p23_q

            p01_cur, p23_cur = _fetch_fc2_group(groups[0][0], groups[0][1])
            for g_idx in cutlass.range_constexpr(len(groups)):
                g_start, g_stop = groups[g_idx]
                sp01_tail = []
                sp23_tail = []
                for r in cutlass.range_constexpr(g_start, g_stop):
                    if cutlass.const_expr(r < preload_n):
                        sp01_tail.append(sp01_pre[r])
                        sp23_tail.append(sp23_pre[r])
                    else:
                        v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                        if cutlass.const_expr(self.broadcast_svh):
                            s_r = Int64(col0)
                        else:
                            ex_r = cute.arch.shuffle_sync(my_expert, Int32(r))
                            s_r = Int64(ex_r) * Int64(self.hidden_size) + Int64(col0)
                        sp01_r, sp23_r = _ld_global_nc_v2_u32_pred(
                            get_ptr_as_int64(svh_flat, s_r), v_r
                        )
                        sp01_tail.append(sp01_r)
                        sp23_tail.append(sp23_r)
                if cutlass.const_expr(g_idx + 1 < len(groups)):
                    p01_nxt, p23_nxt = _fetch_fc2_group(
                        groups[g_idx + 1][0], groups[g_idx + 1][1]
                    )
                for k in cutlass.range_constexpr(g_stop - g_start):
                    w_r = cute.arch.shuffle_sync(my_weight, Int32(g_start + k))
                    acc0, acc1, acc2, acc3 = self._accum_route_quad(
                        acc0, acc1, acc2, acc3,
                        p01_cur[k], p23_cur[k],
                        sp01_tail[k], sp23_tail[k],
                        w_r, sg0, sg1, sg2, sg3, sg4,
                    )
                if cutlass.const_expr(g_idx + 1 < len(groups)):
                    p01_cur = p01_nxt
                    p23_cur = p23_nxt

            if cutlass.const_expr(self.discard_fc2):
                fc2_aligned = (
                    (get_ptr_as_int64(fc2_flat, Int64(0)) & Int64(127)) == Int64(0)
                ).to(Int32)
                blk_d = unit - token * nblk
                for i in cutlass.range_constexpr((2 * self.topk + 31) // 32):
                    li = lane + Int32(32 * i)
                    r_d = li >> Int32(1)
                    v_d = Int32(0)
                    if li < Int32(2 * self.topk):
                        v_d = Int32((valid_mask >> Uint32(r_d)) & Uint32(1)) & fc2_aligned
                    line = (
                        (Int64(token) * Int64(self.topk) + Int64(r_d)) * Int64(self.hidden_size)
                        + Int64(blk_d * Int32(128))
                        + Int64((li & Int32(1)) * Int32(64))
                    )
                    _discard_l2_line_pred(get_ptr_as_int64(fc2_flat, line), v_d)

            out_base = Int64(token) * Int64(self.hidden_size) + Int64(col0)
            if cutlass.const_expr(self.full_rotation_output_bf16):
                st_global_v2_u32_l2hint(
                    get_ptr_as_int64(output_flat, out_base),
                    _pack_f32x2_to_bf16x2_exact(acc0, acc1),
                    _pack_f32x2_to_bf16x2_exact(acc2, acc3),
                    fc2_policy,
                )
            else:
                _st_global_v4_f32_l2hint(
                    get_ptr_as_int64(output_flat, out_base),
                    acc0, acc1, acc2, acc3,
                    fc2_policy,
                )

    @cute.kernel
    def kernel_1warp(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        eff_m = load_live_rows(active_m, live_rows_ptr)
        self._run_routed_topk_sum(
            fc2_flat, output_flat, topk_weights_flat, route_expert_ids_flat,
            expert_map_flat, svh_flat, weight_num_experts, route_num_experts,
            eff_m, Int32(tidx), Int32(bidx), 1,
        )

    @cute.kernel
    def kernel_4warp(
        self,
        fc2_flat: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        route_expert_ids_flat: cute.Tensor,
        expert_map_flat: cute.Tensor,
        svh_flat: cute.Tensor,
        weight_num_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        eff_m = load_live_rows(active_m, live_rows_ptr)
        self._run_routed_topk_sum(
            fc2_flat, output_flat, topk_weights_flat, route_expert_ids_flat,
            expert_map_flat, svh_flat, weight_num_experts, route_num_experts,
            eff_m, Int32(tidx), Int32(bidx), self.routed_warps_per_cta,
        )


def compile_routed_topk_sum(
    *,
    topk: int,
    hidden_size: int,
    num_experts: int,
    route_num_experts: int,
    route_ids_dtype: torch.dtype = torch.int32,
    use_expert_map: bool = True,
    full_rotation_output_dtype: str = "bf16",
    broadcast_svh: bool = False,
    in_kernel_finalize: bool = False,
    live_rows: bool = False,
    discard_fc2: bool = False,
) -> W4A16TopKSumCompileResult:
    if route_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k route expert ids must be int32 or int64")
    if full_rotation_output_dtype not in ("bf16", "fp32"):
        raise ValueError("full_rotation_output_dtype must be 'fp32' or 'bf16'")
    from .fitq_ws_a8 import _resolve_target_cc as _routed_topk_target_cc

    cache_key: tuple[object, ...] = (
        "routed_topk_sum_sm121",
        W4A16RoutedTopKSumKernel.ROUTED_TOPK_VERSION,
        int(topk),
        int(hidden_size),
        str(full_rotation_output_dtype),
        str(route_ids_dtype),
        bool(use_expert_map),
        bool(broadcast_svh),
        bool(in_kernel_finalize),
    )
    if live_rows:
        cache_key = (*cache_key, "live_rows", True)
    if discard_fc2:
        cache_key = (*cache_key, "discard_fc2", True)
    mem_key = (_routed_topk_target_cc(), cache_key)
    cached = _ROUTED_TOPK_SUM_CACHE.get(mem_key)
    if cached is not None:
        return attach_programs(
            replace(
                cached,
                num_experts=int(num_experts),
                route_num_experts=int(route_num_experts),
            ),
            cached,
        )
    kernel = W4A16RoutedTopKSumKernel(
        topk=topk,
        hidden_size=hidden_size,
        full_rotation_output_dtype=full_rotation_output_dtype,
        num_experts=num_experts,
        route_num_experts=route_num_experts,
        use_expert_map=use_expert_map,
        broadcast_svh=broadcast_svh,
        in_kernel_finalize=in_kernel_finalize,
        live_rows=live_rows,
        discard_fc2=discard_fc2,
    )
    route_cutlass_dtype = cutlass.Int32 if route_ids_dtype == torch.int32 else cutlass.Int64
    route_ids_align = 4 if route_ids_dtype == torch.int32 else 8
    out_dtype = cutlass.BFloat16 if full_rotation_output_dtype == "bf16" else cutlass.Float32
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=cache_key)
    compile_args = (
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(out_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(route_cutlass_dtype, route_ids_align, cute.AddressSpace.gmem, assumed_align=route_ids_align),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Float16, 16, cute.AddressSpace.gmem, assumed_align=16),
        Int32(num_experts),
        Int32(route_num_experts),
        1,
        current_cuda_stream(),
    )
    if live_rows:
        compile_args = (
            *compile_args,
            make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        )
    compiled = b12x_compile(
        kernel,
        *compile_args,
        compile_spec=KernelCompileSpec.from_key("moe.w4a16.routed_topk_sum", 1, cache_key),
    )
    result = W4A16TopKSumCompileResult(
        compiled=compiled,
        m=0,
        topk=int(topk),
        hidden_size=int(hidden_size),
        full_rotation=True,
        coupled_hadamard=False,
        num_experts=int(num_experts),
        route_num_experts=int(route_num_experts),
        route_ids_dtype=route_ids_dtype,
        use_expert_map=bool(use_expert_map),
        full_rotation_output_dtype=str(full_rotation_output_dtype),
        broadcast_svh=bool(broadcast_svh),
        reply_format=0,
        live_rows=bool(live_rows),
    )
    attach_programs(result, compiled)
    _ROUTED_TOPK_SUM_CACHE[mem_key] = result
    return result
