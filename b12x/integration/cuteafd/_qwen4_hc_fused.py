"""All-TMA + PDL fused Hyper-Connection kernels for Qwen4 / Qwen4-MoE.

Accelerates the HC site pipeline across all row widths (decode, verify, and
prefill, ``Q = 1..4096``) while preserving 100% bit-for-bit equivalence to the
unfused TMA + ``Qwen4HcNorm`` / ``Qwen4HcMix`` reference path:

1. ``Qwen4HcNormFast`` (``use_pdl=True``):
   Stream-parallel ``[post] + hc_norm`` with ``grid = (streams, rows, 1)`` —
   1 CTA barrier per stream instead of 4 sequential barriers, static weight
   preload ahead of ``griddepcontrol_wait()``, and early PDL handoff.

2. ``Qwen4TmaHcUpMix`` / ``Qwen4RowTiledTmaHcUpMix`` (``use_pdl=True``):
   Warp-specialized TMA ``w_up [4H, R]`` GEMM with fused ``Qwen4HcMix``
   epilogue:
   - 4 compute warps (``warp_idx = stream s``) + 1 TMA producer warp (160
     threads), ``tile_n_h = 16`` hidden columns per CTA across all 4 streams
     (64 weight rows/CTA -> ``H // 16`` CTAs: 128 on Qwen4-MoE, 160 on
     Flash Next), row-tiled ``tile_m in (16, 32, 64)``.
   - Prefetches static ``w_up`` TMA tiles ahead of ``griddepcontrol_wait()``
     while ``FoldHcGate`` / ``Qwen4HcGate`` finishes writing ``a``.
   - Eliminates the global ``u [rows, 4H]`` intermediate buffer and the
     separate ``Qwen4HcMix`` launch (-1 launch per HC site, -81 launches/step).
   - Preserves exact K16 ``MmaF16BF16Op(BF16, F32, (16, 8, 16))`` accumulation
     order and left-to-right 4-stream ``HcMix`` reduction, guaranteeing strict
     ``spec == decode`` bitwise invariance across all row counts and between
     exact-row and ``live_rows_ptr`` CUDA-graph twins.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as cutlass_utils
import cutlass.utils.hopper_helpers as sm90_utils_basic
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.utils import LayoutEnum

from b12x._lib.intrinsics import (
    ld_global_nc_u32,
    pack_f32x2_to_bfloat2,
    st_global_v4_u32,
)
from b12x._lib.live_rows import exit_thread, load_live_rows
from b12x.gemm.bf16_gemv._prefill import (
    _assume_tma_source_aligned,
    _warp_gemm_direct,
    _warp_gemm_direct_live,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._glm_kernels import _block_sum, _reduction_storage, _rsqrt
from ._qwen4_kernels import VEC, _bf16, _load8, _row_scalars, _row_threads, _sigmoid, _silu, _store8


class Qwen4HcNormFast:
    """Stream-parallel ``[post] + hc_norm`` with PDL (``grid = (streams, rows, 1)``)."""

    def __init__(
        self,
        hidden: int,
        streams: int,
        eps: float,
        post: bool,
        *,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.streams = int(streams)
        self.eps = float(eps)
        self.post = bool(post)
        self.threads = _row_threads(self.hidden)
        self.warps = self.threads // 32
        self.use_pdl = bool(use_pdl)

    def key(self) -> tuple:
        return ("hc_norm_fast_v7", self.hidden, self.streams, self.eps, self.post, self.use_pdl)

    @cute.jit
    def _launch(
        self,
        delta: cute.Pointer,
        residual: cute.Pointer,
        inject: cute.Pointer,
        weight: cute.Pointer,
        residual_out: cute.Pointer,
        normed: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            grid = (self.streams, rows, 1)
            if const_expr(live_rows_ptr is None):
                self.kernel(delta, residual, inject, weight, residual_out, normed).launch(
                    grid=grid, block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream
                )
            else:
                self.kernel(delta, residual, inject, weight, residual_out, normed, rows, live_rows_ptr).launch(
                    grid=grid, block=(self.threads, 1, 1), use_pdl=self.use_pdl, stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        delta: cute.Pointer,
        residual: cute.Pointer,
        inject: cute.Pointer,
        weight: cute.Pointer,
        residual_out: cute.Pointer,
        normed: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        h, n = self.hidden, self.streams
        s = Int64(cute.arch.block_idx()[0])
        row = Int64(cute.arch.block_idx()[1])
        tidx = Int64(cute.arch.thread_idx()[0])

        # Prefetch static norm weight ahead of PDL wait.
        wv = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), Float32)
        _load8(Int64(weight.toint()) + s * Int64(h * 2) + tidx * Int64(16), wv, 0)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                exit_thread()

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))

        s_off = (row * Int64(n) + s) * Int64(h * 2) + tidx * Int64(16)
        values = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), Float32)
        _load8(Int64(residual.toint()) + s_off, values, 0)

        if const_expr(self.post):
            d = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), Float32)
            _load8(Int64(delta.toint()) + row * Int64(h * 2) + tidx * Int64(16), d, 0)
            inj = _row_scalars(inject, row, n)
            w = Float32(inj[Int32(s)])
            for k in cutlass.range_constexpr(VEC):
                values[k] = _bf16(values[k] + _bf16(d[k] * w))
            _store8(Int64(residual_out.toint()) + s_off, values, 0)

        square = Float32(0.0)
        for k in cutlass.range_constexpr(VEC):
            square = square + values[k] * values[k]
        total = _block_sum(square, sums, Int32(0), self.warps)
        inv = _rsqrt(total / Float32(h) + Float32(self.eps))

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        for k in cutlass.range_constexpr(VEC):
            values[k] = values[k] * inv * (Float32(1.0) + wv[k])
        _store8(Int64(normed.toint()) + s_off, values, 0)


class Qwen4TmaHcUpMix:
    """Warp-specialized TMA ``w_up [4H, R]`` GEMM with fused ``Qwen4HcMix`` epilogue and PDL."""

    num_compute_warps = 4
    producer_warp = 4
    num_threads = 160
    buffer_align_bytes = 1024

    def __init__(
        self,
        hidden: int,
        streams: int,
        lowrank: int,
        *,
        tile_m: int = 16,
        tile_n_h: int = 16,
        tile_k: int = 64,
        num_stages: int = 4,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.streams = int(streams)
        self.lowrank = int(lowrank)
        self.tile_m = int(tile_m)
        self.tile_n_h = int(tile_n_h)
        self.tile_k = int(tile_k)
        self.num_stages = int(num_stages)
        self.use_pdl = bool(use_pdl)
        if self.streams != self.num_compute_warps:
            raise ValueError(f"expected streams == {self.num_compute_warps}, got {self.streams}")
        if self.tile_n_h not in (8, 16):
            raise ValueError(f"tile_n_h must be 8 or 16, got {self.tile_n_h}")
        if self.hidden % self.tile_n_h:
            raise ValueError(f"hidden {self.hidden} must divide by tile_n_h {self.tile_n_h}")
        if self.lowrank % self.tile_k:
            raise ValueError(f"lowrank {self.lowrank} must divide by tile_k {self.tile_k}")
        if self.tile_m not in (16, 32, 64):
            raise ValueError(f"tile_m must be 16, 32, or 64, got {self.tile_m}")
        self.h_tiles = self.hidden // self.tile_n_h
        self.k_tiles = self.lowrank // self.tile_k
        self.vec8_per_row = self.tile_n_h // 8

    def key(self) -> tuple:
        return (
            "tma_hc_up_mix_v8",
            self.hidden,
            self.streams,
            self.lowrank,
            self.tile_m,
            self.tile_n_h,
            self.tile_k,
            self.num_stages,
            self.use_pdl,
        )

    def _get_tiled_mma(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (1, 1, 1),
            permutation_mnk=(self.tile_m, self.tile_n_h, 16),
        )

    def _get_smem_layouts(self) -> tuple[cute.ComposedLayout, cute.ComposedLayout]:
        layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                self.tile_k,
            ),
            BFloat16,
        )
        sA_layout = cute.tile_to_shape(
            layout_atom,
            (self.tile_m, self.tile_k, self.num_stages),
            order=(0, 1, 2),
        )
        sB_layout = cute.tile_to_shape(
            layout_atom,
            (self.tile_n_h, self.tile_k, self.streams * self.num_stages),
            order=(0, 1, 2),
        )
        return sA_layout, sB_layout

    def _get_shared_storage_cls(
        self,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
    ):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "mbar_ptr": cute.struct.MemRange[Int64, self.num_stages * 2],
            "sA": cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)],
                self.buffer_align_bytes,
            ],
            "sB": cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)],
                self.buffer_align_bytes,
            ],
            "mix_smem": cute.struct.Align[
                cute.struct.MemRange[Float32, self.streams * self.tile_m * self.tile_n_h],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def _launch(
        self,
        a: cute.Pointer,
        w_up: cute.Pointer,
        normed: cute.Pointer,
        y: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        a_t = _assume_tma_source_aligned(
            cute.make_tensor(a, cute.make_layout((rows, self.lowrank), stride=(self.lowrank, 1)))
        )
        w_t = _assume_tma_source_aligned(
            cute.make_tensor(
                w_up,
                cute.make_layout((self.streams * self.hidden, self.lowrank), stride=(self.lowrank, 1)),
            )
        )
        sA_layout, sB_layout = self._get_smem_layouts()
        tiled_mma = self._get_tiled_mma()
        SharedStorage = self._get_shared_storage_cls(sA_layout, sB_layout)
        sA_tma_layout = cute.slice_(sA_layout, (None, None, 0))
        sB_tma_layout = cute.slice_(sB_layout, (None, None, 0))
        tma_atom_A, tma_tensor_A = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            a_t,
            sA_tma_layout,
            (self.tile_m, self.tile_k),
            num_multicast=1,
        )
        tma_atom_B, tma_tensor_B = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w_t,
            sB_tma_layout,
            (self.tile_n_h, self.tile_k),
            num_multicast=1,
        )
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        if const_expr(live_rows_ptr is None):
            self.kernel(
                tma_tensor_A,
                tma_tensor_B,
                normed,
                y,
                tma_atom_A,
                tma_atom_B,
                sA_layout,
                sB_layout,
                tiled_mma,
                SharedStorage,
                rows,
                None,
            ).launch(
                grid=(grid_m, self.h_tiles, 1),
                block=[self.num_threads, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.use_pdl,
            )
        else:
            self.kernel(
                tma_tensor_A,
                tma_tensor_B,
                normed,
                y,
                tma_atom_A,
                tma_atom_B,
                sA_layout,
                sB_layout,
                tiled_mma,
                SharedStorage,
                rows,
                live_rows_ptr,
            ).launch(
                grid=(grid_m, self.h_tiles, 1),
                block=[self.num_threads, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _produce_loop(
        self,
        load_pipeline,
        tma_atom_A: cute.CopyAtom,
        tma_atom_B: cute.CopyAtom,
        tAgA,
        tAsA,
        tBgB,
        tBsB,
        m_tile: Int32,
        h_tile: Int32,
    ):
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.num_stages,
        )
        for k_tile in cutlass.range_constexpr(self.k_tiles):
            load_pipeline.producer_acquire(producer_state)
            bar_ptr = load_pipeline.producer_get_barrier(producer_state)
            cute.copy(
                tma_atom_A,
                tAgA[(None, m_tile, Int32(k_tile))],
                tAsA[(None, producer_state.index)],
                tma_bar_ptr=bar_ptr,
            )
            b_base = producer_state.index * Int32(self.streams)
            for s in cutlass.range_constexpr(self.streams):
                cute.copy(
                    tma_atom_B,
                    tBgB[(None, Int32(s * self.h_tiles) + h_tile, Int32(k_tile))],
                    tBsB[(None, b_base + Int32(s))],
                    tma_bar_ptr=bar_ptr,
                )
            load_pipeline.producer_commit(producer_state)
            producer_state.advance()
        load_pipeline.producer_tail(producer_state)

    @cute.jit
    def _produce_pdl_prefetch(
        self,
        load_pipeline,
        tma_atom_A: cute.CopyAtom,
        tma_atom_B: cute.CopyAtom,
        tAgA,
        tAsA,
        tBgB,
        tBsB,
        m_tile: Int32,
        h_tile: Int32,
    ):
        # Prefetch up to 2 static w_up TMA tiles ahead of griddepcontrol_wait();
        # issue dynamic activation A TMA tiles strictly after griddepcontrol_wait().
        pre_b = min(2, self.num_stages, self.k_tiles)
        b_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.num_stages,
        )
        for p in cutlass.range_constexpr(pre_b):
            load_pipeline.producer_acquire(b_state)
            bar_ptr = load_pipeline.producer_get_barrier(b_state)
            b_base = b_state.index * Int32(self.streams)
            for s in cutlass.range_constexpr(self.streams):
                cute.copy(
                    tma_atom_B,
                    tBgB[(None, Int32(s * self.h_tiles) + h_tile, Int32(p))],
                    tBsB[(None, b_base + Int32(s))],
                    tma_bar_ptr=bar_ptr,
                )
            b_state.advance()
        cute.arch.griddepcontrol_wait()
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.num_stages,
        )
        for p in cutlass.range_constexpr(pre_b):
            cute.copy(
                tma_atom_A,
                tAgA[(None, m_tile, Int32(p))],
                tAsA[(None, producer_state.index)],
                tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
            )
            load_pipeline.producer_commit(producer_state)
            producer_state.advance()
        if const_expr(self.k_tiles > pre_b):
            for k_tile in cutlass.range_constexpr(pre_b, self.k_tiles):
                load_pipeline.producer_acquire(producer_state)
                bar_ptr = load_pipeline.producer_get_barrier(producer_state)
                cute.copy(
                    tma_atom_A,
                    tAgA[(None, m_tile, Int32(k_tile))],
                    tAsA[(None, producer_state.index)],
                    tma_bar_ptr=bar_ptr,
                )
                b_base = producer_state.index * Int32(self.streams)
                for s in cutlass.range_constexpr(self.streams):
                    cute.copy(
                        tma_atom_B,
                        tBgB[(None, Int32(s * self.h_tiles) + h_tile, Int32(k_tile))],
                        tBsB[(None, b_base + Int32(s))],
                        tma_bar_ptr=bar_ptr,
                    )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
        load_pipeline.producer_tail(producer_state)

    @cute.kernel
    def kernel(
        self,
        a_tensor: cute.Tensor,
        w_tensor: cute.Tensor,
        normed: cute.Pointer,
        y: cute.Pointer,
        tma_atom_A: cute.CopyAtom,
        tma_atom_B: cute.CopyAtom,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        num_tokens: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, h_tile, _ = cute.arch.block_idx()
        if const_expr(live_rows_ptr is not None):
            if m_tile > Int32(0):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                early_live = load_live_rows(num_tokens, live_rows_ptr)
                if m_tile * Int32(self.tile_m) >= early_live:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx & Int32(31)

        if warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_atom_A)
            cpasync.prefetch_descriptor(tma_atom_B)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        mix_smem = storage.mix_smem.get_tensor(
            cute.make_layout(
                (self.streams, self.tile_m, self.tile_n_h),
                stride=(self.tile_m * self.tile_n_h, self.tile_n_h, 1),
            )
        )

        tma_copy_bytes = (
            (self.tile_m + self.streams * self.tile_n_h)
            * self.tile_k
            * BFloat16.width
            // 8
        )
        load_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.num_compute_warps,
            ),
            tx_count=tma_copy_bytes,
            barrier_storage=storage.mbar_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()

        gA = cute.local_tile(a_tensor, (self.tile_m, self.tile_k), (None, None))
        gB = cute.local_tile(w_tensor, (self.tile_n_h, self.tile_k), (None, None))
        cta_layout = cute.make_layout(1)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_A,
            0,
            cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_B,
            0,
            cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )

        if warp_idx < Int32(self.num_compute_warps):
            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                self.num_stages,
            )
            thr_mma = tiled_mma.get_slice(lane)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = thr_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])
            acc_shape = thr_mma.partition_shape_C((self.tile_m, self.tile_n_h))
            acc = cute.make_rmem_tensor(acc_shape, Float32)
            acc.fill(0.0)
            smem_copy_atom_A = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                BFloat16,
            )
            smem_copy_atom_B = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2 if self.tile_n_h == 8 else 4),
                BFloat16,
            )
            smem_thr_copy_A = cute.make_tiled_copy_A(
                smem_copy_atom_A,
                tiled_mma,
            ).get_slice(lane)
            smem_thr_copy_B = cute.make_tiled_copy_B(
                smem_copy_atom_B,
                tiled_mma,
            ).get_slice(lane)
            tSsA = smem_thr_copy_A.partition_S(sA)
            tSsB = smem_thr_copy_B.partition_S(sB)

            if const_expr(live_rows_ptr is not None and self.tile_m > 16):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                store_rows = load_live_rows(num_tokens, live_rows_ptr)
                live_m = store_rows - m_tile * Int32(self.tile_m)
                if live_m >= Int32(self.tile_m):
                    for _k_tile in cutlass.range_constexpr(self.k_tiles):
                        load_pipeline.consumer_wait(consumer_state)
                        _warp_gemm_direct(
                            thr_mma,
                            acc,
                            tCrA,
                            tCrB,
                            tSsA[None, None, None, consumer_state.index],
                            tSsB[None, None, None, consumer_state.index * Int32(self.streams) + warp_idx],
                            smem_thr_copy_A,
                            smem_thr_copy_B,
                        )
                        cute.arch.fence_view_async_shared()
                        load_pipeline.consumer_release(consumer_state)
                        consumer_state.advance()
                else:
                    for _k_tile in cutlass.range_constexpr(self.k_tiles):
                        load_pipeline.consumer_wait(consumer_state)
                        if live_m > Int32(0):
                            _warp_gemm_direct_live(
                                thr_mma,
                                acc,
                                tCrA,
                                tCrB,
                                tSsA[None, None, None, consumer_state.index],
                                tSsB[None, None, None, consumer_state.index * Int32(self.streams) + warp_idx],
                                smem_thr_copy_A,
                                smem_thr_copy_B,
                                Int32(0),
                                Int32(16),
                                live_m,
                            )
                        cute.arch.fence_view_async_shared()
                        load_pipeline.consumer_release(consumer_state)
                        consumer_state.advance()
            else:
                for _k_tile in cutlass.range_constexpr(self.k_tiles):
                    load_pipeline.consumer_wait(consumer_state)
                    _warp_gemm_direct(
                        thr_mma,
                        acc,
                        tCrA,
                        tCrB,
                        tSsA[None, None, None, consumer_state.index],
                        tSsB[None, None, None, consumer_state.index * Int32(self.streams) + warp_idx],
                        smem_thr_copy_A,
                        smem_thr_copy_B,
                    )
                    cute.arch.fence_view_async_shared()
                    load_pipeline.consumer_release(consumer_state)
                    consumer_state.advance()

                if const_expr(self.use_pdl):
                    # 0-cycle wait (producer already passed PDL wait) guaranteeing
                    # visibility before reading normed / live_rows_ptr in epilogue.
                    cute.arch.griddepcontrol_wait()

                store_rows = num_tokens
                if const_expr(live_rows_ptr is not None):
                    store_rows = load_live_rows(num_tokens, live_rows_ptr)

            coordinates = thr_mma.partition_C(
                cute.make_identity_tensor((self.tile_m, self.tile_n_h))
            )
            normed_base = Int64(normed.toint())
            h0 = Int64(h_tile) * Int64(self.tile_n_h)
            stream_off = Int64(warp_idx) * Int64(self.hidden)

            for pair in cutlass.range_constexpr(cute.size(acc) // 2):
                coord = coordinates[2 * pair]
                r_local = coord[0]
                c_local = coord[1]
                token = m_tile * Int32(self.tile_m) + r_local
                if token < store_rows:
                    n_addr = (
                        normed_base
                        + (
                            Int64(token) * Int64(self.streams * self.hidden)
                            + stream_off
                            + h0
                            + Int64(c_local)
                        )
                        * Int64(2)
                    )
                    nw = ld_global_nc_u32(n_addr)
                    u0 = _bf16(acc[2 * pair])
                    u1 = _bf16(acc[2 * pair + 1])
                    mix_smem[warp_idx, r_local, c_local] = _bf16(_bf16(_sigmoid(u0)) * _bf16_lo(nw))
                    mix_smem[warp_idx, r_local, c_local + Int32(1)] = _bf16(_bf16(_sigmoid(u1)) * _bf16_hi(nw))

            # Synchronize the 4 stream compute warps before reducing across streams.
            cute.arch.barrier(barrier_id=1, number_of_threads=Int32(self.num_compute_warps * 32))

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            # Each row has tile_n_h in (8, 16) BF16 elements = vec8_per_row (1 or 2) x 16B stores.
            # tile_m * vec8_per_row <= 128 -> at most 1 store per compute thread!
            if tidx < Int32(self.tile_m * self.vec8_per_row):
                if const_expr(self.vec8_per_row == 1):
                    r_local = tidx
                    c_base = Int32(0)
                else:
                    r_local = tidx >> Int32(1)
                    c_base = (tidx & Int32(1)) << Int32(3)
                token = m_tile * Int32(self.tile_m) + r_local
                if token < store_rows:
                    inv_streams = Float32(1.0 / self.streams)
                    yv = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
                    for k in cutlass.range_constexpr(8):
                        c = c_base + Int32(k)
                        yv[k] = (
                            (
                                (mix_smem[0, r_local, c] + mix_smem[1, r_local, c])
                                + mix_smem[2, r_local, c]
                            )
                            + mix_smem[3, r_local, c]
                        ) * inv_streams
                    dst = (
                        Int64(y.toint())
                        + (Int64(token) * Int64(self.hidden) + h0 + Int64(c_base)) * Int64(2)
                    )
                    st_global_v4_u32(
                        dst,
                        pack_f32x2_to_bfloat2(yv[0], yv[1]),
                        pack_f32x2_to_bfloat2(yv[2], yv[3]),
                        pack_f32x2_to_bfloat2(yv[4], yv[5]),
                        pack_f32x2_to_bfloat2(yv[6], yv[7]),
                    )

        elif warp_idx == Int32(self.producer_warp):
            if const_expr(self.use_pdl):
                if const_expr(live_rows_ptr is None):
                    self._produce_pdl_prefetch(
                        load_pipeline, tma_atom_A, tma_atom_B,
                        tAgA, tAsA, tBgB, tBsB, m_tile, h_tile,
                    )
                else:
                    if m_tile == Int32(0):
                        self._produce_pdl_prefetch(
                            load_pipeline, tma_atom_A, tma_atom_B,
                            tAgA, tAsA, tBgB, tBsB, m_tile, h_tile,
                        )
                    else:
                        self._produce_loop(
                            load_pipeline, tma_atom_A, tma_atom_B,
                            tAgA, tAsA, tBgB, tBsB, m_tile, h_tile,
                        )
            else:
                self._produce_loop(
                    load_pipeline, tma_atom_A, tma_atom_B,
                    tAgA, tAsA, tBgB, tBsB, m_tile, h_tile,
                )


class Qwen4RowTiledTmaHcUpMix:
    """Row-tiled ``Qwen4TmaHcUpMix`` serving ``Q = 1..4096`` with one K16 MMA accumulation order."""

    def __init__(self, hidden: int, streams: int, lowrank: int, *, use_pdl: bool = True):
        self.hidden = int(hidden)
        self.streams = int(streams)
        self.lowrank = int(lowrank)
        self.use_pdl = bool(use_pdl)
        self.t16 = Qwen4TmaHcUpMix(
            self.hidden, self.streams, self.lowrank, tile_m=16, tile_n_h=16, tile_k=64, num_stages=4, use_pdl=self.use_pdl
        )
        self.t32 = Qwen4TmaHcUpMix(
            self.hidden, self.streams, self.lowrank, tile_m=32, tile_n_h=8, tile_k=64, num_stages=4, use_pdl=self.use_pdl
        )
        self.t64 = Qwen4TmaHcUpMix(
            self.hidden, self.streams, self.lowrank, tile_m=64, tile_n_h=16, tile_k=64, num_stages=4, use_pdl=self.use_pdl
        )

    def key(self) -> tuple:
        return ("row_tiled_tma_hc_up_mix_v9", self.t16.key(), self.t32.key(), self.t64.key())

    @cute.jit
    def _launch(
        self,
        a: cute.Pointer,
        w_up: cute.Pointer,
        normed: cute.Pointer,
        y: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if rows <= Int32(16):
                self.t16._launch(a, w_up, normed, y, rows, stream, live_rows_ptr=live_rows_ptr)
            elif rows <= Int32(32):
                self.t32._launch(a, w_up, normed, y, rows, stream, live_rows_ptr=live_rows_ptr)
            else:
                self.t64._launch(a, w_up, normed, y, rows, stream, live_rows_ptr=live_rows_ptr)



class Qwen4TmaHcFoldUpMix:
    """Zero-atomic fused ``FoldHcGate`` + TMA ``w_up [4H, R]`` GEMM + ``Qwen4HcMix`` for ``Q <= 16``.

    Eliminates both the separate ``FoldHcGate`` launch and the ``a [rows, R]``
    global roundtrip across all 81 HC sites (including ``hc_normed`` with
    ``0xFF``-poisoned scratch). Because there is no ``tma_atom_A``, the producer
    warp prefetches all ``w_up`` TMA stages immediately ahead of
    ``griddepcontrol_wait()`` while compute warps fold FP32 split-K partials in
    exact ``0..split_k-1`` order directly into swizzled ``sA`` (and CTA 0
    writes ``inject``). Bit-exact (0-bit diff) to ``FoldHcGate + Qwen4TmaHcUpMix``.
    """

    num_compute_warps = 4
    producer_warp = 4
    num_threads = 160
    tile_m = 16
    tile_n_h = 16
    tile_k = 64
    buffer_align_bytes = 1024

    def __init__(
        self,
        hidden: int,
        streams: int,
        lowrank: int,
        splits: int,
        *,
        inject: bool = True,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.streams = int(streams)
        self.lowrank = int(lowrank)
        self.splits = int(splits)
        self.inject = bool(inject)
        self.d_width = self.lowrank + (self.streams if self.inject else 0)
        self.use_pdl = bool(use_pdl)
        if self.streams != 4:
            raise ValueError("Qwen4TmaHcFoldUpMix expects streams == 4")
        if self.hidden % self.tile_n_h != 0:
            raise ValueError(f"hidden {self.hidden} must be divisible by {self.tile_n_h}")
        if self.lowrank % 128 != 0 or self.lowrank % self.tile_k != 0:
            raise ValueError(f"lowrank {self.lowrank} must be divisible by 128 and {self.tile_k}")
        self.h_tiles = self.hidden // self.tile_n_h
        self.k_tiles = self.lowrank // self.tile_k
        self.num_stages = self.k_tiles
        self.vec8_per_row = self.tile_n_h // 8

    def key(self) -> tuple:
        return (
            "tma_hc_fold_up_mix_v9",
            self.hidden,
            self.streams,
            self.lowrank,
            self.splits,
            self.inject,
            self.use_pdl,
        )

    @cute.jit
    def _launch(
        self,
        part: cute.Pointer,
        w_up: cute.Pointer,
        normed: cute.Pointer,
        y: cute.Pointer,
        inject_out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            w_tensor = _assume_tma_source_aligned(
                cute.make_tensor(
                    w_up,
                    cute.make_layout(
                        (self.streams * self.hidden, self.lowrank),
                        stride=(self.lowrank, 1),
                    ),
                )
            )
            smem_layout_atom = warpgroup.make_smem_layout_atom(
                sm90_utils_basic.get_smem_layout_atom(
                    LayoutEnum.ROW_MAJOR,
                    BFloat16,
                    self.tile_k,
                ),
                BFloat16,
            )
            sA_layout = cute.tile_to_shape(
                smem_layout_atom,
                (self.tile_m, self.tile_k, self.k_tiles),
                (0, 1, 2),
            )
            sB_layout = cute.tile_to_shape(
                smem_layout_atom,
                (self.tile_n_h, self.tile_k, self.num_stages * self.streams),
                (0, 1, 2),
            )
            sB_tma_layout = cute.select(sB_layout, mode=[0, 1])
            tma_atom_B, tma_tensor_B = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                w_tensor,
                sB_tma_layout,
                (self.tile_n_h, self.tile_k),
            )
            mma_op = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
            tiled_mma = cute.make_tiled_mma(
                mma_op,
                cute.make_layout((1, 1, 1)),
                permutation_mnk=(16, 16, 16),
            )
            mix_elems = self.streams * self.tile_m * self.tile_n_h

            @cute.struct
            class SharedStorage:
                mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_stages * 2]
                sA: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(sA_layout)],
                    self.buffer_align_bytes,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, cute.cosize(sB_layout)],
                    self.buffer_align_bytes,
                ]
                mix_smem: cute.struct.Align[
                    cute.struct.MemRange[Float32, mix_elems],
                    16,
                ]

            self.kernel(
                part,
                tma_tensor_B,
                normed,
                y,
                inject_out,
                tma_atom_B,
                sA_layout,
                sB_layout,
                tiled_mma,
                SharedStorage,
                rows,
            ).launch(
                grid=(1, self.h_tiles, 1),
                block=(self.num_threads, 1, 1),
                cluster=(1, 1, 1),
                use_pdl=self.use_pdl,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        part_ptr: cute.Pointer,
        w_tensor: cute.Tensor,
        normed: cute.Pointer,
        y: cute.Pointer,
        inject_out: cute.Pointer,
        tma_atom_B: cute.CopyAtom,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        num_tokens: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, h_tile, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx & Int32(31)

        if warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_atom_B)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        mix_smem = storage.mix_smem.get_tensor(
            cute.make_layout(
                (self.streams, self.tile_m, self.tile_n_h),
                stride=(self.tile_m * self.tile_n_h, self.tile_n_h, 1),
            )
        )

        tma_copy_bytes = self.streams * self.tile_n_h * self.tile_k * BFloat16.width // 8
        load_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.num_compute_warps,
            ),
            tx_count=tma_copy_bytes,
            barrier_storage=storage.mbar_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()

        gB = cute.local_tile(w_tensor, (self.tile_n_h, self.tile_k), (None, None))
        cta_layout = cute.make_layout(1)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_B,
            0,
            cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB, 0, 2),
        )

        if warp_idx < Int32(self.num_compute_warps):
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            # Fold split-K FP32 partials [splits, rows, d_width] directly into swizzled sA
            # in exact 0..splits-1 order while producer warp prefetches w_up!
            part_stride = Int64(num_tokens) * Int64(self.d_width)
            part_t = cute.make_tensor(
                part_ptr, cute.make_layout((Int64(self.splits) * part_stride,), stride=(1,))
            )
            scale = Float32(1.0 / self.streams)
            for r in cutlass.range(num_tokens, unroll=1):
                row_off = Int64(r) * Int64(self.d_width)
                for half in cutlass.range_constexpr(self.lowrank // 128):
                    col = Int32(half * 128) + tidx
                    at0 = row_off + Int64(col)
                    acc_sum = Float32(part_t[at0])
                    for sp in cutlass.range_constexpr(1, self.splits):
                        acc_sum = acc_sum + Float32(part_t[at0 + Int64(sp) * part_stride])
                    d = _bf16(acc_sum)
                    sA[r, col & Int32(63), col >> Int32(6)] = _silu(_bf16(d * scale)).to(BFloat16)
            for r in cutlass.range(num_tokens, Int32(self.tile_m), unroll=1):
                for half in cutlass.range_constexpr(self.lowrank // 128):
                    col = Int32(half * 128) + tidx
                    sA[r, col & Int32(63), col >> Int32(6)] = BFloat16(0.0)
            if const_expr(self.inject):
                if h_tile == Int32(0):
                    inj_total = num_tokens * Int32(self.streams)
                    if tidx < inj_total:
                        r_inj = tidx >> Int32(2)
                        c_inj = tidx & Int32(3)
                        at_inj = Int64(r_inj) * Int64(self.d_width) + Int64(self.lowrank) + Int64(c_inj)
                        acc_i = Float32(part_t[at_inj])
                        for sp in cutlass.range_constexpr(1, self.splits):
                            acc_i = acc_i + Float32(part_t[at_inj + Int64(sp) * part_stride])
                        e = _bf16(_sigmoid(_bf16(_bf16(acc_i) * scale)))
                        inj_t = cute.make_tensor(
                            inject_out, cute.make_layout((Int64(num_tokens) * Int64(self.streams),))
                        )
                        inj_t[Int64(tidx)] = (Float32(2.0) * e).to(BFloat16)

            cute.arch.barrier(barrier_id=1, number_of_threads=Int32(self.num_compute_warps * 32))

            consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                self.num_stages,
            )
            thr_mma = tiled_mma.get_slice(lane)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = thr_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])
            acc_shape = thr_mma.partition_shape_C((self.tile_m, self.tile_n_h))
            acc = cute.make_rmem_tensor(acc_shape, Float32)
            acc.fill(0.0)
            smem_copy_atom_A = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                BFloat16,
            )
            smem_copy_atom_B = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                BFloat16,
            )
            smem_thr_copy_A = cute.make_tiled_copy_A(smem_copy_atom_A, tiled_mma).get_slice(lane)
            smem_thr_copy_B = cute.make_tiled_copy_B(smem_copy_atom_B, tiled_mma).get_slice(lane)
            tSsA = smem_thr_copy_A.partition_S(sA)
            tSsB = smem_thr_copy_B.partition_S(sB)

            for k_tile in cutlass.range_constexpr(self.k_tiles):
                load_pipeline.consumer_wait(consumer_state)
                _warp_gemm_direct(
                    thr_mma,
                    acc,
                    tCrA,
                    tCrB,
                    tSsA[None, None, None, Int32(k_tile)],
                    tSsB[None, None, None, consumer_state.index * Int32(self.streams) + warp_idx],
                    smem_thr_copy_A,
                    smem_thr_copy_B,
                )
                cute.arch.fence_view_async_shared()
                load_pipeline.consumer_release(consumer_state)
                consumer_state.advance()

            coordinates = thr_mma.partition_C(
                cute.make_identity_tensor((self.tile_m, self.tile_n_h))
            )
            normed_base = Int64(normed.toint())
            h0 = Int64(h_tile) * Int64(self.tile_n_h)
            stream_off = Int64(warp_idx) * Int64(self.hidden)

            for pair in cutlass.range_constexpr(cute.size(acc) // 2):
                coord = coordinates[2 * pair]
                r_local = coord[0]
                c_local = coord[1]
                if r_local < num_tokens:
                    n_addr = (
                        normed_base
                        + (
                            Int64(r_local) * Int64(self.streams * self.hidden)
                            + stream_off
                            + h0
                            + Int64(c_local)
                        )
                        * Int64(2)
                    )
                    nw = ld_global_nc_u32(n_addr)
                    u0 = _bf16(acc[2 * pair])
                    u1 = _bf16(acc[2 * pair + 1])
                    mix_smem[warp_idx, r_local, c_local] = _bf16(_bf16(_sigmoid(u0)) * _bf16_lo(nw))
                    mix_smem[warp_idx, r_local, c_local + Int32(1)] = _bf16(_bf16(_sigmoid(u1)) * _bf16_hi(nw))

            cute.arch.barrier(barrier_id=1, number_of_threads=Int32(self.num_compute_warps * 32))

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            if tidx < Int32(self.tile_m * self.vec8_per_row):
                r_local = tidx >> Int32(1)
                c_base = (tidx & Int32(1)) << Int32(3)
                if r_local < num_tokens:
                    inv_streams = Float32(1.0 / self.streams)
                    yv = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
                    for k in cutlass.range_constexpr(8):
                        c = c_base + Int32(k)
                        yv[k] = (
                            (
                                (mix_smem[0, r_local, c] + mix_smem[1, r_local, c])
                                + mix_smem[2, r_local, c]
                            )
                            + mix_smem[3, r_local, c]
                        ) * inv_streams
                    dst = (
                        Int64(y.toint())
                        + (Int64(r_local) * Int64(self.hidden) + h0 + Int64(c_base)) * Int64(2)
                    )
                    st_global_v4_u32(
                        dst,
                        pack_f32x2_to_bfloat2(yv[0], yv[1]),
                        pack_f32x2_to_bfloat2(yv[2], yv[3]),
                        pack_f32x2_to_bfloat2(yv[4], yv[5]),
                        pack_f32x2_to_bfloat2(yv[6], yv[7]),
                    )

        elif warp_idx == Int32(self.producer_warp):
            # Static w_up weights only: issue all k_tiles immediately without waiting for PDL!
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                self.num_stages,
            )
            for k_tile in cutlass.range_constexpr(self.k_tiles):
                load_pipeline.producer_acquire(producer_state)
                bar_ptr = load_pipeline.producer_get_barrier(producer_state)
                b_base = producer_state.index * Int32(self.streams)
                for s in cutlass.range_constexpr(self.streams):
                    cute.copy(
                        tma_atom_B,
                        tBgB[(None, Int32(s * self.h_tiles) + h_tile, Int32(k_tile))],
                        tBsB[(None, b_base + Int32(s))],
                        tma_bar_ptr=bar_ptr,
                    )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
            load_pipeline.producer_tail(producer_state)
