"""BF16 prefill projection with compensated FP32 tensor-core accumulation.

Inputs remain BF16 without activation or weight quantization. Output belongs
to the caller. Tensor descriptors keep live row counts dynamic for graph reuse.
The TMA pipeline follows B12X's MHC BF16 projection implementation.
"""
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as cutlass_utils
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import LayoutEnum

from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.compiler import DimKey, KernelCompileSpec, compile as b12x_compile, launch, run_compiled, tensor_key
from b12x._lib.utils import current_cuda_stream
from b12x._lib.intrinsics import pack_f32x2_to_bfloat2, st_global_u32
from b12x._lib.live_rows import exit_thread, issue_live_rows, load_live_rows, resolve_live_rows

def _to_kernel_tensor(tensor, dtype, *, dynamic_layout=False):
    if hasattr(tensor, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor
        if dynamic_layout:
            shape = tuple(cute.sym_int(32) for _ in tensor.shape)
            strides = (cute.sym_int(64), 1)
        else:
            shape, strides = tuple(tensor.shape), tuple(tensor.stride())
        return make_fake_tensor(dtype, shape, strides, assumed_align=16)
    result = from_dlpack(tensor.detach(), assumed_align=16)
    result.element_type = dtype
    if dynamic_layout:
        result = result.mark_layout_dynamic(leading_dim=1)
        result.element_type = dtype
    return result


def _assume_tma_source_aligned(tensor):
    row_stride = tensor.stride[0]
    if not isinstance(row_stride, int):
        row_stride = cute.assume(row_stride, divby=8)
    return cute.make_tensor(tensor.iterator, cute.make_layout(
        tensor.shape, stride=(row_stride, 1)))


@cute.jit
def _warp_gemm(tiled_mma, acc, correction, fragment_a, fragment_b, shared_a, shared_b,
               copy_a, copy_b):
    target_a = copy_a.retile(fragment_a)
    target_b = copy_b.retile(fragment_b)
    cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
    cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
    segment = cute.make_rmem_tensor(acc.shape, Float32)
    for k in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
        if k < cute.size(shared_a.shape[2]) - 1:
            cute.copy(copy_a, shared_a[None, None, k + 1],
                      target_a[None, None, k + 1])
            cute.copy(copy_b, shared_b[None, None, k + 1],
                      target_b[None, None, k + 1])
        # Limit tensor-core accumulation to 16 products; retain the complete
        # projection sum in FP32 ALU registers. Compensated addition retains
        # small terms across the long reduction without tensor-core carry loss.
        segment.fill(0.0)
        cute.gemm(tiled_mma, segment, fragment_a[None, None, k],
                  fragment_b[None, None, k], segment)
        addend = segment.load() - correction.load()
        total = acc.load() + addend
        correction.store((total - acc.load()) - addend)
        acc.store(total)


@cute.jit
def _warp_gemm_direct(tiled_mma, acc, fragment_a, fragment_b, shared_a, shared_b, copy_a, copy_b):
    target_a = copy_a.retile(fragment_a)
    target_b = copy_b.retile(fragment_b)
    cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
    cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
    for k in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
        if k < cute.size(shared_a.shape[2]) - 1:
            cute.copy(copy_a, shared_a[None, None, k + 1], target_a[None, None, k + 1])
            cute.copy(copy_b, shared_b[None, None, k + 1], target_b[None, None, k + 1])
        cute.gemm(tiled_mma, acc, fragment_a[None, None, k], fragment_b[None, None, k], acc)


@cute.jit
def _warp_gemm_direct_live(
    tiled_mma, acc, fragment_a, fragment_b, shared_a, shared_b, copy_a, copy_b,
    warp_m_base: Int32, m_stride: Int32, live_m: Int32,
):
    """Same exact K16 MMA order as ``_warp_gemm_direct``, skipping dead M-subtiles past ``live_m``."""
    target_a = copy_a.retile(fragment_a)
    target_b = copy_b.retile(fragment_b)
    m_subs = cute.size(acc.shape[1])
    k_blocks = cute.size(shared_a.shape[2])
    cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
    for mi in cutlass.range_constexpr(m_subs):
        if warp_m_base + Int32(mi) * m_stride < live_m:
            cute.copy(copy_a, shared_a[None, mi, 0], target_a[None, mi, 0])
    for k in cutlass.range_constexpr(k_blocks):
        if k < k_blocks - 1:
            cute.copy(copy_b, shared_b[None, None, k + 1], target_b[None, None, k + 1])
            for mi in cutlass.range_constexpr(m_subs):
                if warp_m_base + Int32(mi) * m_stride < live_m:
                    cute.copy(copy_a, shared_a[None, mi, k + 1], target_a[None, mi, k + 1])
        for mi in cutlass.range_constexpr(m_subs):
            if warp_m_base + Int32(mi) * m_stride < live_m:
                acc_m = cute.make_tensor(
                    acc[None, mi, None].iterator,
                    cute.make_layout((acc.shape[0], 1, acc.shape[2]), stride=(acc.stride[0], 0, acc.stride[2])),
                )
                a_mk = cute.make_tensor(
                    fragment_a[None, mi, k].iterator,
                    cute.make_layout((fragment_a.shape[0], 1), stride=(fragment_a.stride[0], 0)),
                )
                cute.gemm(tiled_mma, acc_m, a_mk, fragment_b[None, None, k], acc_m)


class Bf16PrefillKernel:
    """TMA-fed BF16 matrix product with FP32 accumulators and runtime rows."""

    num_threads = 160
    num_compute_warps = 4
    producer_warp = 4
    tile_m = 64
    tile_n = 64
    tile_k = 64
    num_stages = 2
    # Keep the long K pipeline compact. Full unrolling increases register live
    # ranges without changing the ordered compensated accumulation contract.
    unroll_k = False
    buffer_align_bytes = 1024

    def __init__(self, n: int, k: int, *, compute_warps: int | None = None,
                 tile_n: int | None = None, num_stages: int | None = None,
                 compensated: bool = True, warp_layout: tuple[int, int] | None = None,
                 tile_m: int | None = None, tile_k: int | None = None,
                 mbar_last: bool = False, cross_stage_pipe: bool = False,
                 k_unroll: int = 1, split_k: int = 1, use_pdl: bool = False):
        """Defaults keep the original 64x64x64, two-stage, compensated kernel.

        ``compensated=False`` accumulates directly in the tensor-core FP32
        accumulators (cuBLAS-style). ``compute_warps`` sets tile_m = 16 x warps.
        ``warp_layout`` ``(wm, wn)`` with ``tile_m`` arranges the MMA warps in
        a grid (each owns a ``tile_m / wm`` x ``tile_n / wn`` block): the same
        per-element K order, fewer shared-memory fragment reads per MMA.
        ``tile_k`` widens the pipelined K step (default 64); the K tiles run in
        increasing order either way, so the per-element accumulation order and
        its bits do not depend on it.
        ``split_k`` partitions K into equal contiguous groups, writes FP32
        partials in [split,live_rows,N] order, and leaves the reduction to
        the caller. The default one-part route is unchanged.
        """
        self.warp_layout = None
        if compute_warps is not None:
            self.num_compute_warps = int(compute_warps)
            self.producer_warp = self.num_compute_warps
            self.num_threads = 32 * (self.num_compute_warps + 1)
            self.tile_m = 16 * self.num_compute_warps
        if warp_layout is not None:
            self.warp_layout = (int(warp_layout[0]), int(warp_layout[1]))
            self.num_compute_warps = self.warp_layout[0] * self.warp_layout[1]
            self.producer_warp = self.num_compute_warps
            self.num_threads = 32 * (self.num_compute_warps + 1)
            self.tile_m = int(tile_m)
        if tile_n is not None:
            self.tile_n = int(tile_n)
        if num_stages is not None:
            self.num_stages = int(num_stages)
        if tile_k is not None:
            self.tile_k = int(tile_k)
        self.compensated = bool(compensated)
        self.mbar_last = bool(mbar_last)
        self.cross_stage_pipe = bool(cross_stage_pipe) and not self.compensated
        self.k_unroll = max(1, int(k_unroll))
        self.n, self.k = int(n), int(k)
        if self.n <= 0 or self.k <= 0 or self.k % self.tile_k or self.tile_k % 16:
            raise ValueError("BF16 prefill needs positive N and a K divisible by its K tile")
        self.split_k = int(split_k)
        if self.split_k <= 0 or self.k % (self.tile_k * self.split_k):
            raise ValueError("K must divide into equal split-K tiles")
        self.k_tiles = self.k // self.tile_k // self.split_k
        self.n_tiles = (self.n + self.tile_n - 1) // self.tile_n
        self.use_pdl = bool(use_pdl)

    def smem_bytes(self) -> int:
        ab_bytes = (self.tile_m + self.tile_n) * self.tile_k * 2 * self.num_stages
        if self.mbar_last:
            return ab_bytes + self.num_stages * 16
        return self.buffer_align_bytes + ab_bytes

    def _get_tiled_mma(self) -> cute.TiledMma:
        if self.warp_layout is not None:
            return cute.make_tiled_mma(
                warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
                (self.warp_layout[0], self.warp_layout[1], 1),
                permutation_mnk=(self.tile_m, self.tile_n, 16),
            )
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, Float32, (16, 8, 16)),
            (self.num_compute_warps, 1, 1),
            permutation_mnk=(self.num_compute_warps * 16, self.tile_n, 16),
        )

    def _get_smem_layouts(self) -> tuple[cute.ComposedLayout, cute.ComposedLayout]:
        a_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                cutlass.BFloat16,
                self.tile_k,
            ),
            cutlass.BFloat16,
        )
        b_layout_atom = a_layout_atom
        sA_layout = cute.tile_to_shape(
            a_layout_atom,
            (self.tile_m, self.tile_k, self.num_stages),
            order=(0, 1, 2),
        )
        sB_layout = cute.tile_to_shape(
            b_layout_atom,
            (self.tile_n, self.tile_k, self.num_stages),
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

        if self.mbar_last:
            SharedStorage.__annotations__ = {
                "sA": cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)],
                    self.buffer_align_bytes,
                ],
                "sB": cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)],
                    self.buffer_align_bytes,
                ],
                "mbar_ptr": cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Int64,
                        self.num_stages * 2,
                    ],
                    16,
                ],
            }
        else:
            SharedStorage.__annotations__ = {
                "mbar_ptr": cute.struct.MemRange[
                    cutlass.Int64,
                    self.num_stages * 2,
                ],
                "sA": cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sA_layout)],
                    self.buffer_align_bytes,
                ],
                "sB": cute.struct.Align[
                    cute.struct.MemRange[cutlass.BFloat16, cute.cosize(sB_layout)],
                    self.buffer_align_bytes,
                ],
            }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
        channel_scales: cute.Pointer | None = None,
        live_rows_ptr: cute.Pointer | None = None,
        live_rows_min: Int32 | None = None,
    ):
        if const_expr(source.element_type != cutlass.BFloat16):
            raise TypeError("source must be BFloat16")
        if const_expr(weight.element_type != cutlass.BFloat16):
            raise TypeError("weight must be BFloat16")
        if const_expr(output.element_type not in (cutlass.Float32, cutlass.BFloat16)):
            raise TypeError("output must be Float32 or BFloat16")

        if const_expr(self.split_k > 1 and (output.element_type != cutlass.Float32 or channel_scales is not None)):
            raise TypeError("split-K partials must be unscaled Float32")
        sA_layout, sB_layout = self._get_smem_layouts()
        tiled_mma = self._get_tiled_mma()
        SharedStorage = self._get_shared_storage_cls(sA_layout, sB_layout)
        sA_tma_layout = cute.slice_(sA_layout, (None, None, 0))
        sB_tma_layout = cute.slice_(sB_layout, (None, None, 0))
        out_tma = _assume_tma_source_aligned(source)
        fn_tma = _assume_tma_source_aligned(weight)
        tma_atom_A, tma_tensor_A = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            out_tma,
            sA_tma_layout,
            (self.tile_m, self.tile_k),
            num_multicast=1,
        )
        tma_atom_B, tma_tensor_B = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            fn_tma,
            sB_tma_layout,
            (self.tile_n, self.tile_k),
            num_multicast=1,
        )
        grid_m = (num_tokens + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        if const_expr(live_rows_ptr is None):
            self.kernel(
                tma_tensor_A,
                tma_tensor_B,
                output,
                tma_atom_A,
                tma_atom_B,
                sA_layout,
                sB_layout,
                tiled_mma,
                SharedStorage,
                num_tokens,
                channel_scales,
                None,
            ).launch(
                grid=(grid_m, self.n_tiles, self.split_k),
                block=[self.num_threads, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.use_pdl,
            )
        else:
            min_live = Int32(0) if const_expr(live_rows_min is None) else live_rows_min
            self.kernel(
                tma_tensor_A,
                tma_tensor_B,
                output,
                tma_atom_A,
                tma_atom_B,
                sA_layout,
                sB_layout,
                tiled_mma,
                SharedStorage,
                num_tokens,
                channel_scales,
                live_rows_ptr,
                min_live,
            ).launch(
                grid=(grid_m, self.n_tiles, self.split_k),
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
        n_tile: Int32,
        k_part: Int32,
    ):
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.num_stages,
        )
        if const_expr(self.k_unroll > 1):
            prod_unroll = min(self.k_unroll, self.k_tiles)
            for k_tile in cutlass.range(self.k_tiles, unroll=prod_unroll):
                source_k = k_tile + k_part * Int32(self.k_tiles) if const_expr(self.split_k > 1) else k_tile
                load_pipeline.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_A,
                    tAgA[(None, m_tile, source_k)],
                    tAsA[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_B,
                    tBgB[(None, n_tile, source_k)],
                    tBsB[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
        else:
            for k_tile in cutlass.range(self.k_tiles, unroll_full=self.unroll_k):
                source_k = k_tile + k_part * Int32(self.k_tiles) if const_expr(self.split_k > 1) else k_tile
                load_pipeline.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_A,
                    tAgA[(None, m_tile, source_k)],
                    tAsA[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_B,
                    tBgB[(None, n_tile, source_k)],
                    tBsB[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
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
        n_tile: Int32,
        k_part: Int32,
    ):
        # Prefetch up to 2 static weight tiles via TMA ahead of griddepcontrol_wait();
        # issue dynamic activation A loads strictly after griddepcontrol_wait().
        pre_b = min(2, self.num_stages, self.k_tiles)
        b_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.num_stages,
        )
        for p in cutlass.range_constexpr(pre_b):
            source_k = Int32(p) + k_part * Int32(self.k_tiles) if const_expr(self.split_k > 1) else Int32(p)
            load_pipeline.producer_acquire(b_state)
            cute.copy(
                tma_atom_B,
                tBgB[(None, n_tile, source_k)],
                tBsB[(None, b_state.index)],
                tma_bar_ptr=load_pipeline.producer_get_barrier(b_state),
            )
            b_state.advance()
        cute.arch.griddepcontrol_wait()
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.num_stages,
        )
        for p in cutlass.range_constexpr(pre_b):
            source_k = Int32(p) + k_part * Int32(self.k_tiles) if const_expr(self.split_k > 1) else Int32(p)
            cute.copy(
                tma_atom_A,
                tAgA[(None, m_tile, source_k)],
                tAsA[(None, producer_state.index)],
                tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
            )
            load_pipeline.producer_commit(producer_state)
            producer_state.advance()
        if const_expr(self.k_tiles > pre_b):
            if const_expr(self.k_unroll > 1):
                prod_unroll = min(self.k_unroll, self.k_tiles - pre_b)
                for k_tile in cutlass.range(pre_b, self.k_tiles, unroll=prod_unroll):
                    source_k = k_tile + k_part * Int32(self.k_tiles) if const_expr(self.split_k > 1) else k_tile
                    load_pipeline.producer_acquire(producer_state)
                    cute.copy(
                        tma_atom_A,
                        tAgA[(None, m_tile, source_k)],
                        tAsA[(None, producer_state.index)],
                        tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                    )
                    cute.copy(
                        tma_atom_B,
                        tBgB[(None, n_tile, source_k)],
                        tBsB[(None, producer_state.index)],
                        tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                    )
                    load_pipeline.producer_commit(producer_state)
                    producer_state.advance()
            else:
                for k_tile in cutlass.range(pre_b, self.k_tiles, unroll_full=self.unroll_k):
                    source_k = k_tile + k_part * Int32(self.k_tiles) if const_expr(self.split_k > 1) else k_tile
                    load_pipeline.producer_acquire(producer_state)
                    cute.copy(
                        tma_atom_A,
                        tAgA[(None, m_tile, source_k)],
                        tAsA[(None, producer_state.index)],
                        tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                    )
                    cute.copy(
                        tma_atom_B,
                        tBgB[(None, n_tile, source_k)],
                        tBsB[(None, producer_state.index)],
                        tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                    )
                    load_pipeline.producer_commit(producer_state)
                    producer_state.advance()
        load_pipeline.producer_tail(producer_state)

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        tma_atom_A: cute.CopyAtom,
        tma_atom_B: cute.CopyAtom,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        num_tokens: Int32,
        channel_scales: cute.Pointer | None = None,
        live_rows_ptr: cute.Pointer | None = None,
        live_rows_min: Int32 | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, n_tile, block_z = cute.arch.block_idx()
        if const_expr(live_rows_ptr is not None):
            # Dead M tiles (m_tile > 0 with m_tile * tile_m >= live) exit immediately
            # before SMEM barrier init, sync_threads, or TMA descriptor prefetch.
            if m_tile > Int32(0):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                early_live = load_live_rows(num_tokens, live_rows_ptr)
                if const_expr(live_rows_min is not None):
                    if early_live < live_rows_min:
                        if const_expr(self.use_pdl):
                            cute.arch.griddepcontrol_launch_dependents()
                        exit_thread()
                if m_tile * Int32(self.tile_m) >= early_live:
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    exit_thread()
        live_tokens = num_tokens
        raw_live = num_tokens
        if const_expr(live_rows_ptr is not None and not self.use_pdl):
            raw_live = issue_live_rows(num_tokens, live_rows_ptr)
        k_part = block_z if const_expr(self.split_k > 1) else Int32(0)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_A)
            cpasync.prefetch_descriptor(tma_atom_B)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        if const_expr(channel_scales is not None):
            # Publish one scale per column with the pipeline's existing CTA sync.
            s_scales = smem.allocate_tensor(element_type=Float32,
                layout=cute.make_layout((self.tile_n,)), byte_alignment=16)
            for scale_index in cutlass.range_constexpr((self.tile_n + self.num_threads - 1) // self.num_threads):
                scale_column = tidx + Int32(scale_index * self.num_threads)
                if scale_column < Int32(self.tile_n):
                    global_column = n_tile * Int32(self.tile_n) + scale_column
                    if global_column < Int32(self.n):
                        s_scales[scale_column] = channel_scales[Int64(global_column)]
                    else:
                        s_scales[scale_column] = Float32(0)

        tma_copy_bytes = (
            (self.tile_m + self.tile_n) * self.tile_k * cutlass.BFloat16.width // 8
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

        gA = cute.local_tile(
            source,
            (self.tile_m, self.tile_k),
            (None, None),
        )
        gB = cute.local_tile(
            weight,
            (self.tile_n, self.tile_k),
            (None, None),
        )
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
            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = thr_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = thr_mma.make_fragment_B(tCsB[None, None, None, 0])
            acc_shape = thr_mma.partition_shape_C((self.tile_m, self.tile_n))
            acc = cute.make_rmem_tensor(acc_shape, Float32)
            acc.fill(0.0)
            if const_expr(not self.cross_stage_pipe):
                correction = cute.make_rmem_tensor(acc_shape, Float32)
                correction.fill(0.0)
            smem_copy_atom_A = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                cutlass.BFloat16,
            )
            n_per_warp = self.tile_n // (self.warp_layout[1] if self.warp_layout is not None else 1)
            smem_copy_atom_B = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=2 if n_per_warp == 8 else 4),
                cutlass.BFloat16,
            )
            smem_thr_copy_A = cute.make_tiled_copy_A(
                smem_copy_atom_A,
                tiled_mma,
            ).get_slice(tidx)
            smem_thr_copy_B = cute.make_tiled_copy_B(
                smem_copy_atom_B,
                tiled_mma,
            ).get_slice(tidx)
            tSsA = smem_thr_copy_A.partition_S(sA)
            tSsB = smem_thr_copy_B.partition_S(sB)

            coordinates = thr_mma.partition_C(
                cute.make_identity_tensor((self.tile_m, self.tile_n))
            )
            use_live_msub_skip = (
                live_rows_ptr is not None
                and not self.compensated
                and not self.cross_stage_pipe
                and cute.size(acc.shape[1]) > 1
            )
            if const_expr(use_live_msub_skip):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                    live_tokens_pre = load_live_rows(num_tokens, live_rows_ptr)
                else:
                    live_tokens_pre = resolve_live_rows(raw_live, num_tokens)
                if const_expr(live_rows_min is not None):
                    live_tokens_pre = cutlass.select_(live_tokens_pre < live_rows_min, Int32(0), live_tokens_pre)
                live_m = live_tokens_pre - m_tile * Int32(self.tile_m)
                warp_m_base = coordinates[(0, 0, 0)][0] & Int32(~15)
                wm_cnt = self.warp_layout[0] if self.warp_layout is not None else self.num_compute_warps
                m_stride = Int32(16 * wm_cnt)
                if live_m >= Int32(self.tile_m):
                    for _k_tile in cutlass.range(self.k_tiles, unroll_full=self.unroll_k):
                        load_pipeline.consumer_wait(consumer_state)
                        _warp_gemm_direct(
                            thr_mma,
                            acc,
                            tCrA,
                            tCrB,
                            tSsA[None, None, None, consumer_state.index],
                            tSsB[None, None, None, consumer_state.index],
                            smem_thr_copy_A,
                            smem_thr_copy_B,
                        )
                        cute.arch.fence_view_async_shared()
                        load_pipeline.consumer_release(consumer_state)
                        consumer_state.advance()
                else:
                    for _k_tile in cutlass.range(self.k_tiles, unroll_full=self.unroll_k):
                        load_pipeline.consumer_wait(consumer_state)
                        if warp_m_base < live_m:
                            _warp_gemm_direct_live(
                                thr_mma,
                                acc,
                                tCrA,
                                tCrB,
                                tSsA[None, None, None, consumer_state.index],
                                tSsB[None, None, None, consumer_state.index],
                                smem_thr_copy_A,
                                smem_thr_copy_B,
                                warp_m_base,
                                m_stride,
                                live_m,
                            )
                        cute.arch.fence_view_async_shared()
                        load_pipeline.consumer_release(consumer_state)
                        consumer_state.advance()
                store_rows = live_tokens_pre
            else:
                if const_expr(self.cross_stage_pipe):
                    target_a = smem_thr_copy_A.retile(tCrA)
                    target_b = smem_thr_copy_B.retile(tCrB)
                    num_k_blocks = cute.size(tSsA.shape[2])
                    peek = load_pipeline.consumer_try_wait(consumer_state)
                    load_pipeline.consumer_wait(consumer_state, peek)
                    cute.copy(
                        smem_thr_copy_A,
                        tSsA[None, None, 0, consumer_state.index],
                        target_a[None, None, 0],
                    )
                    cute.copy(
                        smem_thr_copy_B,
                        tSsB[None, None, 0, consumer_state.index],
                        target_b[None, None, 0],
                    )
                    if const_expr(self.k_tiles > 1):
                        eff_unroll = min(self.k_unroll, self.k_tiles - 1)
                        for _k_tile in cutlass.range(self.k_tiles - 1, unroll=eff_unroll):
                            for k_block in cutlass.range_constexpr(num_k_blocks):
                                k_next = 0 if k_block + 1 == num_k_blocks else k_block + 1
                                if k_block == num_k_blocks - 1:
                                    cute.arch.fence_view_async_shared()
                                    load_pipeline.consumer_release(consumer_state)
                                    consumer_state.advance()
                                    peek = load_pipeline.consumer_try_wait(consumer_state)
                                    load_pipeline.consumer_wait(consumer_state, peek)
                                cute.copy(
                                    smem_thr_copy_A,
                                    tSsA[None, None, k_next, consumer_state.index],
                                    target_a[None, None, k_next],
                                )
                                cute.copy(
                                    smem_thr_copy_B,
                                    tSsB[None, None, k_next, consumer_state.index],
                                    target_b[None, None, k_next],
                                )
                                cute.gemm(
                                    thr_mma,
                                    acc,
                                    tCrA[None, None, k_block],
                                    tCrB[None, None, k_block],
                                    acc,
                                )
                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        if k_block < num_k_blocks - 1:
                            cute.copy(
                                smem_thr_copy_A,
                                tSsA[None, None, k_block + 1, consumer_state.index],
                                target_a[None, None, k_block + 1],
                            )
                            cute.copy(
                                smem_thr_copy_B,
                                tSsB[None, None, k_block + 1, consumer_state.index],
                                target_b[None, None, k_block + 1],
                            )
                        else:
                            cute.arch.fence_view_async_shared()
                            load_pipeline.consumer_release(consumer_state)
                            consumer_state.advance()
                        cute.gemm(
                            thr_mma,
                            acc,
                            tCrA[None, None, k_block],
                            tCrB[None, None, k_block],
                            acc,
                        )
                else:
                    for _k_tile in cutlass.range(self.k_tiles, unroll_full=self.unroll_k):
                        load_pipeline.consumer_wait(consumer_state)
                        if const_expr(self.compensated):
                            _warp_gemm(
                                thr_mma,
                                acc,
                                correction,
                                tCrA,
                                tCrB,
                                tSsA[None, None, None, consumer_state.index],
                                tSsB[None, None, None, consumer_state.index],
                                smem_thr_copy_A,
                                smem_thr_copy_B,
                            )
                        else:
                            _warp_gemm_direct(
                                thr_mma,
                                acc,
                                tCrA,
                                tCrB,
                                tSsA[None, None, None, consumer_state.index],
                                tSsB[None, None, None, consumer_state.index],
                                smem_thr_copy_A,
                                smem_thr_copy_B,
                            )
                        cute.arch.fence_view_async_shared()
                        load_pipeline.consumer_release(consumer_state)
                        consumer_state.advance()

                store_rows = live_tokens
                if const_expr(live_rows_ptr is not None):
                    # Resolved at the first store: rows past the live count (and every row when
                    # the count is under live_rows_min, where the grid would leave) store nothing.
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_wait()
                        store_rows = load_live_rows(num_tokens, live_rows_ptr)
                    else:
                        store_rows = resolve_live_rows(raw_live, num_tokens)
                    if const_expr(live_rows_min is not None):
                        store_rows = cutlass.select_(store_rows < live_rows_min, Int32(0), store_rows)
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if const_expr(output.element_type == cutlass.BFloat16 and self.n % 2 == 0):
                # Accumulator pairs (2i, 2i + 1) are adjacent columns of one
                # row: one packed BF16x2 store each (the same RN conversion).
                base = Int64(output.iterator.toint())
                for pair in cutlass.range_constexpr(cute.size(acc) // 2):
                    coord = coordinates[2 * pair]
                    token = m_tile * Int32(self.tile_m) + coord[0]
                    column = n_tile * Int32(self.tile_n) + coord[1]
                    if token < store_rows and column < Int32(self.n):
                        at = Int64(cute.crd2idx((Int64(token), Int64(column)), output.layout)) * Int64(2)
                        a, b = acc[2 * pair], acc[2 * pair + 1]
                        if const_expr(channel_scales is not None):
                            a = a * s_scales[coord[1]]
                            b = b * s_scales[coord[1] + Int32(1)]
                        st_global_u32(base + at, pack_f32x2_to_bfloat2(a, b))
            else:
                for index in cutlass.range_constexpr(cute.size(acc)):
                    coord = coordinates[index]
                    token = m_tile * Int32(self.tile_m) + coord[0]
                    column = n_tile * Int32(self.tile_n) + coord[1]
                    if token < store_rows and column < Int32(self.n):
                        value = acc[index]
                        if const_expr(channel_scales is not None):
                            value = value * s_scales[coord[1]]
                        if const_expr(self.split_k > 1):
                            output[Int64(token) + Int64(k_part) * Int64(num_tokens), Int64(column)] = value.to(output.element_type)
                        else:
                            output[Int64(token), Int64(column)] = value.to(output.element_type)

        elif warp_idx == Int32(self.producer_warp):
            if const_expr(self.use_pdl):
                if const_expr(live_rows_ptr is None):
                    self._produce_pdl_prefetch(
                        load_pipeline, tma_atom_A, tma_atom_B,
                        tAgA, tAsA, tBgB, tBsB, m_tile, n_tile, k_part,
                    )
                else:
                    if m_tile == Int32(0):
                        self._produce_pdl_prefetch(
                            load_pipeline, tma_atom_A, tma_atom_B,
                            tAgA, tAsA, tBgB, tBsB, m_tile, n_tile, k_part,
                        )
                    else:
                        self._produce_loop(
                            load_pipeline, tma_atom_A, tma_atom_B,
                            tAgA, tAsA, tBgB, tBsB, m_tile, n_tile, k_part,
                        )
            else:
                self._produce_loop(
                    load_pipeline, tma_atom_A, tma_atom_B,
                    tAgA, tAsA, tBgB, tBsB, m_tile, n_tile, k_part,
                )



@cache
def _kernel(n, k):
    return Bf16PrefillKernel(n, k)


def supports_prefill(x, weight, out, bias) -> bool:
    """Static projection geometry and layout qualified for the tensor-core path.

    Live rows only select the scalar/tensor-core dispatch at execution. They
    never specialize a compiled callable. Smaller rows retain the scalar kernel.
    """
    return (
        bias is None
        and tuple(weight.shape) in ((384, 5120), (512, 5120), (1024, 5120))
        and x.dtype == weight.dtype == torch.bfloat16
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0
                for t in (x, weight, out))
    )


def prefill_mm(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    """Write a contiguous BF16 matrix product into caller-owned BF16/FP32 output."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("requires x[M,K] and weight[N,K]")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("input and weight must be BF16")
    if out.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("output must be BF16 or FP32")
    if tuple(out.shape) != (x.shape[0], weight.shape[0]):
        raise ValueError("output must have shape [M,N]")
    if not x.is_cuda or weight.device != x.device or out.device != x.device:
        raise ValueError("all operands must share a CUDA device")
    if any(not t.is_contiguous() or t.data_ptr() % 16 for t in (x, weight, out)):
        raise ValueError("operands must be contiguous and 16-byte aligned")
    if torch._C._overlaps(out, x) or torch._C._overlaps(out, weight):
        raise ValueError("output must not alias either input")
    if not x.shape[0]:
        return
    args = (
        _to_kernel_tensor(x, cutlass.BFloat16, dynamic_layout=True),
        _to_kernel_tensor(weight, cutlass.BFloat16),
        _to_kernel_tensor(out, cutlass.Float32 if out.dtype == torch.float32
                          else cutlass.BFloat16, dynamic_layout=True),
        Int32(x.shape[0]), current_cuda_stream(),
    )
    key = tuple(
        tensor_key(name, t, dims=(
            (DimKey.dynamic() if name != "weight" else DimKey.exact(t.shape[0])),
            DimKey.exact(t.shape[1]),
        ))
        for name, t in (("source", x), ("weight", weight), ("output", out))
    )
    launch(
        _kernel(weight.shape[0], weight.shape[1]),
        compile_spec=KernelCompileSpec.from_key("gemm.bf16_prefill", 3, key),
        compile_args=args, runtime_args=args,
    )


def _prepared_args(x, weight, out):
    return (
        _to_kernel_tensor(x, cutlass.BFloat16, dynamic_layout=True),
        _to_kernel_tensor(weight, cutlass.BFloat16),
        _to_kernel_tensor(out, cutlass.Float32 if out.dtype == torch.float32
                          else cutlass.BFloat16, dynamic_layout=True),
        Int32(x.shape[0]), current_cuda_stream(),
    )


@program_cache
def compile_prefill(ordinal, max_rows, n, k, output_dtype):
    """Retain the native TMA prefill launcher without allocating CUDA operands."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with torch.cuda.device(ordinal), FakeTensorMode():
        device = torch.device("cuda", ordinal)
        x = torch.empty((max_rows, k), dtype=torch.bfloat16, device=device)
        weight = torch.empty((n, k), dtype=torch.bfloat16, device=device)
        out = torch.empty((max_rows, n), dtype=getattr(torch, output_dtype), device=device)
        args = _prepared_args(x, weight, out)
        key = tuple(
            tensor_key(name, t, dims=(
                DimKey.dynamic() if name != "weight" else DimKey.exact(t.shape[0]),
                DimKey.exact(t.shape[1]),
            ))
            for name, t in (("source", x), ("weight", weight), ("output", out))
        )
        raw = b12x_compile(
            _kernel(n, k), *args,
            compile_spec=KernelCompileSpec.from_key("gemm.bf16_prefill", 3, key),
        )

    def run(x, weight, out, bias=None):
        if bias is not None:
            raise ValueError("TMA prefill projection does not consume bias")
        with torch.cuda.device(ordinal):
            run_compiled(raw, _prepared_args(x, weight, out))

    return attach_programs(run, raw)
