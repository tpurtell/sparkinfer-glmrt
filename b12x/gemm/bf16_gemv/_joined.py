"""Two BF16 projections of one input in one launch.

``out0 = x @ w0^T`` and ``out1 = x @ w1^T`` keep their own weight and output
pointers: a CTA owns columns of one of the two.

* ``JoinedBf16Projection`` runs the ordered chain of ``m16n8k16`` steps of
  ``Bf16PrefillKernel``, so rows are bitwise identical to separate
  ``TmaBf16Projection`` launches at every row count. For pairs that read enough
  weight to be bound by memory.
* ``JoinedSkinnyBf16Projection`` splits K over threads like ``SkinnyBf16Gemv``.
  For pairs of few outputs, where the chain of K / 16 dependent steps and not
  the bytes set the time. The bits differ from the chain's.

Decode and verify rows, up to ``MAX_DECODE_ROWS``, always run one kernel with one
tile: neither the kernel nor a row's bits depend on the batch. 128 rows is where the
kernel changes, not a limit: for wider prefill batches the same object launches its
two ``TmaBf16Projection`` kernels one after the other, whatever the row count.

``JoinedBf16Projection`` reads ``x`` in whole tiles of 32 rows there: the caller's
``x`` holds at least the live rows rounded up to 32. The contents behind the live
rows do not matter. ``JoinedSkinnyBf16Projection`` reads the live rows only.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as cutlass_utils
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warp

from b12x._lib.intrinsics import pack_f32x2_to_bfloat2, st_global_u32

from ._prefill import Bf16PrefillKernel, _assume_tma_source_aligned
from ._skinny import SkinnyBf16Gemv, TmaBf16Projection, _bf16_hi, _bf16_lo, _ld_stream

__all__ = ["JoinedBf16Projection", "JoinedSkinnyBf16Projection", "MAX_DECODE_ROWS"]

MAX_DECODE_ROWS = 128  # the largest decode / verify budget


class _JoinedKernel(Bf16PrefillKernel):
    """``Bf16PrefillKernel``'s tile with the N tiles of two weights side by side. ``x`` holds at least the rows rounded up to
    ``tile_m``: whole tiles are read."""

    def __init__(self, widths, k: int, out_dtypes, *, ahead: int = 3, tile_k: int = 128, **tiles):
        self.ahead = int(ahead)  # K16 fragments loaded before their MMA: hides the shared-memory latency
        self.widths = tuple(int(n) for n in widths)
        self.out_dtypes = tuple(out_dtypes)
        super().__init__(sum(self.widths), k, compensated=False, tile_k=tile_k, **tiles)
        self.first = (self.widths[0] + self.tile_n - 1) // self.tile_n  # N tiles of the first weight
        self.n_tiles = self.first + (self.widths[1] + self.tile_n - 1) // self.tile_n

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, out0: cute.Pointer,
                 out1: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        sA_layout, sB_layout = self._get_smem_layouts()
        storage = self._get_shared_storage_cls(sA_layout, sB_layout)
        tile_a, tile_b = cute.slice_(sA_layout, (None, None, 0)), cute.slice_(sB_layout, (None, None, 0))
        m_tiles = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        # ``x`` is read in whole tiles (4 of 16 rows: 16.6 us, against 20.8 us with the tile cut off); live rows are stored.
        xt = cute.make_tensor(x, cute.make_layout((m_tiles * Int32(self.tile_m), self.k), stride=(self.k, 1)))
        wt0 = cute.make_tensor(w0, cute.make_layout((self.widths[0], self.k), stride=(self.k, 1)))
        wt1 = cute.make_tensor(w1, cute.make_layout((self.widths[1], self.k), stride=(self.k, 1)))
        op = cpasync.CopyBulkTensorTileG2SOp()
        atom_a, tma_a = cpasync.make_tiled_tma_atom(
            op, _assume_tma_source_aligned(xt), tile_a, (self.tile_m, self.tile_k), num_multicast=1)
        atom_0, tma_0 = cpasync.make_tiled_tma_atom(
            op, _assume_tma_source_aligned(wt0), tile_b, (self.tile_n, self.tile_k), num_multicast=1)
        atom_1, tma_1 = cpasync.make_tiled_tma_atom(
            op, _assume_tma_source_aligned(wt1), tile_b, (self.tile_n, self.tile_k), num_multicast=1)
        self.kernel(tma_a, tma_0, tma_1, out0, out1, atom_a, atom_0, atom_1, sA_layout, sB_layout,
                    self._get_tiled_mma(), storage, rows).launch(
            grid=(m_tiles, self.n_tiles, 1),
            block=[self.num_threads, 1, 1], stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(self, x: cute.Tensor, w0: cute.Tensor, w1: cute.Tensor, out0: cute.Pointer, out1: cute.Pointer,
               atom_a: cute.CopyAtom, atom_0: cute.CopyAtom, atom_1: cute.CopyAtom,
               sA_layout: cute.ComposedLayout, sB_layout: cute.ComposedLayout, tiled_mma: cute.TiledMma,
               SharedStorage: cutlass.Constexpr, rows: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, block_n, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        second = block_n >= Int32(self.first)
        storage = cutlass_utils.SmemAllocator().allocate(SharedStorage)
        sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
        sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
        load = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps),
            tx_count=(self.tile_m + self.tile_n) * self.tile_k * 2,
            barrier_storage=storage.mbar_ptr.data_ptr(), cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)))
        cute.arch.sync_threads()
        if warp_idx < Int32(self.num_compute_warps):
            thr_mma = tiled_mma.get_slice(tidx)
            shape = thr_mma.partition_shape_C((self.tile_m, self.tile_n))
            acc = cute.make_rmem_tensor(shape, Float32)
            acc.fill(0.0)
            self._consume(load, tiled_mma, thr_mma, acc, sA, sB, tidx)
            coordinates = thr_mma.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
            if second:
                self._store(acc, coordinates, out1, m_tile, block_n - Int32(self.first), rows, 1)
            else:
                self._store(acc, coordinates, out0, m_tile, block_n, rows, 0)
        elif warp_idx == Int32(self.producer_warp):
            if second:
                self._load(load, atom_a, atom_1, x, w1, sA, sB, m_tile, block_n - Int32(self.first))
            else:
                self._load(load, atom_a, atom_0, x, w0, sA, sB, m_tile, block_n)

    @cute.jit
    def _load(self, load, atom_a, atom_b, x, w, sA, sB, m_tile: Int32, n_tile: Int32):
        cta = cute.make_layout(1)
        gA = cute.local_tile(x, (self.tile_m, self.tile_k), (None, None))
        gB = cute.local_tile(w, (self.tile_n, self.tile_k), (None, None))
        tAsA, tAgA = cpasync.tma_partition(atom_a, 0, cta, cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2))
        tBsB, tBgB = cpasync.tma_partition(atom_b, 0, cta, cute.group_modes(sB, 0, 2), cute.group_modes(gB, 0, 2))
        self._produce_loop(load, atom_a, atom_b, tAgA, tAsA, tBgB, tBsB, m_tile, n_tile, Int32(0))

    @cute.jit
    def _consume(self, load, tiled_mma, thr_mma, acc, sA, sB, tidx: Int32):
        """The ordered K16 chain; fragments load ``ahead`` steps early, across stages too."""
        n_per_warp = self.tile_n // self.warp_layout[1]
        ldsm = lambda count: cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=count), BFloat16)
        copy_a = cute.make_tiled_copy_A(ldsm(4), tiled_mma).get_slice(tidx)
        copy_b = cute.make_tiled_copy_B(ldsm(2 if n_per_warp == 8 else 4), tiled_mma).get_slice(tidx)
        frag_a = thr_mma.make_fragment_A(thr_mma.partition_A(sA)[None, None, None, 0])
        frag_b = thr_mma.make_fragment_B(thr_mma.partition_B(sB)[None, None, None, 0])
        source_a, source_b = copy_a.partition_S(sA), copy_b.partition_S(sB)
        target_a, target_b = copy_a.retile(frag_a), copy_b.retile(frag_b)
        blocks, ahead = self.tile_k // 16, self.ahead
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
        load.consumer_wait(state, load.consumer_try_wait(state))
        for block in cutlass.range_constexpr(ahead):
            cute.copy(copy_a, source_a[None, None, block, state.index], target_a[None, None, block])
            cute.copy(copy_b, source_b[None, None, block, state.index], target_b[None, None, block])
        for _ in cutlass.range(self.k_tiles - 1, unroll=min(self.k_unroll, self.k_tiles - 1)):
            for block in cutlass.range_constexpr(blocks):
                after = (block + ahead) % blocks
                if after == 0:
                    cute.arch.fence_view_async_shared()
                    load.consumer_release(state)
                    state.advance()
                    load.consumer_wait(state, load.consumer_try_wait(state))
                cute.copy(copy_a, source_a[None, None, after, state.index], target_a[None, None, after])
                cute.copy(copy_b, source_b[None, None, after, state.index], target_b[None, None, after])
                cute.gemm(tiled_mma, acc, frag_a[None, None, block], frag_b[None, None, block], acc)
        for block in cutlass.range_constexpr(blocks):
            after = block + ahead
            if after < blocks:
                cute.copy(copy_a, source_a[None, None, after, state.index], target_a[None, None, after])
                cute.copy(copy_b, source_b[None, None, after, state.index], target_b[None, None, after])
            cute.gemm(tiled_mma, acc, frag_a[None, None, block], frag_b[None, None, block], acc)
        cute.arch.fence_view_async_shared()
        load.consumer_release(state)

    @cute.jit
    def _store(self, acc, coordinates, out: cute.Pointer, m_tile: Int32, n_tile: Int32, rows: Int32,
               part: cutlass.Constexpr):
        """Accumulator pairs are adjacent columns of one row."""
        width = self.widths[part]
        half = self.out_dtypes[part] == BFloat16
        for pair in cutlass.range_constexpr(cute.size(acc) // 2):
            at = coordinates[2 * pair]
            row = m_tile * Int32(self.tile_m) + at[0]
            column = n_tile * Int32(self.tile_n) + at[1]
            if row < rows and column < Int32(width):
                offset = Int64(row) * Int64(width) + Int64(column)
                if const_expr(half):
                    st_global_u32(Int64(out.toint()) + offset * Int64(2),
                                  pack_f32x2_to_bfloat2(acc[2 * pair], acc[2 * pair + 1]))
                else:
                    target = cute.make_tensor(out + offset, cute.make_layout((2,)))
                    target[0], target[1] = acc[2 * pair], acc[2 * pair + 1]


# ``warp_m, warp_n, tile_m, tile_n, num_stages`` with 128 K a stage, for every decode and verify width.
CHAIN_TILE = (2, 2, 32, 32, 6)


class JoinedBf16Projection:
    """``(x, w0, w1, out0, out1, rows, stream)``: dense ``[rows, N]`` outputs, BF16 or FP32 each.

    Up to ``MAX_DECODE_ROWS`` rows, ``x`` must hold at least ``rows`` rounded up to ``tile_rows`` (32): whole tiles are
    read, whatever stands behind the live rows. For wider batches (prefill) this call launches two
    ``TmaBf16Projection`` kernels instead, which read ``rows``."""

    def __init__(self, widths, k: int, *, out_dtypes=(BFloat16, BFloat16), tile: tuple = CHAIN_TILE):
        self.widths, self.k = tuple(int(n) for n in widths), int(k)
        if len(self.widths) != 2 or any(n <= 0 or n % 2 for n in self.widths):
            raise ValueError("a joined projection takes two even widths")
        self.out_dtypes, self.tile = tuple(out_dtypes), tuple(map(int, tile))
        wm, wn, self.tile_rows, tile_n, stages = self.tile
        self.joined = _JoinedKernel(self.widths, self.k, self.out_dtypes, warp_layout=(wm, wn), tile_m=self.tile_rows,
                                    tile_n=tile_n, num_stages=stages)
        capacity = cutlass_utils.get_smem_capacity_in_bytes("sm_120")
        if self.joined.smem_bytes() > capacity:
            raise ValueError(f"tile {self.tile} needs {self.joined.smem_bytes()} B of shared memory; SM120 has {capacity}")
        self.separate = [TmaBf16Projection(n, self.k, out_dtype=dtype, tiles_by_rows=())
                         for n, dtype in zip(self.widths, self.out_dtypes)]

    def key(self) -> tuple:
        return ("joined_fixed", self.widths, self.k, tuple(map(str, self.out_dtypes)), self.tile) \
            + tuple(launch.key() for launch in self.separate)

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, out0: cute.Pointer, out1: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(MAX_DECODE_ROWS):
            self.joined(x, w0, w1, out0, out1, rows, stream)
        else:
            self.separate[0](x, w0, out0, rows, stream)
            self.separate[1](x, w1, out1, rows, stream)


class _JoinedSkinnyKernel:
    """``SkinnyBf16Gemv``'s CTA with the columns of two weights side by side."""

    def __init__(self, widths, k: int, out_dtypes, *, cols: int, rows_per_tile: int, threads: int):
        self.k, self.cols, self.rows_per_tile, self.threads = int(k), int(cols), int(rows_per_tile), int(threads)
        self.parts = [SkinnyBf16Gemv(n, k, out_dtype=dtype, cols=cols, rows_per_tile=rows_per_tile, threads=threads)
                      for n, dtype in zip(widths, out_dtypes)]
        self.gemv = self.parts[0]  # the tile both weights share
        self.first = self.parts[0].n // self.cols
        self.blocks = self.first + self.parts[1].n // self.cols

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, out0: cute.Pointer,
                 out1: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(x, w0, w1, out0, out1, rows).launch(
            grid=(self.blocks, (rows + Int32(self.rows_per_tile - 1)) // Int32(self.rows_per_tile), 1),
            block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, out0: cute.Pointer, out1: cute.Pointer,
               rows: Int32):
        tidx = Int32(cute.arch.thread_idx()[0])
        block = Int32(cute.arch.block_idx()[0])
        row0 = Int32(cute.arch.block_idx()[1]) * Int32(self.rows_per_tile)
        live = rows - row0
        second = block >= Int32(self.first)
        weight, column = Int64(w0.toint()), Int64(block) * Int64(self.cols)
        if second:
            weight, column = Int64(w1.toint()), Int64(block - Int32(self.first)) * Int64(self.cols)
        storage = cutlass_utils.SmemAllocator().allocate(self.gemv._storage())
        partial = storage.partial.get_tensor(
            cute.make_layout((self.gemv.warps, self.gemv.outputs), stride=(self.gemv.outputs, 1)))
        acc = cute.make_rmem_tensor(cute.make_layout((self.gemv.outputs,), stride=(1,)), Float32)
        for i in cutlass.range_constexpr(self.gemv.outputs):
            acc[i] = Float32(0.0)
        w_base = weight + column * Int64(self.k * 2) + Int64(tidx) * Int64(16)
        x_base = Int64(x.toint()) + Int64(row0) * Int64(self.k * 2) + Int64(tidx) * Int64(16)
        self._loop(acc, w_base, x_base, live)
        for i in cutlass.range_constexpr(self.gemv.outputs):
            value = acc[i]
            for shift in cutlass.range_constexpr(5):
                value = value + cute.arch.shuffle_sync_bfly(value, offset=1 << shift)
            acc[i] = value
        if tidx % Int32(32) == Int32(0):
            for i in cutlass.range_constexpr(self.gemv.outputs):
                partial[tidx // Int32(32), i] = acc[i]
        cute.arch.sync_threads()
        if tidx < Int32(self.gemv.outputs):
            if second:
                self.parts[1]._store(partial, out1, column, row0, live, tidx)
            else:
                self.parts[0]._store(partial, out0, column, row0, live, tidx)


    @cute.jit
    def _loop(self, acc: cute.Tensor, w_base: Int64, x_base: Int64, live: Int32):
        for step in cutlass.range_constexpr(self.gemv.steps):
            offset = step * self.threads * 16
            wv = cute.make_rmem_tensor(cute.make_layout((self.cols * 8,), stride=(1,)), Float32)
            for c in cutlass.range_constexpr(self.cols):
                words = _ld_stream(w_base + Int64(c * self.k * 2 + offset))
                for j in cutlass.range_constexpr(4):
                    wv[8 * c + 2 * j] = _bf16_lo(words[j])
                    wv[8 * c + 2 * j + 1] = _bf16_hi(words[j])
            for m in cutlass.range_constexpr(self.rows_per_tile):
                if Int32(m) < live:
                    self.gemv._accumulate(acc, wv, x_base + Int64(m * self.k * 2 + offset), m)


def _split_threads(k: int) -> int:
    """The largest CTA of whole warps, at most 512 threads, whose threads take equal shares of the K / 8 vectors."""
    vectors = int(k) // 8
    fits = [t for t in range(32, 513, 32) if vectors % t == 0]
    if k % 8 or not fits:
        raise ValueError(f"K {k} does not divide over whole warps")
    return fits[-1]


SKINNY_TILE = (2, 8)  # columns and rows a CTA, for every decode and verify width


class JoinedSkinnyBf16Projection:
    """``JoinedBf16Projection``'s ABI over the split-K kernel up to ``MAX_DECODE_ROWS`` rows. For wider batches this
    call launches two ``TmaBf16Projection`` kernels (the MMA chain) instead. Reads ``rows`` rows of ``x``."""

    def __init__(self, widths, k: int, *, out_dtypes=(BFloat16, BFloat16), tile: tuple = SKINNY_TILE):
        self.widths, self.k, self.out_dtypes = tuple(int(n) for n in widths), int(k), tuple(out_dtypes)
        if len(self.widths) != 2 or any(n <= 0 or n % 4 for n in self.widths):
            raise ValueError("a joined skinny projection takes two widths in multiples of four")
        self.threads, self.tile = _split_threads(self.k), tuple(map(int, tile))
        self.tile_rows = 1  # rows ``x`` is read in
        self.joined = _JoinedSkinnyKernel(self.widths, self.k, self.out_dtypes, cols=self.tile[0],
                                          rows_per_tile=self.tile[1], threads=self.threads)
        self.separate = [TmaBf16Projection(n, self.k, out_dtype=dtype, tiles_by_rows=())
                         for n, dtype in zip(self.widths, self.out_dtypes)]

    def key(self) -> tuple:
        return ("joined_skinny_fixed", self.widths, self.k, tuple(map(str, self.out_dtypes)), self.threads, self.tile) \
            + tuple(launch.key() for launch in self.separate)

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, out0: cute.Pointer, out1: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        if rows <= Int32(MAX_DECODE_ROWS):
            self.joined(x, w0, w1, out0, out1, rows, stream)
        else:
            self.separate[0](x, w0, out0, rows, stream)
            self.separate[1](x, w1, out1, rows, stream)
