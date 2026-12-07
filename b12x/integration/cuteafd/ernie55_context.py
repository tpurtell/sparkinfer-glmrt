"""Parity-owned 256-row ERNIE MLA pages and exact distributed decode selection."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from b12x.attention.dense_mla._forward import _exit_thread
from .ernie55_mla_dsa import (
    BF, FP, I, U, HEADS, PAGE, TOPK, UNION, WINDOW, SELECT_CHUNK,
    DEFAULT_MLA_MAX_SPLITS, DEFAULT_MLA_SPLIT_CHUNK, DEFAULT_MLA_PARTIAL_FMT,
    KV_BMS_SEAL_ROWS, mla_bms_page_layout, _bms_geometry_fields,
    _SELECT_SUPER_CHUNK, _SELECT_BAND_CAP, _SELECT_EXTRA_CAP, _Attention, _Select,
    _cache_kind, _compile, _op, _validate_live_rows, canonical_mla_kv_cache, mla_kv_cache_tag,
    ld_global_nc_f32, st_global_f32, ld_global_nc_u32, st_global_u32, ld_global_nc_v4_u32, st_global_v4_u32,
    fmax_f32, ballot_sync, popc_u32, lanemask_lt, Ernie55SplitMerge, scratch_per_row_bytes,
)
from ._common import Operand
from ._live_rows import load_live_rows
from .context_split import _Combine, _CombineLive


@cute.jit
def _copy_words(src: Int64, dst: Int64, size: Int32, tid: Int32, threads: Int32):
    off = tid * Int32(4)
    while off < size:
        st_global_u32(dst + Int64(off), ld_global_nc_u32(src + Int64(off)))
        off += threads * Int32(4)


class _Scatter:
    @cute.jit
    def _launch(self, packed_mla: cute.Pointer, packed_index: cute.Pointer, slots: cute.Pointer,
                mla0: cute.Pointer, mla1: cute.Pointer, idx0: cute.Pointer, idx1: cute.Pointer,
                rows: Int32, mla_record_bytes: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(packed_mla, packed_index, slots, mla0, mla1, idx0, idx1,
                        mla_record_bytes).launch(grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)
        else:
            self.kernel(packed_mla, packed_index, slots, mla0, mla1, idx0, idx1,
                        mla_record_bytes, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, packed_mla: cute.Pointer, packed_index: cute.Pointer, slots: cute.Pointer,
                 mla0: cute.Pointer, mla1: cute.Pointer, idx0: cute.Pointer, idx1: cute.Pointer,
                 rows: Int32, mla_record_bytes: Int32, stream: cuda.CUstream):
        self.kernel(packed_mla, packed_index, slots, mla0, mla1, idx0, idx1,
                    mla_record_bytes).launch(grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, packed_mla: cute.Pointer, packed_index: cute.Pointer, slots: cute.Pointer,
               mla0: cute.Pointer, mla1: cute.Pointer, idx0: cute.Pointer, idx1: cute.Pointer,
               record_bytes: Int32,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        slot = Int64(slots[row])
        if slot >= Int64(0):
            odd = (slot & Int64(PAGE)) != Int64(0)
            local = slot // Int64(2 * PAGE) * Int64(PAGE) + slot % Int64(PAGE)
            mla = Int64(mla1.toint()) if odd else Int64(mla0.toint())
            idx = Int64(idx1.toint()) if odd else Int64(idx0.toint())
            _copy_words(Int64(packed_mla.toint()) + row * Int64(record_bytes),
                        mla + local * Int64(record_bytes), record_bytes, tid, Int32(128))
            _copy_words(Int64(packed_index.toint()) + row * Int64(132),
                        idx + local * Int64(132), Int32(132), tid, Int32(128))


class _ScatterLive:
    def __init__(self, inner: _Scatter):
        self.inner = inner

    @cute.jit
    def __call__(self, packed_mla: cute.Pointer, packed_index: cute.Pointer, slots: cute.Pointer,
                 mla0: cute.Pointer, mla1: cute.Pointer, idx0: cute.Pointer, idx1: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, mla_record_bytes: Int32, stream: cuda.CUstream):
        self.inner._launch(packed_mla, packed_index, slots, mla0, mla1, idx0, idx1,
                           rows, mla_record_bytes, stream, live_rows_ptr=live_rows_ptr)


class _Gather:
    @cute.jit
    def __call__(self, mla0: cute.Pointer, mla1: cute.Pointer, idx0: cute.Pointer, idx1: cute.Pointer,
                 pages: cute.Pointer, staged_mla: cute.Pointer, staged_index: cute.Pointer,
                 page_count: Int32, record_bytes: Int32, stream: cuda.CUstream):
        self.kernel(mla0, mla1, idx0, idx1, pages, staged_mla, staged_index,
                    record_bytes).launch(grid=(page_count, 16, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, mla0: cute.Pointer, mla1: cute.Pointer, idx0: cute.Pointer, idx1: cute.Pointer,
               pages: cute.Pointer, staged_mla: cute.Pointer, staged_index: cute.Pointer, record_bytes: Int32):
        p, group, _ = cute.arch.block_idx()
        physical = Int64(pages[Int64(p)])
        if physical >= Int64(0):
            odd = physical % Int64(2) != Int64(0)
            mla = Int64(mla1.toint()) if odd else Int64(mla0.toint())
            idx = Int64(idx1.toint()) if odd else Int64(idx0.toint())
            src = (physical // Int64(2)) * Int64(PAGE) + Int64(group * 16)
            dst = Int64(p) * Int64(PAGE) + Int64(group * 16)
            tid = Int32(cute.arch.thread_idx()[0])
            # 16 records always start on a vector boundary, including 132-byte AoS.
            for bank in cutlass.range_constexpr(2):
                if cutlass.const_expr(bank == 0):
                    width, source, dest = record_bytes, mla, Int64(staged_mla.toint())
                else:
                    width, source, dest = Int32(132), idx, Int64(staged_index.toint())
                i = tid
                while i < width:
                    a, b, c, d = ld_global_nc_v4_u32(source + src * Int64(width) + Int64(i * 16))
                    st_global_v4_u32(dest + dst * Int64(width) + Int64(i * 16), a, b, c, d)
                    i += Int32(256)


class _GatherBms:
    """Gather parity-striped 256-token ERNIE BMS units (4 contiguous 64-token BMS pages + 256 index keys).

    Preserves all 4 x 4 = 16 block-mean headers per 256-token unit using strict ``Int64`` byte offsets.
    Negative ``pages[p]`` entries skip with zero dereference; ``page_count <= 0`` is a safe no-op.
    """

    def __init__(self, layout):
        if layout.content_fmt != "i4m":
            raise ValueError(f"_GatherBms requires i4m/i4m:i8 layout, got {layout.content_fmt!r}")
        page = mla_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS)
        self.page_stride_bytes = int(page.page_stride_bytes)
        if self.page_stride_bytes % 16 != 0:
            raise ValueError(f"BMS page_stride_bytes must be 16-byte aligned, got {self.page_stride_bytes}")
        self.page_v4 = self.page_stride_bytes // 16
        self.idx_page_bytes = KV_BMS_SEAL_ROWS * 132  # 8448 B = 528 * 16 B
        self.idx_v4 = self.idx_page_bytes // 16

    @cute.jit
    def __call__(
        self,
        mla0: cute.Pointer,
        mla1: cute.Pointer,
        idx0: cute.Pointer,
        idx1: cute.Pointer,
        pages: cute.Pointer,
        staged_mla: cute.Pointer,
        staged_index: cute.Pointer,
        page_count: Int32,
        stream: cuda.CUstream,
    ):
        if page_count > Int32(0):
            self.kernel(mla0, mla1, idx0, idx1, pages, staged_mla, staged_index).launch(
                grid=(page_count, 4, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        mla0: cute.Pointer,
        mla1: cute.Pointer,
        idx0: cute.Pointer,
        idx1: cute.Pointer,
        pages: cute.Pointer,
        staged_mla: cute.Pointer,
        staged_index: cute.Pointer,
    ):
        p, sub_page, _ = cute.arch.block_idx()
        physical = Int64(pages[Int64(p)])
        if physical >= Int64(0):
            odd = (physical & Int64(1)) != Int64(0)
            mla = Int64(mla1.toint()) if odd else Int64(mla0.toint())
            idx = Int64(idx1.toint()) if odd else Int64(idx0.toint())
            local_unit = physical >> Int64(1)
            src_page = local_unit * Int64(4) + Int64(sub_page)
            dst_page = Int64(p) * Int64(4) + Int64(sub_page)
            tid = Int32(cute.arch.thread_idx()[0])

            src_mla = mla + src_page * Int64(self.page_stride_bytes)
            dst_mla = Int64(staged_mla.toint()) + dst_page * Int64(self.page_stride_bytes)
            i = tid
            while i < Int32(self.page_v4):
                off = Int64(i) * Int64(16)
                a, b, c, d = ld_global_nc_v4_u32(src_mla + off)
                st_global_v4_u32(dst_mla + off, a, b, c, d)
                i += Int32(256)

            src_idx = idx + src_page * Int64(self.idx_page_bytes)
            dst_idx = Int64(staged_index.toint()) + dst_page * Int64(self.idx_page_bytes)
            j = tid
            while j < Int32(self.idx_v4):
                off = Int64(j) * Int64(16)
                a, b, c, d = ld_global_nc_v4_u32(src_idx + off)
                st_global_v4_u32(dst_idx + off, a, b, c, d)
                j += Int32(256)


class _Score(_Select):
    @cute.jit
    def _launch(self, query: cute.Pointer, weights: cute.Pointer, local_cache: cute.Pointer,
                positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                logits: cute.Pointer, tile_bounds: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                selected: cute.Pointer, prefix: cute.Pointer, rows: Int32, width: Int32,
                table_stride: Int32, offset: Int32, rank: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        extent = cutlass.min(width - offset, Int32(_SELECT_SUPER_CHUNK))
        tiles = (extent + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
        if cutlass.const_expr(live_rows_ptr is None):
            self.score_decode(query, weights, local_cache, positions, sequence_ids, pages,
                              logits, tile_bounds, values_alt, indices_alt, selected, prefix,
                              offset, extent, table_stride, rank).launch(
                                  grid=(tiles, rows, 1), block=(128, 1, 1), stream=stream)
        else:
            self.score_decode(query, weights, local_cache, positions, sequence_ids, pages,
                              logits, tile_bounds, values_alt, indices_alt, selected, prefix,
                              offset, extent, table_stride, rank, rows, live_rows_ptr).launch(
                                  grid=(tiles, rows, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, local_cache: cute.Pointer,
                 positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                 logits: cute.Pointer, tile_bounds: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                 selected: cute.Pointer, prefix: cute.Pointer, rows: Int32, width: Int32,
                 table_stride: Int32, offset: Int32, rank: Int32, stream: cuda.CUstream):
        extent = cutlass.min(width - offset, Int32(_SELECT_SUPER_CHUNK))
        tiles = (extent + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
        self.score_decode(query, weights, local_cache, positions, sequence_ids, pages,
                          logits, tile_bounds, values_alt, indices_alt, selected, prefix,
                          offset, extent, table_stride, rank).launch(
                              grid=(tiles, rows, 1), block=(128, 1, 1), stream=stream)


class _ScoreLive:
    def __init__(self, inner: _Score):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, local_cache: cute.Pointer,
                 positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                 logits: cute.Pointer, tile_bounds: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                 selected: cute.Pointer, prefix: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, width: Int32, table_stride: Int32, offset: Int32, rank: Int32,
                 stream: cuda.CUstream):
        self.inner._launch(query, weights, local_cache, positions, sequence_ids, pages,
                           logits, tile_bounds, values_alt, indices_alt, selected, prefix,
                           rows, width, table_stride, offset, rank, stream,
                           live_rows_ptr=live_rows_ptr)


class _Fold(_Select):
    @cute.jit
    def _launch(self, query: cute.Pointer, weights: cute.Pointer, cache0: cute.Pointer,
                cache1: cute.Pointer, positions: cute.Pointer, sequence_ids: cute.Pointer,
                pages: cute.Pointer, logits: cute.Pointer, tile_bounds: cute.Pointer, prefix: cute.Pointer,
                values: cute.Pointer, indices: cute.Pointer, values_alt: cute.Pointer,
                indices_alt: cute.Pointer, selected: cute.Pointer, lengths: cute.Pointer,
                rows: Int32, width: Int32, table_stride: Int32, offset: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        extent = cutlass.min(width - offset, Int32(_SELECT_SUPER_CHUNK))
        if cutlass.const_expr(live_rows_ptr is None):
            if offset == Int32(0):
                self.seed_select_8k(query, weights, cache0, sequence_ids, pages, logits,
                                    values_alt, indices_alt, selected, prefix, values, indices,
                                    extent, width, table_stride, Int32(self.DECODE_BK), cache1, tile_bounds).launch(
                                        grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
            else:
                self.update_bound(tile_bounds, prefix, selected, offset, extent).launch(
                    grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)
                self.fold_chunk_8k(query, weights, cache0, sequence_ids, pages, logits,
                                   values_alt, indices_alt, selected, prefix, values, indices, offset,
                                   extent, width, table_stride, cache1).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
            if offset + extent == width:
                self.union_sorted(positions, sequence_ids, pages, indices, selected, lengths,
                                  table_stride).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
        else:
            if offset == Int32(0):
                self.seed_select_8k(query, weights, cache0, sequence_ids, pages, logits,
                                    values_alt, indices_alt, selected, prefix, values, indices,
                                    extent, width, table_stride, Int32(self.DECODE_BK), cache1, tile_bounds,
                                    rows, live_rows_ptr).launch(
                                        grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
            else:
                self.update_bound(tile_bounds, prefix, selected, offset, extent, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)
                self.fold_chunk_8k(query, weights, cache0, sequence_ids, pages, logits,
                                   values_alt, indices_alt, selected, prefix, values, indices, offset,
                                   extent, width, table_stride, cache1, rows, live_rows_ptr).launch(
                                       grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
            if offset + extent == width:
                self.union_sorted(positions, sequence_ids, pages, indices, selected, lengths,
                                  table_stride, rows, live_rows_ptr).launch(
                                      grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, cache0: cute.Pointer,
                 cache1: cute.Pointer, positions: cute.Pointer, sequence_ids: cute.Pointer,
                 pages: cute.Pointer, logits: cute.Pointer, tile_bounds: cute.Pointer, prefix: cute.Pointer,
                 values: cute.Pointer, indices: cute.Pointer, values_alt: cute.Pointer,
                 indices_alt: cute.Pointer, selected: cute.Pointer, lengths: cute.Pointer,
                 rows: Int32, width: Int32, table_stride: Int32, offset: Int32, stream: cuda.CUstream):
        extent = cutlass.min(width - offset, Int32(_SELECT_SUPER_CHUNK))
        if offset == Int32(0):
            self.seed_select_8k(query, weights, cache0, sequence_ids, pages, logits,
                                values_alt, indices_alt, selected, prefix, values, indices,
                                extent, width, table_stride, Int32(self.DECODE_BK), cache1, tile_bounds).launch(
                                    grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
        else:
            self.update_bound(tile_bounds, prefix, selected, offset, extent).launch(
                grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)
            self.fold_chunk_8k(query, weights, cache0, sequence_ids, pages, logits,
                               values_alt, indices_alt, selected, prefix, values, indices, offset,
                               extent, width, table_stride, cache1).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
        if offset + extent == width:
            self.union_sorted(positions, sequence_ids, pages, indices, selected, lengths,
                              table_stride).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def update_bound(self, tile_bounds: cute.Pointer, prefix: cute.Pointer, selected: cute.Pointer,
                     offset: Int32, extent: Int32,
                     rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        live = cutlass.min(Int32(prefix[row]) - offset, extent)
        if live > Int32(0):
            valid_tiles = (live + Int32(self.DECODE_BK - 1)) // Int32(self.DECODE_BK)
            tiles_per_chunk: cutlass.Constexpr = _SELECT_SUPER_CHUNK // self.DECODE_BK
            bound = Float32(0)
            for i in cutlass.range_constexpr(tiles_per_chunk // 32):
                tile = lane + Int32(i * 32)
                if tile < valid_tiles:
                    bound = fmax_f32(bound, Float32(tile_bounds[row * Int64(tiles_per_chunk) + Int64(tile)]))
            for shift in cutlass.range_constexpr(5):
                bound = fmax_f32(bound, Float32(cute.arch.shuffle_sync_bfly(bound, offset=1 << shift)))
            if lane == Int32(0):
                # Duel 9 stores the cumulative nonnegative contribution bound
                # after min, max_abs and extra_count in the selected row tail.
                address = Int64(selected.toint()) + (row * Int64(UNION) + Int64(TOPK + 3)) * Int64(4)
                st_global_f32(address, fmax_f32(ld_global_nc_f32(address), bound))


class _FoldLive:
    def __init__(self, inner: _Fold):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, cache0: cute.Pointer,
                 cache1: cute.Pointer, positions: cute.Pointer, sequence_ids: cute.Pointer,
                 pages: cute.Pointer, logits: cute.Pointer, tile_bounds: cute.Pointer, prefix: cute.Pointer,
                 values: cute.Pointer, indices: cute.Pointer, values_alt: cute.Pointer,
                 indices_alt: cute.Pointer, selected: cute.Pointer, lengths: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, width: Int32, table_stride: Int32,
                 offset: Int32, stream: cuda.CUstream):
        self.inner._launch(query, weights, cache0, cache1, positions, sequence_ids, pages,
                           logits, tile_bounds, prefix, values, indices, values_alt, indices_alt,
                           selected, lengths, rows, width, table_stride, offset, stream,
                           live_rows_ptr=live_rows_ptr)


class _Partition:
    @cute.jit
    def _launch(self, selected: cute.Pointer, lengths: cute.Pointer,
                selected0: cute.Pointer, lengths0: cute.Pointer, selected1: cute.Pointer,
                lengths1: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(selected, lengths, selected0, lengths0, selected1, lengths1).launch(
                grid=(rows, 2, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(selected, lengths, selected0, lengths0, selected1, lengths1,
                        rows, live_rows_ptr).launch(
                grid=(rows, 2, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, selected: cute.Pointer, lengths: cute.Pointer,
                 selected0: cute.Pointer, lengths0: cute.Pointer, selected1: cute.Pointer,
                 lengths1: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(selected, lengths, selected0, lengths0, selected1, lengths1).launch(
            grid=(rows, 2, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, selected: cute.Pointer, lengths: cute.Pointer,
               selected0: cute.Pointer, lengths0: cute.Pointer, selected1: cute.Pointer, lengths1: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        r, rank, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(r) >= load_live_rows(rows, live_rows_ptr):
                _exit_thread()
        base = Int64(r) * Int64(UNION)
        length = Int32(lengths[Int64(r)])
        lane = Int32(cute.arch.thread_idx()[0])
        dest = selected0 if rank == Int32(0) else selected1
        count = Int32(0)
        for batch in cutlass.range((UNION + 31) // 32, unroll=1):
            col = Int32(batch * 32) + lane
            slot = Int32(selected[base + Int64(col)]) if col < length else Int32(-1)
            keep = Int32(0)
            if slot >= Int32(0):
                keep = Int32((slot // Int32(PAGE)) % Int32(2) == rank)
            mask = ballot_sync(keep)
            if keep != Int32(0):
                local = slot // Int32(2 * PAGE) * Int32(PAGE) + slot % Int32(PAGE)
                dest[base + Int64(count + Int32(popc_u32(mask & lanemask_lt())))] = local
            count += Int32(popc_u32(mask))
        if lane == Int32(0):
            if rank == Int32(0):
                lengths0[Int64(r)] = count
            else:
                lengths1[Int64(r)] = count
        col = count + lane
        while col < Int32(UNION):
            dest[base + Int64(col)] = Int32(-1)
            col += Int32(32)


class _PartitionLive:
    def __init__(self, inner: _Partition):
        self.inner = inner

    @cute.jit
    def __call__(self, selected: cute.Pointer, lengths: cute.Pointer,
                 selected0: cute.Pointer, lengths0: cute.Pointer, selected1: cute.Pointer,
                 lengths1: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(selected, lengths, selected0, lengths0, selected1, lengths1,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _Partial:
    def __init__(self, layout):
        self.attn = _Attention(layout, sinkless=True)
        self.merge = Ernie55SplitMerge(heads=HEADS, max_splits=DEFAULT_MLA_MAX_SPLITS,
                                       split_chunk=DEFAULT_MLA_SPLIT_CHUNK, is_hca=False,
                                       partial_fmt=DEFAULT_MLA_PARTIAL_FMT, sinkless=True)
        _, self.acc_bytes, _ = scratch_per_row_bytes(HEADS, 512, DEFAULT_MLA_MAX_SPLITS, DEFAULT_MLA_PARTIAL_FMT)

    @cute.jit
    def _launch(self, query: cute.Pointer, cache: cute.Pointer, selected: cute.Pointer,
                lengths: cute.Pointer, latent: cute.Pointer, lse: cute.Pointer, scratch: cute.Pointer,
                rows: Int32, device_sm_count: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(self.attn.is_bms):
            if rows > Int32(0):
                base = Int64(scratch.toint())
                acc = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
                stats = cute.make_ptr(Float32, base + Int64(rows) * Int64(self.acc_bytes), cute.AddressSpace.gmem, assumed_align=16)
                # The sink argument is eliminated statically from both kernels.
                self.attn._launch(query, cache, selected, lengths, lse, latent, lse, acc, stats,
                                  rows, device_sm_count, stream, live_rows_ptr=live_rows_ptr)
                self.merge._launch(acc, stats, lengths, lse, latent, lse, rows, device_sm_count, stream,
                                   live_rows_ptr=live_rows_ptr)
        else:
            base = Int64(scratch.toint())
            acc = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
            stats = cute.make_ptr(Float32, base + Int64(rows) * Int64(self.acc_bytes), cute.AddressSpace.gmem, assumed_align=16)
            # The sink argument is eliminated statically from both kernels.
            self.attn._launch(query, cache, selected, lengths, lse, latent, lse, acc, stats,
                              rows, device_sm_count, stream, live_rows_ptr=live_rows_ptr)
            self.merge._launch(acc, stats, lengths, lse, latent, lse, rows, device_sm_count, stream,
                               live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, query: cute.Pointer, cache: cute.Pointer, selected: cute.Pointer,
                 lengths: cute.Pointer, latent: cute.Pointer, lse: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, device_sm_count: Int32, stream: cuda.CUstream):
        if cutlass.const_expr(self.attn.is_bms):
            if rows > Int32(0):
                base = Int64(scratch.toint())
                acc = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
                stats = cute.make_ptr(Float32, base + Int64(rows) * Int64(self.acc_bytes), cute.AddressSpace.gmem, assumed_align=16)
                # The sink argument is eliminated statically from both kernels.
                self.attn(query, cache, selected, lengths, lse, latent, lse, acc, stats, rows, device_sm_count, stream)
                self.merge(acc, stats, lengths, lse, latent, lse, rows, device_sm_count, stream)
        else:
            base = Int64(scratch.toint())
            acc = cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16)
            stats = cute.make_ptr(Float32, base + Int64(rows) * Int64(self.acc_bytes), cute.AddressSpace.gmem, assumed_align=16)
            # The sink argument is eliminated statically from both kernels.
            self.attn(query, cache, selected, lengths, lse, latent, lse, acc, stats, rows, device_sm_count, stream)
            self.merge(acc, stats, lengths, lse, latent, lse, rows, device_sm_count, stream)


class _PartialLive:
    def __init__(self, inner: _Partial):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, cache: cute.Pointer, selected: cute.Pointer,
                 lengths: cute.Pointer, latent: cute.Pointer, lse: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, device_sm_count: Int32, stream: cuda.CUstream):
        self.inner._launch(query, cache, selected, lengths, latent, lse, scratch,
                           rows, device_sm_count, stream, live_rows_ptr=live_rows_ptr)


def compile_ernie55_context_scatter_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _Scatter()
    launch = _ScatterLive(inner) if live_rows else inner
    return _compile(launch, "context_scatter", (
        _op("packed_mla", U, "[rows,mla_record_bytes]"), _op("packed_index", U, "[rows,132]"),
        _op("slots", I, "[rows]"), _op("mla0", U, "[local_tokens,mla_record_bytes]", "inout"),
        _op("mla1", U, "[local_tokens,mla_record_bytes]", "inout"),
        _op("idx0", U, "[local_tokens,132]", "inout"), _op("idx1", U, "[local_tokens,132]", "inout")),
        scalars=("rows", "mla_record_bytes"), geometry={"page_rows": PAGE, "index_record_bytes": 132},
        live_rows=live_rows)


def compile_ernie55_context_gather_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if live_rows:
        raise ValueError("ernie55_context_gather is page-staged prefill only and does not support live_rows")
    return _compile(_Gather(), "context_gather", (
        Operand("mla0", U, "[local_tokens,record_bytes]"), Operand("mla1", U, "[local_tokens,record_bytes]"),
        Operand("idx0", U, "[local_tokens,132]"), Operand("idx1", U, "[local_tokens,132]"),
        _op("pages", I, "[page_count]"), Operand("staged_mla", U, "[page_count,256,record_bytes]", "out"),
        Operand("staged_index", U, "[page_count,256,132]", "out")), scalars=("page_count", "record_bytes"),
        geometry={"page_rows": PAGE, "index_record_bytes": 132})


def compile_ernie55_context_gather_bms_aot(*, kind, live_rows: bool = False):
    """Compile ERNIE-5.5 ContextSplit BMS page gather carrying all 4 x 272 B headers per 64-token page."""
    _validate_live_rows(live_rows)
    if live_rows:
        raise ValueError("ernie55_context_gather_* is page-staged prefill only and does not support live_rows")
    kind = canonical_mla_kv_cache(kind)
    layout, _, _ = _cache_kind(kind)
    if layout.content_fmt != "i4m":
        raise ValueError(f"compile_ernie55_context_gather_bms_aot requires i4m/i4m:i8, got {kind!r}")
    page = mla_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS)
    geometry = _bms_geometry_fields(layout, mode="context_gather")
    geometry.update({
        "unit_rows": PAGE,
        "pages_per_unit": 4,
        "unit_stride_bytes": 4 * page.page_stride_bytes,
        "index_record_bytes": 132,
    })
    return _compile(
        _GatherBms(layout),
        "context_gather_" + mla_kv_cache_tag(layout),
        (
            Operand("mla0", U, f"[local_pages,{page.page_stride_bytes}]"),
            Operand("mla1", U, f"[local_pages,{page.page_stride_bytes}]"),
            Operand("idx0", U, "[local_tokens,132]"),
            Operand("idx1", U, "[local_tokens,132]"),
            _op("pages", I, "[page_count]"),
            Operand("staged_mla", U, f"[page_count,4,{page.page_stride_bytes}]", "out"),
            Operand("staged_index", U, "[page_count,256,132]", "out"),
        ),
        scalars=("page_count",),
        geometry=geometry,
        key=("bms_gather", kind),
    )


def _selector_geometry():
    return {"heads": HEADS, "page_rows": PAGE, "topk": TOPK, "window": WINDOW, "union": UNION,
            "score_chunk": SELECT_CHUNK, "super_chunk": _SELECT_SUPER_CHUNK,
            "max_rows": 64, "index_record_bytes": 132, "band_cap": _SELECT_BAND_CAP, "extra_cap": _SELECT_EXTRA_CAP}


def compile_ernie55_context_score_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _Score(parity=True)
    launch = _ScoreLive(inner) if live_rows else inner
    return _compile(launch, "context_score", (
        _op("query", BF, "[rows,64,128]"), _op("weights", FP, "[rows,64]"),
        _op("local_cache", U, "[local_tokens,132]"), _op("positions", I, "[rows]"),
        _op("sequence_ids", I, "[rows]"), _op("pages", I, "[sequences,table_stride]"),
        _op("logits", FP, "[rows,2048]", "inout"), _op("tile_bounds", FP, "[rows,128]", "inout"),
        _op("values_alt", FP, "[rows,2048]", "inout"),
        _op("indices_alt", I, "[rows,2048]", "inout"), _op("selected", I, "[rows,2176]", "inout"),
        _op("prefix", I, "[rows]", "inout")),
        scalars=("rows", "width", "table_stride", "offset", "rank"), geometry=_selector_geometry(),
        live_rows=live_rows)


def compile_ernie55_context_fold_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _Fold(parity=True)
    launch = _FoldLive(inner) if live_rows else inner
    return _compile(launch, "context_fold", (
        _op("query", BF, "[rows,64,128]"), _op("weights", FP, "[rows,64]"),
        _op("cache0", U, "[local_tokens,132]"), _op("cache1", U, "[local_tokens,132]"),
        _op("positions", I, "[rows]"), _op("sequence_ids", I, "[rows]"),
        _op("pages", I, "[sequences,table_stride]"), _op("logits", FP, "[rows,2048]"),
        _op("tile_bounds", FP, "[rows,128]"),
        _op("prefix", I, "[rows]"), _op("values", FP, "[rows,2048]", "inout"),
        _op("indices", I, "[rows,2048]", "inout"), _op("values_alt", FP, "[rows,2048]", "inout"),
        _op("indices_alt", I, "[rows,2048]", "inout"), _op("selected", I, "[rows,2176]", "inout"),
        _op("lengths", I, "[rows]", "out")),
        scalars=("rows", "width", "table_stride", "offset"), geometry=_selector_geometry(),
        live_rows=live_rows)


def compile_ernie55_context_partition_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _Partition()
    launch = _PartitionLive(inner) if live_rows else inner
    return _compile(launch, "context_partition", (
        _op("selected", I, "[rows,2176]"), _op("lengths", I, "[rows]"),
        _op("selected0", I, "[rows,2176]", "out"), _op("lengths0", I, "[rows]", "out"),
        _op("selected1", I, "[rows,2176]", "out"), _op("lengths1", I, "[rows]", "out")),
        geometry={"page_rows": PAGE, "union": UNION}, live_rows=live_rows)


def compile_ernie55_context_partial_aot(*, kind, live_rows: bool = False):
    _validate_live_rows(live_rows)
    kind = canonical_mla_kv_cache(kind)
    layout, dtype, shape = _cache_kind(kind)
    per_row, _, _ = scratch_per_row_bytes(HEADS, 512, DEFAULT_MLA_MAX_SPLITS, DEFAULT_MLA_PARTIAL_FMT)
    inner = _Partial(layout)
    launch = _PartialLive(inner) if live_rows else inner
    geometry = {
        "heads": HEADS, "max_rows": 64, "kv_cache": kind, "record_bytes": layout.record_bytes,
        "max_splits": DEFAULT_MLA_MAX_SPLITS, "split_chunk": DEFAULT_MLA_SPLIT_CHUNK,
        "runtime_sm_count": True, "partial_fmt": DEFAULT_MLA_PARTIAL_FMT, "lse_base": 2, "has_sink": False,
    }
    if layout.content_fmt == "i4m":
        geometry.update(_bms_geometry_fields(layout, mode="partial"))
    return _compile(launch, "context_partial_" + mla_kv_cache_tag(layout), (
        _op("query", BF, "[rows,64,576]"), _op("cache", dtype, shape), _op("selected", I, "[rows,2176]"),
        _op("lengths", I, "[rows]"), _op("latent", BF, "[rows,64,512]", "out"), _op("lse", FP, "[rows,64]", "out"),
        Operand("scratch", U, "[scratch_bytes]", "scratch")), scalars=("rows", "device_sm_count"),
        geometry=geometry,
        key=(kind,), scratch={"scratch": lambda rows: int(rows) * per_row}, live_rows=live_rows)


def compile_ernie55_context_combine_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _Combine(HEADS, True)
    launch = _CombineLive(inner) if live_rows else inner
    return _compile(launch, "context_combine", (
        _op("o0", BF, "[rows,64,512]"), _op("l0", FP, "[rows,64]"),
        _op("o1", BF, "[rows,64,512]"), _op("l1", FP, "[rows,64]"),
        _op("sink", FP, "[64]"), _op("out", BF, "[rows,64,512]", "out")),
        geometry={"heads": HEADS, "has_sink": True}, live_rows=live_rows)
