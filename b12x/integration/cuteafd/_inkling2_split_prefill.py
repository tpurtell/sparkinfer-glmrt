"""Bounded native i4 prefill. Recycle one wave of FP32 split partials in stream order."""
from __future__ import annotations

from functools import lru_cache

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr

from b12x._lib.intrinsics import (
    ld_shared_v4_u32, shared_ptr_to_u32, st_global_f32, st_global_v2_f32, st_global_v4_u32,
)
from b12x.attention.paged._selected_forward import _cp_async_load_128b_zfill
from ._gqa_warp_verify import finalize_scale_m0_warp
from ._inkling2_kernels import DEEP_WORKERS, PREFILL_STRIPES as STRIPES, InklingSplitMerge, _private_slot
from ._inkling2_mini_prefill import (
    InklingM128IntPrefill, _BF16_PLANE_BYTES, _REL_STAGE, _THREADS, _TILE_N,
    _apply_bias_and_mask, _cp_async_rel_tile, _finalize_and_store_output, _load_q_regs,
    _online_softmax_bf16, _prefetch_int_paged_kv_256, _pv_bf16_rs_swiz,
    _qk_bf16_swiz, _widen_store_int_kv_256,
)

WAVE_ROWS = 128
_WORKERS = 32
_PANEL_BYTES = 2 * _BF16_PLANE_BYTES


def stripe_rows(max_splits: int) -> int:
    # Never own more than 4096 FP32 (row, split) cells per head.
    return WAVE_ROWS if max_splits <= 32 else WAVE_ROWS // 2


def full_pitch_rows(max_splits: int) -> int:
    """Rows whose complete split queues fit in the two parallel slabs."""
    return stripe_rows(max_splits) * STRIPES * (max_splits // 4) // max_splits


def panel_pages(max_splits: int, split_chunk: int, group: int) -> int:
    """Use only the private FP32 output slab, and only if every row is shallow."""
    private_cells = (stripe_rows(max_splits) // 2) * max_splits
    pages_fit = private_cells * group * 128 * 4 // _PANEL_BYTES
    shallow_pages = (max_splits // 4) * split_chunk // _TILE_N
    return min(pages_fit, shallow_pages)


@lru_cache(maxsize=8)
def _storage(rel_bytes: int, pos_cap: int):
    class Storage:
        pass

    Storage.__annotations__ = {
        "sk": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _BF16_PLANE_BYTES], 128],
        "sv": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _BF16_PLANE_BYTES], 128],
        "sq": cute.struct.Align[cute.struct.MemRange[Uint32, _THREADS * 32], 128],
        "s_rel": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, rel_bytes], 128],
        "token_pos": cute.struct.Align[cute.struct.MemRange[Int64, pos_cap], 16],
    }
    return cute.struct(Storage)


class InklingSplitPrefill(InklingM128IntPrefill):
    """Each stripe has disjoint queues for parallel splits and CTA-private runs."""

    def __init__(self, *, split_chunk: int, **kwargs):
        super().__init__(**kwargs)
        if not self.paged_i4 or split_chunk <= 0:
            raise ValueError("bounded split prefill requires paged i4 and a positive chunk")
        self.split_chunk = int(split_chunk)
        self.reducer = InklingSplitMerge(heads=self.heads, split_chunk=self.split_chunk, per_row_splits=True)

    def key(self):
        return (*super().key(), "dual_queue_panel_local_v3", WAVE_ROWS, STRIPES, DEEP_WORKERS, _WORKERS, self.split_chunk)

    @cute.jit
    def _splits(self, position: Int64, depth: Int32) -> Int32:
        n = (position + Int64(self.split_chunk)) // Int64(self.split_chunk)
        n = cutlass.select_(n > Int64(0), n, Int64(1))
        return Int32(cutlass.select_(n < Int64(depth), n, Int64(depth)))

    @cute.kernel
    def check_panel(self, positions: cute.Pointer, seq_first: cute.Pointer, table_indices: cute.Pointer,
                    state: cute.Pointer, rows: Int32, table_stride: Int32, capacity: Int32,
                    workers: Int32, tile_rows: Int32, cells: Int32, depth: Int32):
        # One stream-ordered decision for the entire launch. Any private run
        # in any tile would overwrite the panel needed by subsequent tiles.
        tid = Int32(cute.arch.thread_idx()[0])
        first = Int64(positions[Int64(0)])
        table = Int32(table_indices[Int64(0)])
        limit = cutlass.select_(capacity < table_stride, capacity, table_stride)
        valid = (first >= Int64(0)) & (first <= Int64(limit) * Int64(_TILE_N) - Int64(rows))
        for i in cutlass.range(tid, rows, _THREADS, unroll=1):
            valid = (valid & (Int32(seq_first[Int64(i)]) == Int32(0))
                     & (Int32(table_indices[Int64(i)]) == table)
                     & (Int64(positions[Int64(i)]) == first + Int64(i)))
        allocator = cutlass.utils.SmemAllocator()
        votes = allocator.allocate_tensor(element_type=Int32, layout=cute.make_layout((_THREADS // 32,)),
                                          byte_alignment=16)
        unanimous = cute.arch.vote_all_sync(valid)
        if (tid & Int32(31)) == Int32(0):
            votes[tid >> Int32(5)] = cutlass.select_(unanimous, Int32(1), Int32(0))
        cute.arch.sync_threads()
        if tid == Int32(0):
            enabled = Int32(1)
            for warp in cutlass.range_constexpr(_THREADS // 32):
                enabled = enabled & Int32(votes[warp])
            state[Int64(0)] = enabled
            # On complete chunks starting at zero, group g has weight
            # 1 + g // groups_per_chunk. Fit an integral number of resident
            # waves, leaving the final group intact for the next launch.
            budget = Int32(0)
            chunks = rows // Int32(self.split_chunk)
            groups = Int32((self.split_chunk + self.max_tokens - 1) // self.max_tokens)
            if ((enabled != Int32(0)) & (first == Int64(0)) & (rows <= Int32(65535))
                    & (workers > Int32(0)) & (rows % tile_rows == Int32(0))
                    & (rows % Int32(self.split_chunk) == Int32(0)) & (chunks <= depth)):
                limit = cells // Int32(self.max_tokens)
                limit = cutlass.select_(limit < Int32(WAVE_ROWS), limit, Int32(WAVE_ROWS))
                waves = (limit * Int32(self.kv_heads)) // workers
                slots = (waves * workers) // Int32(self.kv_heads)
                # A non-final launch can waste at most chunks-1 slots.
                # Use the original panel schedule unless all jobs fit.
                total = groups * (chunks * (chunks + Int32(1)) // Int32(2))
                if (slots - chunks + Int32(1)) * (rows // tile_rows) >= total:
                    budget = slots
            state[Int64(1)] = budget
            state[Int64(2)] = Int32(0)
            state[Int64(3)] = chunks * groups

    @cute.kernel
    def expand_panel(self, cache: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                     table_indices: cute.Pointer, table_stride: Int32, rows: Int32,
                     state: cute.Pointer, panel: cute.Pointer):
        x, y, _ = cute.arch.block_idx()
        page_idx = Int32(x)
        kv_head = Int32(y)
        hi = Int64(positions[Int64(rows) - Int64(1)])
        allocator = cutlass.utils.SmemAllocator()
        buf = allocator.allocate_tensor(element_type=Uint32, layout=cute.make_layout((_PANEL_BYTES // 4,)),
                                        byte_alignment=128)
        if (Int32(state[Int64(0)]) != Int32(0)) & (Int64(page_idx) * Int64(_TILE_N) <= hi):
            sk = shared_ptr_to_u32(buf.iterator)
            table = Int64(table_indices[Int64(0)]) * Int64(table_stride)
            self._unpack_page(page_table, table, Int64(cache.toint()), kv_head, page_idx, hi,
                              sk, sk + Int32(_BF16_PLANE_BYTES))
            cute.arch.sync_threads()
            # Keep the exact swizzle consumed by ldmatrix. Contiguous 16-byte
            # copies to either shared stage then require no address permutation.
            dst = Int64(panel.toint()) + (Int64(page_idx) * Int64(self.kv_heads) + Int64(kv_head)) * Int64(_PANEL_BYTES)
            tid = Int32(cute.arch.thread_idx()[0])
            for i in cutlass.range_constexpr(_PANEL_BYTES // (16 * _THREADS)):
                off = (tid + Int32(i * _THREADS)) * Int32(16)
                st_global_v4_u32(dst + Int64(off), *ld_shared_v4_u32(sk + off))

    @cute.jit
    def _copy_panel(self, panel: cute.Pointer, kv_head: Int32, page_idx: Int32, hi: Int64,
                    sk: Int32, sv: Int32):
        tid = Int32(cute.arch.thread_idx()[0])
        k0 = Int64(page_idx) * Int64(_TILE_N)
        src = Int64(panel.toint()) + (Int64(page_idx) * Int64(self.kv_heads) + Int64(kv_head)) * Int64(_PANEL_BYTES)
        for i in cutlass.range_constexpr(_BF16_PLANE_BYTES // (16 * _THREADS)):
            off = (tid + Int32(i * _THREADS)) * Int32(16)
            size = cutlass.select_(k0 + Int64(off >> Int32(8)) <= hi, Int32(16), Int32(0))
            _cp_async_load_128b_zfill(sk + off, src + Int64(off), size)
            _cp_async_load_128b_zfill(sv + off, src + Int64(_BF16_PLANE_BYTES) + Int64(off), size)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def plan(self, positions: cute.Pointer, seq_first: cute.Pointer, jobs: cute.Pointer,
             origin: Int32, tile_rows: Int32, width: Int32, pitch: Int32, depth: Int32,
             checked: Int32, state: cute.Pointer):
        stripe = Int32(cute.arch.block_idx()[0])
        budget = Int32(0)
        if checked != Int32(0):
            budget = Int32(state[Int64(1)])
        if budget > Int32(0):
            if stripe == Int32(0):
                self._plan_panel(state, jobs, budget)
        else:
            self._plan_queue(positions, seq_first, jobs, origin, tile_rows, width, pitch, depth, stripe)

    @cute.jit
    def _plan_panel(self, state: cute.Pointer, jobs: cute.Pointer, budget: Int32):
        # One thread per candidate M128 group. Compute the exclusive
        # prefix of all preceding split counts from the triangular sum.
        tid = Int32(cute.arch.thread_idx()[0])
        begin = Int32(state[Int64(2)])
        end = Int32(state[Int64(3)])
        cute.arch.sync_threads()  # all warps read begin before the cursor advances
        per_chunk = Int32((self.split_chunk + self.max_tokens - 1) // self.max_tokens)
        chunk = (begin + tid) // per_chunk
        inner = (begin + tid) % per_chunk
        count = chunk + Int32(1)
        prior = begin // per_chunk
        base = per_chunk * prior * (prior + Int32(1)) // Int32(2)
        base = base + (begin % per_chunk) * (prior + Int32(1))
        slot = per_chunk * chunk * count // Int32(2) + inner * count - base
        if (tid == Int32(0)) & (begin == end):
            jobs[Int64(0)] = Int32(0)
            jobs[Int64(1)] = Int32(0)
        if (begin + tid < end) & (slot + count <= budget):
            # Two header words, then budget compute descriptors indexed
            # by split, then at most budget merge descriptors by group.
            row = chunk * Int32(self.split_chunk) + inner * Int32(self.max_tokens)
            word = row | (count << Int32(16))
            jobs[Int64(2) + Int64(budget + tid)] = word | (slot << Int32(24))
            for part in cutlass.range(count, unroll=1):
                jobs[Int64(2) + Int64(slot + part)] = word | (part << Int32(24))
            next_count = count + cutlass.select_(inner + Int32(1) == per_chunk, Int32(1), Int32(0))
            if (begin + tid + Int32(1) == end) | (slot + count + next_count > budget):
                jobs[Int64(0)] = slot + count
                jobs[Int64(1)] = tid + Int32(1)
                state[Int64(2)] = begin + tid + Int32(1)

    @cute.jit
    def _plan_queue(self, positions: cute.Pointer, seq_first: cute.Pointer, jobs: cute.Pointer,
                    origin: Int32, tile_rows: Int32, width: Int32, pitch: Int32, depth: Int32, stripe: Int32):
        offset = stripe * width
        rows = Int32(cutlass.select_(tile_rows - offset < width, tile_rows - offset, width))
        capacity = width * cutlass.select_(pitch > Int32(0), pitch, Int32(1))
        start = Int64(stripe * (capacity + Int32(1)))
        allocator = cutlass.utils.SmemAllocator()
        spans = allocator.allocate_tensor(element_type=Int32, layout=cute.make_layout((WAVE_ROWS,)),
                                          byte_alignment=16)
        row = Int32(cute.arch.thread_idx()[0])
        weight = Int32(0)
        count = Int32(0)
        if row < rows:
            first = Int32(seq_first[Int64(offset + row)])
            count = self._splits(positions[Int64(offset + row)], depth)
            group = cutlass.select_(count > pitch, width // Int32(2 * STRIPES * DEEP_WORKERS),
                                    Int32(self.max_tokens))
            # A stripe cannot consume the preceding stripe's unfinished
            # group. Restart its shallow tiles here instead of spending two
            # CTAs on the same clipped group. Keep deep slot ownership.
            begin = origin + offset
            anchor = first
            if (count <= pitch) & (first < begin):
                anchor = begin
            boundary = ((begin + row - anchor) % group) == Int32(0)
            if row > Int32(0):
                boundary = (boundary | (Int32(seq_first[Int64(offset + row - 1)]) != first)
                            | (self._splits(positions[Int64(offset + row - 1)], depth) != count))
            if (row == Int32(0)) | boundary:
                weight = cutlass.select_(count > pitch, Int32(65536), count)
        # Independent prefix sums in the low and high halves. No carry
        # is possible with at most 128 rows and 64 parallel splits.
        spans[row] = weight
        cute.arch.sync_threads()
        prefix = Int32(spans[row])
        for i in cutlass.range_constexpr(7):
            step = Int32(1 << i)
            if row >= step:
                prefix = prefix + Int32(spans[row - step])
            cute.arch.sync_threads()
            spans[row] = prefix
            cute.arch.sync_threads()
        if row == Int32(WAVE_ROWS - 1):
            jobs[start] = prefix
        if weight > Int32(0):
            end = row + Int32(1)
            more = Int32(1)
            while (end < rows) & (more != Int32(0)):
                more = cutlass.select_(Int32(spans[end]) == prefix, Int32(1), Int32(0))
                end = end + more
            # Each shallow row needs at most pitch words. A deep run
            # needs one word, written from the other end of the queue.
            word = row | ((end - row) << Int32(7)) | (count << Int32(15))
            if count > pitch:
                jobs[start + Int64(capacity + Int32(1) - (prefix >> Int32(16)))] = word
            else:
                for part in cutlass.range(count, unroll=1):
                    jobs[start + Int64((prefix & Int32(65535)) - count + part + Int32(1))] = word | (part << Int32(22))

    @cute.kernel
    def pooled_compute(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                       seq_first: cute.Pointer, page_table: cute.Pointer, table_indices: cute.Pointer,
                       rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer, table_stride: Int32,
                       partial_out: cute.Pointer, partial_lse: cute.Pointer, rows: Int32, depth: Int32):
        # A pooled request fits two warps and has no private runs. Rebuild
        # just this worker's slice of the queue locally on every replay.
        # Even at 64 splits there are at most 64 * 64 / 32 jobs per worker.
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(_storage(self.rel_tile_bytes, self.token_pos_cap))
        queue = allocator.allocate_tensor(element_type=Int32, layout=cute.make_layout((128,)), byte_alignment=16)
        meta = allocator.allocate_tensor(element_type=Int32, layout=cute.make_layout((4,)), byte_alignment=16)
        x = Int32(cute.arch.block_idx()[0])
        worker = x // Int32(self.kv_heads)
        kv_head = x % Int32(self.kv_heads)
        row = Int32(cute.arch.thread_idx()[0])
        lane = row & Int32(31)
        warp = row >> Int32(5)
        # Each warp checks the same immutable metadata. For one contiguous
        # sequence wholly inside split zero, every max_tokens interval is
        # exactly one job. No queue, CTA scan, or token_pos staging needed.
        # full_pitch_rows <= 64 and max_tokens >= 2, so one job per worker
        # suffices. Page boundaries are still handled by the native KV loop.
        first_pos = Int64(positions[Int64(0)])
        regular = (first_pos >= Int64(0)) & (first_pos <= Int64(self.split_chunk) - Int64(rows))
        for half in cutlass.range_constexpr(2):
            i = lane + Int32(32 * half)
            if i < rows:
                regular = (regular & (Int32(seq_first[Int64(i)]) == Int32(0))
                           & (Int64(positions[Int64(i)]) == first_pos + Int64(i)))
        if Uint32(cute.arch.vote_ballot_sync(regular)) == Uint32(0xFFFFFFFF):
            start = worker * Int32(self.max_tokens)
            if start < rows:
                left = rows - start
                live = cutlass.select_(left < Int32(self.max_tokens), left, Int32(self.max_tokens))
                self._run_group(storage, kv_head, Int64(start), live, Int32(0), Int32(1), depth,
                                q, cache, positions, page_table, table_indices, rel, sinks, out,
                                table_stride, partial_out, partial_lse, contiguous_first=first_pos + Int64(start))
        else:
            weight = Int32(0)
            prefix = Int32(0)
            if row < Int32(64):
                if row < rows:
                    first = Int32(seq_first[Int64(row)])
                    count = self._splits(positions[Int64(row)], depth)
                    anchor = cutlass.select_(first < Int32(0), Int32(0), first)
                    boundary = ((row - anchor) % Int32(self.max_tokens)) == Int32(0)
                    if row > Int32(0):
                        boundary = (boundary | (Int32(seq_first[Int64(row - 1)]) != first)
                                    | (self._splits(positions[Int64(row - 1)], depth) != count))
                    if (row == Int32(0)) | boundary:
                        weight = count
                starts = cute.arch.vote_ballot_sync(weight != Int32(0))
                prefix = weight
                for stage in cutlass.range_constexpr(5):
                    off = 1 << stage
                    prev = Int32(cute.arch.shuffle_sync_up(prefix, offset=off, mask_and_clamp=0))
                    if lane >= Int32(off):
                        prefix += prev
                if lane == Int32(31):
                    meta[warp] = prefix
                    meta[warp + Int32(2)] = Int32(starts)
            cute.arch.sync_threads()
            lower = Int32(meta[0])
            total = lower + Int32(meta[1])
            if weight > Int32(0):
                # First set bit strictly after this row, or the end of the
                # request. popc(lsb - 1) gives 32 for an empty half.
                later = Uint32(0xFFFFFFFF) << lane.to(Uint32)
                later = later << Uint32(1)
                lo = Uint32(meta[2]) & later
                hi = Uint32(meta[3])
                if warp != Int32(0):
                    prefix += lower
                    lo = Uint32(0)
                    hi = hi & later
                end = Int32(cute.arch.popc((lo & (Uint32(0) - lo)) - Uint32(1)))
                if lo == Uint32(0):
                    end += Int32(cute.arch.popc((hi & (Uint32(0) - hi)) - Uint32(1)))
                live = cutlass.select_(end < rows, end, rows) - row
                # Same descending queue order as _run_queue. Each interval
                # owns exactly its congruent ranks, including a possible wrap.
                begin = total - prefix
                delta = (worker - begin) & Int32(_WORKERS - 1)
                for j in cutlass.range(delta, weight, _WORKERS, unroll=1):
                    part = weight - Int32(1) - j
                    queue[(begin + j) // Int32(_WORKERS)] = (
                        row | (live << Int32(7)) | (weight << Int32(15)) | (part << Int32(22)))
            cute.arch.sync_threads()
            for task in cutlass.range(worker, total, _WORKERS, unroll=1):
                word = Int32(queue[task // Int32(_WORKERS)])
                start = word & Int32(127)
                live = (word >> Int32(7)) & Int32(255)
                stride = (word >> Int32(15)) & Int32(127)
                part = word >> Int32(22)
                src = Int64(start) * Int64(self.heads)
                at = src * Int64(depth)
                self._run_group(storage, kv_head, Int64(0), live, part, stride, depth,
                                q + src * Int64(128), cache, positions + Int64(start), page_table,
                                table_indices + Int64(start), rel + src * Int64(self.extent), sinks + src,
                                out + src * Int64(128), table_stride, partial_out + at * Int64(128),
                                partial_lse + at)
                cute.arch.sync_threads()

    @cute.kernel
    def compute(self, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                page_table: cute.Pointer, table_indices: cute.Pointer, rel: cute.Pointer,
                sinks: cute.Pointer, out: cute.Pointer, table_stride: Int32,
                partial_out: cute.Pointer, partial_lse: cute.Pointer, jobs: cute.Pointer,
                width: Int32, pitch: Int32, depth: Int32, rows: Int32, checked: Int32,
                state: cute.Pointer, panel: cute.Pointer, origin: Int32):
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate(_storage(self.rel_tile_bytes, self.token_pos_cap))
        dense = Int32(0)
        stride = Int32(1)
        first = Int64(0)
        budget = Int32(0)
        if checked != Int32(0):
            if Int32(state[Int64(0)]) != Int32(0):
                budget = Int32(state[Int64(1)])
                # check_panel proved positions[i] == positions[0] + i.
                # Balanced groups additionally require positions[0] == 0.
                dense = Int32(1)
                if budget == Int32(0):
                    first = Int64(positions[Int64(0)])
                    start = first + Int64(origin)
                    stride = self._splits(start, depth)
                    last = self._splits(start + Int64(rows) - Int64(1), depth)
                    dense = cutlass.select_(stride == last, Int32(1), Int32(0))
        if dense != Int32(0):
            # Dense groups can cross the stripe boundary. Packed groups
            # own disjoint slabs sized by each group's actual split count.
            x, _, z = cute.arch.block_idx()
            private = Int32(DEEP_WORKERS * self.kv_heads)
            workers = Int32(cute.arch.grid_dim()[0]) - private
            step = workers * Int32(cute.arch.grid_dim()[2])
            if Int32(x) >= private:
                task = Int32(z) * workers + Int32(x) - private
                groups = (rows + Int32(self.max_tokens - 1)) // Int32(self.max_tokens)
                count = groups * stride * Int32(self.kv_heads)
                if budget > Int32(0):
                    count = Int32(jobs[Int64(0)]) * Int32(self.kv_heads)
                while task < count:
                    kv_head = task % Int32(self.kv_heads)
                    job = task // Int32(self.kv_heads)
                    splits = stride
                    slot_pitch = pitch
                    part = Int32(0)
                    slot = Int32(0)
                    row = Int32(0)
                    remaining = Int32(0)
                    if budget > Int32(0):
                        word = Int32(jobs[Int64(2) + Int64(job)])
                        row = word & Int32(65535)
                        splits = (word >> Int32(16)) & Int32(255)
                        slot_pitch = splits
                        part = word >> Int32(24)
                        slot = (job - part) * Int32(self.max_tokens)
                        remaining = splits * Int32(self.split_chunk) - row
                    else:
                        part = job % stride
                        local = (groups - Int32(1) - job // stride) * Int32(self.max_tokens)
                        slot = local * pitch
                        row = origin + local
                        remaining = rows - local
                    live = cutlass.select_(remaining < Int32(self.max_tokens), remaining, Int32(self.max_tokens))
                    at = Int64(slot) * Int64(self.heads)
                    src = Int64(row) * Int64(self.heads)
                    self._run_group(storage, kv_head, Int64(0), live, part, splits, slot_pitch,
                                    q + src * Int64(128), cache, positions + Int64(row), page_table,
                                    table_indices + Int64(row), rel + src * Int64(self.extent),
                                    sinks + src, out + src * Int64(128), table_stride,
                                    partial_out + at * Int64(128), partial_lse + at, panel, first + Int64(row))
                    cute.arch.sync_threads()
                    task += step
        else:
            src = Int64(origin) * Int64(self.heads)
            self._run_queue(storage, q + src * Int64(128), cache, positions + Int64(origin),
                            page_table, table_indices + Int64(origin), rel + src * Int64(self.extent),
                            sinks + src, out + src * Int64(128), table_stride, partial_out, partial_lse,
                            jobs, width, pitch, depth)

    @cute.jit
    def _run_queue(self, storage, q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
                   page_table: cute.Pointer, table_indices: cute.Pointer, rel: cute.Pointer,
                   sinks: cute.Pointer, out: cute.Pointer, table_stride: Int32,
                   partial_out: cute.Pointer, partial_lse: cute.Pointer, jobs: cute.Pointer,
                   width: Int32, pitch: Int32, depth: Int32):
        # Flatten shallow (job, KV head) so a stripe can use its exact
        # share of SMs even when that share is not divisible by kv_heads.
        x, _, z = cute.arch.block_idx()
        lane = Int32(x)
        private_ctas = Int32(DEEP_WORKERS * self.kv_heads)
        worker = lane // Int32(self.kv_heads)
        stripe = Int32(z)
        deep = Int32(worker) < Int32(DEEP_WORKERS)
        capacity = width * cutlass.select_(pitch > Int32(0), pitch, Int32(1))
        desc = Int64(stripe * (capacity + Int32(1)))
        header = Int32(jobs[desc])
        count = Int32(cutlass.select_(deep, header >> Int32(16),
                                      (header & Int32(65535)) * Int32(self.kv_heads)))
        task = Int32(cutlass.select_(deep, Int32(worker), lane - private_ctas))
        step = Int32(cutlass.select_(deep, Int32(DEEP_WORKERS), Int32(cute.arch.grid_dim()[0]) - private_ctas))
        while task < count:
            # Queue later (usually longer) queries first. Split ranks and
            # their output addresses remain unchanged for the ordered merge.
            kv_head = Int32(cutlass.select_(deep, lane, task)) % Int32(self.kv_heads)
            addr = cutlass.select_(deep, capacity - task,
                                   (header & Int32(65535)) - task // Int32(self.kv_heads))
            word = Int32(jobs[desc + Int64(addr)])
            row = stripe * width + (word & Int32(127))
            live = (word >> Int32(7)) & Int32(255)
            stride = (word >> Int32(15)) & Int32(127)
            part = word >> Int32(22)
            stop = Int32(cutlass.select_(deep, stride, part + Int32(1)))
            # The low slab holds all parallel rows until the merge kernel.
            # The high slab belongs to individual CTAs. Distinct KV heads
            # always write distinct GQA heads within a cell.
            private = _private_slot(stripe, Int32(worker), width, pitch, depth)
            at = Int64(cutlass.select_(deep, private, row * pitch)) * Int64(self.heads)
            slot = Int32(cutlass.select_(deep, depth, pitch))
            offset = Int64(row)
            src = offset * Int64(self.heads)
            for split in cutlass.range(part, stop, unroll=1):
                self._run_group(storage, kv_head, Int64(0), live, split, stride, slot, q + src * Int64(128), cache,
                                positions + offset, page_table, table_indices + offset, rel + src * Int64(self.extent),
                                sinks + src, out + src * Int64(128), table_stride, partial_out + at * Int64(128),
                                partial_lse + at)
                cute.arch.sync_threads()
            # Merge here only when the next task will reuse this slot.
            if deep & (stride > Int32(1)) & (task + step < count):
                # All producer lanes have reached the CTA barrier. Bypass
                # the read-only cache for same-launch partials. No CTA
                # consumes another CTA's writes or waits on its progress.
                thread = Int32(cute.arch.thread_idx()[0])
                for item in cutlass.range(thread >> Int32(5), live * Int32(self.group), Int32(8), unroll=1):
                    head = Int64(Int32(kv_head) * Int32(self.group) + item % Int32(self.group))
                    self.reducer._merge_row(partial_out + at * Int64(128), partial_lse + at, sinks + src,
                                            out + src * Int64(128), head, Int64(item // Int32(self.group)),
                                            thread & Int32(31), slot, stride, same_cta=True)
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _unpack_page(self, page_table: cute.Pointer, table_base: Int64, cache_base: Int64,
                     kv_head: Int32, page_idx: Int32, hi: Int64, sk_base: Int32, sv_base: Int32):
        L = self.int_layout
        k_fmt: cutlass.Constexpr = L.k_fmt
        v_fmt: cutlass.Constexpr = L.v_fmt
        tidx = Int32(cute.arch.thread_idx()[0])
        tok0 = tidx >> Int32(3)
        c16 = tidx & Int32(7)
        lane_base = (tidx & Int32(31)) & ~Int32(7)
        swiz0 = ((c16 * Int32(2)) ^ (tok0 & Int32(7))) * Int32(16)
        swiz1 = ((c16 * Int32(2) + Int32(1)) ^ (tok0 & Int32(7))) * Int32(16)
        k_plane_off = Int64(L.k_payload_offset) + Int64(kv_head) * Int64(L.k_head_payload_bytes)
        v_plane_off = Int64(L.v_payload_offset) + Int64(kv_head) * Int64(L.v_head_payload_bytes)
        k_words = cute.make_rmem_tensor((8 if k_fmt == "i8" else 4,), Uint32)
        v_words = cute.make_rmem_tensor((8 if v_fmt == "i8" else 4,), Uint32)
        meta_reg = cute.make_rmem_tensor((2,), Uint32)
        page = Int64(Int32(page_table[table_base + Int64(page_idx)]))
        pb = cutlass.select_(page >= Int64(0), cache_base + page * Int64(self.page_stride_bytes), Int64(-1))
        _prefetch_int_paged_kv_256(
            pb, Int64(page_idx) * Int64(_TILE_N), hi, kv_head, L.record_bytes, k_plane_off, v_plane_off,
            L, k_fmt, v_fmt, tok0, c16, k_words, v_words, meta_reg, is_bms=self.is_bms,
        )
        _widen_store_int_kv_256(
            k_words, v_words, meta_reg, sk_base, sv_base,
            tok0, c16, lane_base, swiz0, swiz1, k_fmt, v_fmt,
            k_is_bms=self.k_is_bms, v_is_bms=self.v_is_bms,
            page_table=page_table, table_base=table_base, cache_base=cache_base,
            widen_tile=page_idx, hi=hi, kv_head=kv_head, page_stride_bytes=self.page_stride_bytes,
            page_layout=self.page_layout, hdr_layout=self.hdr_layout,
        )

    @cute.jit
    def _run_group(
        self, storage, kv_head: Int32, row0: Int64, live: Int32, split: Int32, stride: Int32, depth: Int32,
        q: cute.Pointer, cache: cute.Pointer, positions: cute.Pointer,
        page_table: cute.Pointer, table_indices: cute.Pointer,
        rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer,
        table_stride: Int32, partial_out: cute.Pointer, partial_lse: cute.Pointer,
        panel: cute.Pointer | None = None, contiguous_first: Int64 | None = None,
    ):
        if split < stride:
            tidx = Int32(cute.arch.thread_idx()[0])
            warp_id = tidx >> Int32(5)
            lane = tidx & Int32(31)

            sk_base = shared_ptr_to_u32(storage.sk.data_ptr())
            sv_base = shared_ptr_to_u32(storage.sv.data_ptr())
            s_rel_base = shared_ptr_to_u32(storage.s_rel.data_ptr())
            token_pos = storage.token_pos.get_tensor(cute.make_layout((self.token_pos_cap,)))

            if const_expr(contiguous_first is not None):
                # Only checked, contiguous groups enter here. Reconstruct
                # positions from the descriptor, including clipped groups.
                p_min = contiguous_first
                p_max = p_min + Int64(live) - Int64(1)
            else:
                if tidx < Int32(self.max_tokens):
                    p_val = Int64(-1)
                    if tidx < live:
                        p_val = Int64(positions[row0 + Int64(tidx)])
                    token_pos[tidx] = p_val
                if tidx == Int32(0):
                    token_pos[self.max_tokens] = row0
                    token_pos[self.max_tokens + 1] = Int64(live)
                cute.arch.sync_threads()

                p_first = Int64(token_pos[0])
                p_min = p_first
                p_max = p_first
                for t in cutlass.range_constexpr(1, self.max_tokens):
                    if Int32(t) < live:
                        pt = Int64(token_pos[t])
                        p_min = cutlass.select_(pt < p_min, pt, p_min)
                        p_max = cutlass.select_(pt > p_max, pt, p_max)
            hi = p_max

            gid = lane >> Int32(2)
            tid = lane & Int32(3)
            m0 = warp_id * Int32(16) + gid
            m1 = m0 + Int32(8)
            live_m = live * Int32(self.group)
            valid0 = cutlass.select_(m0 < live_m, Int32(1), Int32(0))
            valid1 = cutlass.select_(m1 < live_m, Int32(1), Int32(0))
            t_local0_q = m0 // Int32(self.group)
            head0_q = kv_head * Int32(self.group) + (m0 - t_local0_q * Int32(self.group))
            t_local1_q = m1 // Int32(self.group)
            head1_q = kv_head * Int32(self.group) + (m1 - t_local1_q * Int32(self.group))
            if const_expr(contiguous_first is not None):
                pos0 = p_min + Int64(t_local0_q)
                pos1 = p_min + Int64(t_local1_q)
            else:
                pos0 = Int64(-1)
                pos1 = Int64(-1)
                if valid0 != Int32(0):
                    pos0 = Int64(token_pos[t_local0_q])
                if valid1 != Int32(0):
                    pos1 = Int64(token_pos[t_local1_q])

            b_row = lane & Int32(7)
            b_chunk = lane >> Int32(3)
            v_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
            v_row_lo = lane & Int32(7)
            v_chunk = lane >> Int32(4)

            rel_ptr = Int64(rel.toint())
            scale_log2 = Float32(self.scale_log2)
            bias_scale = Float32(self.bias_scale)
            rel_base_m0 = s_rel_base + (m0 * Int32(_REL_STAGE) + Int32(6) - tid * Int32(2)) * Int32(2)
            rel_base_m1 = s_rel_base + (m1 * Int32(_REL_STAGE) + Int32(6) - tid * Int32(2)) * Int32(2)

            pages = Int32((hi + Int64(_TILE_N)) // Int64(_TILE_N))
            if const_expr(panel is not None):
                # The registers used for widening are now available for Q.
                # Its 32 KiB shared allocation becomes the second KV stage.
                if split < pages:
                    self._copy_panel(panel, kv_head, split, hi, sk_base, sv_base)
                sk_next = shared_ptr_to_u32(storage.sq.data_ptr())
                sv_next = sk_next + Int32(_BF16_PLANE_BYTES)
                r_q0 = cute.make_rmem_tensor((8,), Uint32)
                r_q1 = cute.make_rmem_tensor((8,), Uint32)
                r_q2 = cute.make_rmem_tensor((8,), Uint32)
                r_q3 = cute.make_rmem_tensor((8,), Uint32)
            else:
                sq = storage.sq.get_tensor(cute.make_layout((8, 4, _THREADS), stride=(1024, 256, 1)))
                r_q0 = sq[None, 0, tidx]
                r_q1 = sq[None, 1, tidx]
                r_q2 = sq[None, 2, tidx]
                r_q3 = sq[None, 3, tidx]
            _load_q_regs(
                q, row0, t_local0_q, t_local1_q, head0_q, head1_q, valid0, valid1, tid,
                r_q0, r_q1, r_q2, r_q3, heads=self.heads,
            )

            acc_o = cute.make_rmem_tensor((64,), Float32)
            acc_s = cute.make_rmem_tensor((32,), Float32)
            p_u32 = cute.make_rmem_tensor((16,), Uint32)
            acc_o.fill(Float32(0.0))
            m0_max = -Float32.inf
            m1_max = -Float32.inf
            l0_sum = Float32(0.0)
            l1_sum = Float32(0.0)

            if const_expr(panel is None):
                table_base = Int64(table_indices[row0]) * Int64(table_stride)
                cache_base = Int64(cache.toint())
            for page_idx in cutlass.range(split, pages, stride, unroll=1):
                k0 = Int64(page_idx) * Int64(_TILE_N)
                biased = k0 + Int64(_TILE_N - 1) > p_min - Int64(self.extent)
                if biased:
                    _cp_async_rel_tile(
                        tidx, row0, live, kv_head, k0, rel_ptr, s_rel_base, token_pos,
                        group=self.group, heads=self.heads, extent=self.extent,
                        rel_total_vecs=self.rel_total_vecs, rel_iters=self.rel_iters,
                        contiguous_first=contiguous_first,
                    )
                    cute.arch.cp_async_commit_group()
                if const_expr(panel is None):
                    self._unpack_page(page_table, table_base, cache_base, kv_head, page_idx, hi, sk_base, sv_base)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if const_expr(panel is not None):
                    if page_idx + stride < pages:
                        self._copy_panel(panel, kv_head, page_idx + stride, hi, sk_next, sv_next)
                _qk_bf16_swiz(r_q0, r_q1, r_q2, r_q3, acc_s, sk_base, b_row, b_chunk)
                if biased:
                    _apply_bias_and_mask(
                        acc_s, k0, hi, p_min, p_max, valid0, valid1, pos0, pos1,
                        rel_base_m0, rel_base_m1, tid, bias_scale, False,
                        window=self.window, extent=self.extent, paged_i4=True,
                    )
                m0_max, m1_max, l0_sum, l1_sum = _online_softmax_bf16(
                    acc_s, acc_o, p_u32, m0_max, m1_max, l0_sum, l1_sum, scale_log2, split_i4=True
                )
                _pv_bf16_rs_swiz(p_u32, acc_o, sv_base, v_row, v_row_lo, v_chunk)
                if const_expr(panel is not None):
                    # The next wait/barrier protects KV stage reuse. The
                    # single relative-bias buffer needs an earlier barrier.
                    if biased:
                        cute.arch.sync_threads()
                    sk_base, sk_next = sk_next, sk_base
                    sv_base, sv_next = sv_next, sv_base
                else:
                    cute.arch.sync_threads()

            if const_expr(contiguous_first is not None):
                row0_o = row0
                live_o = live
            else:
                row0_o = Int64(token_pos[self.max_tokens])
                live_o = Int32(token_pos[self.max_tokens + 1])
            m0_o = warp_id * Int32(16) + gid
            m1_o = m0_o + Int32(8)
            live_m_o = live_o * Int32(self.group)
            valid0_o = cutlass.select_(m0_o < live_m_o, Int32(1), Int32(0))
            valid1_o = cutlass.select_(m1_o < live_m_o, Int32(1), Int32(0))
            t_local0_o = m0_o // Int32(self.group)
            head0_o = kv_head * Int32(self.group) + (m0_o - t_local0_o * Int32(self.group))
            t_local1_o = m1_o // Int32(self.group)
            head1_o = kv_head * Int32(self.group) + (m1_o - t_local1_o * Int32(self.group))
            if stride > Int32(1):
                for m in cutlass.range_constexpr(2):
                    valid = valid0_o if const_expr(m == 0) else valid1_o
                    local = t_local0_o if const_expr(m == 0) else t_local1_o
                    head = head0_o if const_expr(m == 0) else head1_o
                    maximum = m0_max if const_expr(m == 0) else m1_max
                    total = l0_sum if const_expr(m == 0) else l1_sum
                    inv, lse = finalize_scale_m0_warp(maximum, total, valid, Float32(0.0), False)
                    if valid != Int32(0):
                        index = ((row0_o + Int64(local)) * Int64(depth) + Int64(split)) * Int64(self.heads) + Int64(head)
                        if tid == Int32(0):
                            st_global_f32(Int64(partial_lse.toint()) + index * Int64(4), lse)
                        base = Int64(partial_out.toint()) + (index * Int64(128) + Int64(tid * Int32(2))) * Int64(4)
                        for nt in cutlass.range_constexpr(16):
                            st_global_v2_f32(base + Int64(nt * 32), acc_o[nt * 4 + 2*m] * inv,
                                             acc_o[nt * 4 + 2*m + 1] * inv)
            else:
                _finalize_and_store_output(
                    acc_o, m0_max, m1_max, l0_sum, l1_sum,
                    valid0_o, valid1_o, row0_o, t_local0_o, t_local1_o, head0_o, head1_o,
                    sinks, out, tid, heads=self.heads,
                )
