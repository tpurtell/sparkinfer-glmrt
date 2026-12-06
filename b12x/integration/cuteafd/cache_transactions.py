"""Allocation-free byte-copy commits; the caller orders reads before publication."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint16
import torch

from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows


MAX_LIVE_COMMIT_CTAS = 2048


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


class _RingCommit:
    def __init__(self, width):
        self.width = width

    @cute.jit
    def _launch(self, staged_k: cute.Pointer, staged_v: cute.Pointer,
                starts: cute.Pointer, base_lengths: cute.Pointer,
                accepted: cute.Pointer, staged_counts: cute.Pointer,
                ring_k: cute.Pointer, ring_v: cute.Pointer,
                requests: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(staged_k, staged_v, starts, base_lengths, accepted,
                        staged_counts, ring_k, ring_v).launch(
                grid=(requests, 512, (self.width + 255) // 256), block=(256, 1, 1), stream=stream)
        else:
            if requests > Int32(0):
                grid_x = Int32(min(Int64(requests) * Int64(512), Int64(MAX_LIVE_COMMIT_CTAS)))
                self.kernel(staged_k, staged_v, starts, base_lengths, accepted,
                            staged_counts, ring_k, ring_v, requests, live_rows_ptr).launch(
                    grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, staged_k: cute.Pointer, staged_v: cute.Pointer,
                 starts: cute.Pointer, base_lengths: cute.Pointer,
                 accepted: cute.Pointer, staged_counts: cute.Pointer,
                 ring_k: cute.Pointer, ring_v: cute.Pointer,
                 requests: Int32, stream: cuda.CUstream):
        self._launch(staged_k, staged_v, starts, base_lengths, accepted,
                     staged_counts, ring_k, ring_v, requests, stream)

    @cute.kernel
    def kernel(self, staged_k: cute.Pointer, staged_v: cute.Pointer,
               starts: cute.Pointer, base_lengths: cute.Pointer,
               accepted: cute.Pointer, staged_counts: cute.Pointer,
               ring_k: cute.Pointer, ring_v: cute.Pointer,
               requests: Int32 | None = None,
               live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            request, slot, tile = cute.arch.block_idx()
            thread, _, _ = cute.arch.thread_idx()
            dim = tile * 256 + thread
            old = base_lengths[request].to(Int64)
            count = accepted[request].to(Int64)
            available = staged_counts[request].to(Int64)
            end = old + count
            if (old >= 0) & (count > 0) & (count <= available):
                logical = end - 1 - ((end - 1) % 512 - slot + 512) % 512
                if (logical >= old) & (dim < self.width):
                    source = (starts[request].to(Int64) + logical - old) * self.width + dim
                    destination = (Int64(request) * 512 + slot) * self.width + dim
                    sk = cute.recast_ptr(staged_k, dtype=Uint16)
                    sv = cute.recast_ptr(staged_v, dtype=Uint16)
                    rk = cute.recast_ptr(ring_k, dtype=Uint16)
                    rv = cute.recast_ptr(ring_v, dtype=Uint16)
                    rk[destination] = sk[source]
                    rv[destination] = sv[source]
        else:
            live = load_live_rows(requests, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_slots = Int64(live) * Int64(512)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_slots:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            thread, _, _ = cute.arch.thread_idx()
            tiles = (self.width + 255) // 256
            sk = cute.recast_ptr(staged_k, dtype=Uint16)
            sv = cute.recast_ptr(staged_v, dtype=Uint16)
            rk = cute.recast_ptr(ring_k, dtype=Uint16)
            rv = cute.recast_ptr(ring_v, dtype=Uint16)
            work_idx = bid
            while work_idx < active_slots:
                request = work_idx // Int64(512)
                raw_slot = work_idx - request * Int64(512)
                # Cyclic per-request slot shift preserves a 1-to-1 bijection on
                # [0, live) x [0, 512) while avoiding same-slot CTA serialization
                # when grid_x is a multiple of 512 and requests share base_lengths.
                slot = (raw_slot + request) % Int64(512)
                old = base_lengths[request].to(Int64)
                count = accepted[request].to(Int64)
                available = staged_counts[request].to(Int64)
                end = old + count
                if (old >= Int64(0)) & (count > Int64(0)) & (count <= available):
                    logical = end - Int64(1) - ((end - Int64(1)) % Int64(512) - slot + Int64(512)) % Int64(512)
                    if logical >= old:
                        source_base = (starts[request].to(Int64) + logical - old) * Int64(self.width)
                        destination_base = (request * Int64(512) + slot) * Int64(self.width)
                        for tile in cutlass.range(tiles, unroll=1):
                            dim = Int64(tile) * Int64(256) + Int64(thread)
                            if dim < Int64(self.width):
                                rk[destination_base + dim] = sk[source_base + dim]
                                rv[destination_base + dim] = sv[source_base + dim]
                work_idx += stride


class _RingCommitLive:
    def __init__(self, inner: _RingCommit):
        self.inner = inner

    @cute.jit
    def __call__(self, staged_k: cute.Pointer, staged_v: cute.Pointer,
                 starts: cute.Pointer, base_lengths: cute.Pointer,
                 accepted: cute.Pointer, staged_counts: cute.Pointer,
                 ring_k: cute.Pointer, ring_v: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 requests: Int32, stream: cuda.CUstream):
        self.inner._launch(staged_k, staged_v, starts, base_lengths, accepted,
                           staged_counts, ring_k, ring_v, requests, stream,
                           live_rows_ptr=live_rows_ptr)


class _RegionCommit:
    def __init__(self, maximum, capacity):
        self.maximum, self.capacity = maximum, capacity

    @cute.jit
    def _launch(self, staged_k: cute.Pointer, staged_z: cute.Pointer,
                starts: cute.Pointer, staged_summaries: cute.Pointer,
                base_lengths: cute.Pointer, accepted: cute.Pointer,
                staged_counts: cute.Pointer, summaries: cute.Pointer,
                pending_k: cute.Pointer, pending_z: cute.Pointer,
                lengths: cute.Pointer, requests: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.summaries(staged_summaries, base_lengths, accepted, staged_counts,
                           summaries).launch(grid=(requests, self.maximum, 1), block=(256, 1, 1), stream=stream)
            self.pending(staged_k, staged_z, starts, base_lengths, accepted,
                         staged_counts, pending_k, pending_z).launch(
                grid=(requests, 8, 1), block=(256, 1, 1), stream=stream)
            # Separate launch: every CTA has finished reading aliased base lengths.
            self.publish(base_lengths, accepted, staged_counts, lengths).launch(
                grid=(requests, 1, 1), block=(32, 1, 1), stream=stream)
        else:
            if requests > Int32(0):
                summary_lanes = min(self.maximum, 8)
                summary_grid = Int32(min(Int64(requests) * Int64(summary_lanes), Int64(MAX_LIVE_COMMIT_CTAS)))
                pending_grid = Int32(min(Int64(requests) * Int64(8), Int64(MAX_LIVE_COMMIT_CTAS)))
                publish_grid = Int32(min(Int64(requests), Int64(MAX_LIVE_COMMIT_CTAS)))
                self.summaries(staged_summaries, base_lengths, accepted, staged_counts,
                               summaries, requests, live_rows_ptr).launch(
                    grid=(summary_grid, 1, 1), block=(256, 1, 1), stream=stream)
                self.pending(staged_k, staged_z, starts, base_lengths, accepted,
                             staged_counts, pending_k, pending_z, requests, live_rows_ptr).launch(
                    grid=(pending_grid, 1, 1), block=(256, 1, 1), stream=stream)
                # Separate launch: every CTA has finished reading aliased base lengths.
                self.publish(base_lengths, accepted, staged_counts, lengths, requests, live_rows_ptr).launch(
                    grid=(publish_grid, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, staged_k: cute.Pointer, staged_z: cute.Pointer,
                 starts: cute.Pointer, staged_summaries: cute.Pointer,
                 base_lengths: cute.Pointer, accepted: cute.Pointer,
                 staged_counts: cute.Pointer, summaries: cute.Pointer,
                 pending_k: cute.Pointer, pending_z: cute.Pointer,
                 lengths: cute.Pointer, requests: Int32, stream: cuda.CUstream):
        self._launch(staged_k, staged_z, starts, staged_summaries, base_lengths,
                     accepted, staged_counts, summaries, pending_k, pending_z,
                     lengths, requests, stream)

    @cute.kernel
    def summaries(self, staged: cute.Pointer, base_lengths: cute.Pointer,
                  accepted: cute.Pointer, staged_counts: cute.Pointer, published: cute.Pointer,
                  requests: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            request, region, _ = cute.arch.block_idx()
            dim, _, _ = cute.arch.thread_idx()
            old = base_lengths[request].to(Int64)
            count = accepted[request].to(Int64)
            available = staged_counts[request].to(Int64)
            if (old >= 0) & (count >= 0) & (count <= available):
                completed = (old % 8 + count) // 8
                destination_region = old // 8 + region
                if (completed <= self.maximum) & ((old + count) // 8 <= self.capacity):
                    if (region < completed) & (destination_region < self.capacity):
                        source = (Int64(request) * self.maximum + region) * 256 + dim
                        destination = (Int64(request) * self.capacity + destination_region) * 256 + dim
                        published[destination] = staged[source]
        else:
            live = load_live_rows(requests, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            lanes = min(self.maximum, 8)
            active_work = Int64(live) * Int64(lanes)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            dim = Int64(cute.arch.thread_idx()[0])
            work_idx = bid
            while work_idx < active_work:
                request = work_idx // Int64(lanes)
                region0 = work_idx - request * Int64(lanes)
                old = base_lengths[request].to(Int64)
                count = accepted[request].to(Int64)
                available = staged_counts[request].to(Int64)
                if (old >= Int64(0)) & (count >= Int64(0)) & (count <= available):
                    completed = (old % Int64(8) + count) // Int64(8)
                    if (completed <= Int64(self.maximum)) & ((old + count) // Int64(8) <= Int64(self.capacity)):
                        base_dst_region = old // Int64(8)
                        region = region0
                        while region < completed:
                            destination_region = base_dst_region + region
                            if destination_region < Int64(self.capacity):
                                source = (request * Int64(self.maximum) + region) * Int64(256) + dim
                                destination = (request * Int64(self.capacity) + destination_region) * Int64(256) + dim
                                published[destination] = staged[source]
                            region += Int64(lanes)
                work_idx += stride

    @cute.kernel
    def pending(self, staged_k: cute.Pointer, staged_z: cute.Pointer,
                starts: cute.Pointer, base_lengths: cute.Pointer,
                accepted: cute.Pointer, staged_counts: cute.Pointer,
                pending_k: cute.Pointer, pending_z: cute.Pointer,
                requests: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            request, slot, _ = cute.arch.block_idx()
            dim, _, _ = cute.arch.thread_idx()
            old = base_lengths[request].to(Int64)
            count = accepted[request].to(Int64)
            available = staged_counts[request].to(Int64)
            if (old >= 0) & (count > 0) & (count <= available):
                completed = (old % 8 + count) // 8
                tail = (old % 8 + count) % 8
                if (completed <= self.maximum) & ((old + count) // 8 <= self.capacity):
                    source = (starts[request].to(Int64) + completed * 8 + slot) * 256 + dim
                    destination = (Int64(request) * 8 + slot) * 256 + dim
                    sk = cute.recast_ptr(staged_k, dtype=Uint16)
                    sz = cute.recast_ptr(staged_z, dtype=Uint16)
                    pk = cute.recast_ptr(pending_k, dtype=Uint16)
                    pz = cute.recast_ptr(pending_z, dtype=Uint16)
                    key, z = Uint16(0), Uint16(0)
                    if slot < tail:
                        key, z = Uint16(sk[source]), Uint16(sz[source])
                    pk[destination], pz[destination] = key, z
        else:
            live = load_live_rows(requests, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_work = Int64(live) * Int64(8)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_work:
                exit_thread()
            stride = Int64(cute.arch.grid_dim()[0])
            dim = Int64(cute.arch.thread_idx()[0])
            sk = cute.recast_ptr(staged_k, dtype=Uint16)
            sz = cute.recast_ptr(staged_z, dtype=Uint16)
            pk = cute.recast_ptr(pending_k, dtype=Uint16)
            pz = cute.recast_ptr(pending_z, dtype=Uint16)
            work_idx = bid
            while work_idx < active_work:
                request = work_idx // Int64(8)
                slot = work_idx - request * Int64(8)
                old = base_lengths[request].to(Int64)
                count = accepted[request].to(Int64)
                available = staged_counts[request].to(Int64)
                if (old >= Int64(0)) & (count > Int64(0)) & (count <= available):
                    completed = (old % Int64(8) + count) // Int64(8)
                    tail = (old % Int64(8) + count) % Int64(8)
                    if (completed <= Int64(self.maximum)) & ((old + count) // Int64(8) <= Int64(self.capacity)):
                        source = (starts[request].to(Int64) + completed * Int64(8) + slot) * Int64(256) + dim
                        destination = (request * Int64(8) + slot) * Int64(256) + dim
                        key, z = Uint16(0), Uint16(0)
                        if slot < tail:
                            key, z = Uint16(sk[source]), Uint16(sz[source])
                        pk[destination], pz[destination] = key, z
                work_idx += stride

    @cute.kernel
    def publish(self, base_lengths: cute.Pointer, accepted: cute.Pointer,
                staged_counts: cute.Pointer, lengths: cute.Pointer,
                requests: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            request, _, _ = cute.arch.block_idx()
            thread, _, _ = cute.arch.thread_idx()
            if thread == 0:
                old = base_lengths[request].to(Int64)
                count = accepted[request].to(Int64)
                available = staged_counts[request].to(Int64)
                if (old >= 0) & (count > 0) & (count <= available):
                    if ((old % 8 + count) // 8 <= self.maximum) & ((old + count) // 8 <= self.capacity):
                        lengths[request] = old + count
        else:
            live = load_live_rows(requests, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= Int64(live):
                exit_thread()
            thread, _, _ = cute.arch.thread_idx()
            if thread == 0:
                stride = Int64(cute.arch.grid_dim()[0])
                request = bid
                while request < Int64(live):
                    old = base_lengths[request].to(Int64)
                    count = accepted[request].to(Int64)
                    available = staged_counts[request].to(Int64)
                    if (old >= Int64(0)) & (count > Int64(0)) & (count <= available):
                        if ((old % Int64(8) + count) // Int64(8) <= Int64(self.maximum)) & (
                                (old + count) // Int64(8) <= Int64(self.capacity)):
                            lengths[request] = old + count
                    request += stride


class _RegionCommitLive:
    def __init__(self, inner: _RegionCommit):
        self.inner = inner

    @cute.jit
    def __call__(self, staged_k: cute.Pointer, staged_z: cute.Pointer,
                 starts: cute.Pointer, staged_summaries: cute.Pointer,
                 base_lengths: cute.Pointer, accepted: cute.Pointer,
                 staged_counts: cute.Pointer, summaries: cute.Pointer,
                 pending_k: cute.Pointer, pending_z: cute.Pointer,
                 lengths: cute.Pointer, live_rows_ptr: cute.Pointer,
                 requests: Int32, stream: cuda.CUstream):
        self.inner._launch(staged_k, staged_z, starts, staged_summaries, base_lengths,
                           accepted, staged_counts, summaries, pending_k, pending_z,
                           lengths, requests, stream, live_rows_ptr=live_rows_ptr)


def compile_sliding_commit_aot(*, kv_heads, head_dim=192, live_rows: bool = False):
    _validate_live_rows(live_rows)
    if kv_heads <= 0 or head_dim <= 0:
        raise ValueError("positive sliding-cache geometry required")
    width = int(kv_heads) * int(head_dim)
    inner = _RingCommit(width)
    launch = _RingCommitLive(inner) if live_rows else inner
    return compile_program(launch, name="sliding_cache_commit", operands=with_live_rows((
        Operand("staged_k", torch.bfloat16, f"[tokens,{width}]"),
        Operand("staged_v", torch.bfloat16, f"[tokens,{width}]"),
        Operand("starts", torch.int32, "[requests]", align=4),
        Operand("base_lengths", torch.int64, "[requests]", align=8),
        Operand("accepted", torch.int32, "[requests]", align=4),
        Operand("staged_counts", torch.int32, "[requests]", align=4),
        Operand("ring_k", torch.bfloat16, f"[requests,512,{width}]", "inout"),
        Operand("ring_v", torch.bfloat16, f"[requests,512,{width}]", "inout")), live_rows),
        scalars=(Scalar("requests"),), key=(width,) + (("live_rows",) if live_rows else ()),
        geometry=dict(kv_heads=int(kv_heads), head_dim=int(head_dim), ring_rows=512,
                      **({"live_rows": True} if live_rows else {})))


def compile_region_commit_aot(*, max_staged_regions, capacity, live_rows: bool = False):
    _validate_live_rows(live_rows)
    maximum, capacity = int(max_staged_regions), int(capacity)
    if min(maximum, capacity) <= 0:
        raise ValueError("positive staged and published summary capacities required")
    inner = _RegionCommit(maximum, capacity)
    launch = _RegionCommitLive(inner) if live_rows else inner
    return compile_program(launch, name="region_cache_commit", operands=with_live_rows((
        Operand("staged_k", torch.bfloat16, "[tokens,256]"),
        Operand("staged_z", torch.bfloat16, "[tokens,256]"),
        Operand("starts", torch.int32, "[requests]", align=4),
        Operand("staged_summaries", torch.uint8, f"[requests,{maximum},256] E4M3 bytes"),
        Operand("base_lengths", torch.int64, "[requests] (may alias lengths)", align=8),
        Operand("accepted", torch.int32, "[requests]", align=4),
        Operand("staged_counts", torch.int32, "[requests]", align=4),
        Operand("summaries", torch.uint8, f"[requests,{capacity},256] E4M3 bytes", "inout"),
        Operand("pending_k", torch.bfloat16, "[requests,8,256]", "inout"),
        Operand("pending_z", torch.bfloat16, "[requests,8,256]", "inout"),
        Operand("lengths", torch.int64, "[requests]", "inout", align=8)), live_rows),
        scalars=(Scalar("requests"),), key=(maximum, capacity) + (("live_rows",) if live_rows else ()),
        geometry=dict(max_staged_regions=maximum, capacity=capacity, proxy_dim=256,
                      **({"live_rows": True} if live_rows else {})))
