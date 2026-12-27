"""Offline single- and multi-tile V4.1 causal selection. Never used by serving.

Callers must supply 4-byte aligned packed q, key and proposal data as for
V41OverlayScoreMXFP4Pilot. The native scorer returns BF16-rounded FP32
scores. Selection requires bitwise parity with that scorer, including the
causal mask, before comparing IDs against the unfused path.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint16, Uint64
from ..._lib.intrinsics import cvt_f32_to_bf16_bits
from .mxfp4 import _flat
from ._v41_overlay import V41OverlayScoreMXFP4Pilot


@cute.jit
def _ordered(score):
    # Scorer rounds to BF16. Its raw 16 bits are lossless. Zero is reserved
    # for invalid keys (-inf or NaN), +inf wins, and signed zeros tie.
    bits = Int32(cvt_f32_to_bf16_bits(score))
    if bits == 32768:
        bits = Int32(0)
    key = bits ^ 32768
    if bits >= 32768:
        key = bits ^ 65535
    if bits >= 65408 or (bits > 32640 and bits < 32768):
        key = Int32(0)
    return key


@cute.jit
def _scan(value, lane):
    for stage in cutlass.range_constexpr(5):
        up = cute.arch.shuffle_sync_up(value, 1 << stage, mask_and_clamp=0)
        if lane >= 1 << stage:
            value += up
    return value


@cute.jit
def _prefix(n, lane, warp, scratch):
    local = _scan(n, lane)
    if lane == 31:
        scratch[warp] = local
    cute.arch.sync_threads()
    partial = Int32(0)
    if lane < 16:
        partial = scratch[lane]
    sums = _scan(partial, lane)
    before = cute.arch.shuffle_sync(sums, (warp + 31) % 32)
    if warp == 0:
        before = Int32(0)
    total = cute.arch.shuffle_sync(sums, 15)
    cute.arch.sync_threads()
    return before + local - n, total


@cute.jit
def _threshold(values, count_per_thread: cutlass.Constexpr, k: cutlass.Constexpr,
               lane, warp, scratch):
    # Find the greatest threshold with at least k qualifying keys.
    # If there are fewer than k valid keys it remains zero.
    threshold = Int32(0)
    for bit in cutlass.range(16, unroll=1):
        probe = threshold | (Int32(32768) >> bit)
        count = Int32(0)
        for i in cutlass.range_constexpr(count_per_thread):
            count += Int32(values[i] >= probe)
        subtotal = cute.arch.warp_reduction_sum(count)
        if lane == 0:
            scratch[warp] = subtotal
        cute.arch.sync_threads()
        partial = Int32(0)
        if lane < 16:
            partial = scratch[lane]
        if cute.arch.warp_reduction_sum(partial) >= k:
            threshold = probe
        cute.arch.sync_threads()
    return threshold


class V41OverlayTop512Pilot(V41OverlayScoreMXFP4Pilot):
    """One CTA per row. positions holds one logical base per row (Int64).

    Requires 1..16384 contiguous candidates, base >= 0 and base + width
    <= 1048576. Output is 512 Int32 IDs per row, ascending with -1 padding.
    No cross-tile carry, sparse candidate list or block output.
    """
    implicit_positions = True

    @cute.jit
    def __call__(self, q:cute.Pointer, qs:cute.Pointer, weights:cute.Pointer,
                 keys:cute.Pointer, ks:cute.Pointer, pages:cute.Pointer,
                 lengths:cute.Pointer, metadata:cute.Pointer, positions:cute.Pointer,
                 output:cute.Pointer, proposals:cute.Pointer, ps:cute.Pointer,
                 rows:Int32, width:Int32, slots:Int32, stride:Int32,
                 capacity:Int64, proposal_capacity:Int64, stream:cuda.CUstream):
        self.select(_flat(q), _flat(qs), _flat(weights), _flat(keys), _flat(ks),
                    _flat(pages), _flat(lengths), _flat(metadata), _flat(positions),
                    _flat(output), _flat(proposals), _flat(ps), width, slots, stride,
                    capacity, proposal_capacity).launch(
                        grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def select(self, q, qs, weights, keys, ks, pages, lengths, metadata, bases, output,
               proposals, ps, width, slots, stride, capacity, proposal_capacity):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        row = Int64(bx)
        lane = tx % 32
        warp = tx // 32
        smem = cutlass.utils.SmemAllocator()
        keys16 = smem.allocate_tensor(Uint16, cute.make_layout((16384,)), byte_alignment=16)
        scratch = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
        for step in cutlass.range((width + 255) // 256, unroll=1):
            start = step * 256 + warp * 16
            scores = self._score16(q, qs, weights, keys, ks, pages, lengths, metadata,
                                   bases, proposals, ps, width, slots, stride, capacity,
                                   proposal_capacity, row, start, lane // 4, lane % 4)
            for part in cutlass.range_constexpr(2):
                col = start + lane // 4 + part * 8
                if lane % 4 == 0:
                    # Transpose so each thread can read 32 consecutive IDs
                    # without a 16-way shared-memory bank conflict.
                    keys16[(col % 32) * 512 + col // 32] = Uint16(_ordered(scores[part]))
        cute.arch.sync_threads()
        values = cute.make_rmem_tensor((32,), Int32)
        values.fill(Int32(0))
        if tx * 32 < width:
            for i in cutlass.range_constexpr(32):
                values[i] = Int32(keys16[i * 512 + tx])

        threshold = _threshold(values, 32, 512, lane, warp, scratch)
        # Prefix ranks are in logical position order, including across warps.
        packed = Int32(0)
        for i in cutlass.range_constexpr(32):
            packed += Int32(values[i] > threshold) * 32768 + Int32(values[i] == threshold)
        before, total = _prefix(packed, lane, warp, scratch)
        tied = before % 32768
        quota = Int32(512) - total // 32768
        n = Int32(0)
        for i in cutlass.range_constexpr(32):
            equal = Int32(values[i] == threshold)
            take = Int32(values[i] > threshold) | (equal & Int32(tied < quota) & Int32(threshold != 0))
            tied += equal
            values[i] = take
            n += take
        rank, selected = _prefix(n, lane, warp, scratch)
        for i in cutlass.range_constexpr(32):
            if values[i] != 0:
                pos = self._logical(bases, row, tx * 32 + i, width, Uint64(metadata[row * 6 + 1]))
                output[row * 512 + Int64(rank)] = Int32(pos)
                rank += 1
        if tx >= selected:
            output[row * 512 + Int64(tx)] = Int32(-1)


@cute.jit
def _merge(keys16, carry, scratch, base, live, causal, tx, lane, warp,
           blocks: cutlass.Constexpr):
    # Each thread holds 1 previous + 32 new tokens or 4 previous + 4 new
    # blocks. The two ranges are independently contiguous in logical ID order.
    old = 4 if cutlass.const_expr(blocks) else 1
    new = 4 if cutlass.const_expr(blocks) else 32
    k = old * 512
    values = cute.make_rmem_tensor((old + new,), Int32)
    ids = cute.make_rmem_tensor((old,), Int64)
    for i in cutlass.range_constexpr(old):
        entry = carry[tx * old + i]
        ids[i] = entry & Int64(0xffffffff)
        values[i] = Int32(entry >> Int64(32))
    for i in cutlass.range_constexpr(new):
        value = Int32(0)
        if tx * 32 < live:
            if cutlass.const_expr(blocks):
                for j in cutlass.range_constexpr(8):
                    value = cutlass.max(value, Int32(keys16[(i * 8 + j) * 512 + tx]))
            else:
                value = Int32(keys16[i * 512 + tx])
        if cutlass.const_expr(blocks):
            # CUB's source-block path forces the newest causal block even
            # when its scores are all invalid. +inf ties still prefer low IDs.
            pos = base + Int64(tx * 32 + i * 8)
            if causal < 0 or causal > 1048576 or pos >= causal or tx * 32 + i * 8 >= live:
                value = Int32(0)
            elif pos + 8 >= causal:
                value = Int32(65408)
        values[old + i] = value

    threshold = _threshold(values, old + new, k, lane, warp, scratch)
    # Pack above/equal counts. 16896 candidates fit in each 15-bit field.
    # All retained IDs precede the new tile, regardless of thread ownership.
    packed_old = Int32(0)
    packed_new = Int32(0)
    for i in cutlass.range_constexpr(old + new):
        term = Int32(values[i] > threshold) * 32768 + Int32(values[i] == threshold)
        if cutlass.const_expr(i < old):
            packed_old += term
        else:
            packed_new += term
    prior_old, total_old = _prefix(packed_old, lane, warp, scratch)
    prior_new, total_new = _prefix(packed_new, lane, warp, scratch)
    quota = Int32(k) - (total_old + total_new) // 32768
    for group in cutlass.range_constexpr(2):
        prior = prior_old
        if cutlass.const_expr(group == 1):
            prior = total_old + prior_new
        tied = prior % 32768
        rank = prior // 32768
        if threshold != 0:
            rank += cutlass.min(tied, quota)
        for i in cutlass.range_constexpr(old if group == 0 else new):
            if cutlass.const_expr(group == 0):
                key = values[i]
                logical = ids[i]
            else:
                key = values[old + i]
                if cutlass.const_expr(blocks):
                    logical = base // 8 + Int64(tx * 4 + i)
                else:
                    logical = base + Int64(tx * 32 + i)
            if key > threshold or (key == threshold and threshold != 0 and tied < quota):
                carry[rank] = (Int64(key) << Int64(32)) | logical
                rank += 1
            tied += Int32(key == threshold)
    if threshold == 0:
        for i in cutlass.range_constexpr(old):
            if tx * old + i >= (total_old + total_new) // 32768:
                carry[tx * old + i] = Int64(0)
    cute.arch.sync_threads()


class V41OverlayCarryPilot(V41OverlayTop512Pilot):
    """Ascending 1..1048576 candidates, same Int64 bases as the single tile.

    Base + width must fit the 20-bit logical history. Only the final IDs
    leave the CTA. Layout is [rows, 512] or [rows, 2560] for L20 with
    2048 block IDs appended. L20 requires eight-aligned base positions.
    """
    blocks = False

    @cute.kernel
    def select(self, q, qs, weights, keys, ks, pages, lengths, metadata, bases, output,
               proposals, ps, width, slots, stride, capacity, proposal_capacity):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        row = Int64(bx)
        lane = tx % 32
        warp = tx // 32
        causal = metadata[row * 6 + 1]
        smem = cutlass.utils.SmemAllocator()
        keys16 = smem.allocate_tensor(Uint16, cute.make_layout((16384,)), byte_alignment=16)
        scratch = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
        tokens = smem.allocate_tensor(Int64, cute.make_layout((512,)), byte_alignment=16)
        tokens[tx] = Int64(0)
        if cutlass.const_expr(self.blocks):
            blocks = smem.allocate_tensor(Int64, cute.make_layout((2048,)), byte_alignment=16)
            for i in cutlass.range_constexpr(4):
                blocks[tx * 4 + i] = Int64(0)
        for tile in cutlass.range((width + 16383) // 16384, unroll=1):
            first = tile * 16384
            live = cutlass.min(width - first, Int32(16384))
            base = bases[row] + Int64(first)
            for step in cutlass.range((live + 255) // 256, unroll=1):
                start = step * 256 + warp * 16
                scores = self._score16(q, qs, weights, keys, ks, pages, lengths, metadata,
                                       bases, proposals, ps, width, slots, stride, capacity,
                                       proposal_capacity, row, first + start, lane // 4, lane % 4)
                for part in cutlass.range_constexpr(2):
                    col = start + lane // 4 + part * 8
                    if lane % 4 == 0:
                        keys16[(col % 32) * 512 + col // 32] = Uint16(_ordered(scores[part]))
            cute.arch.sync_threads()
            _merge(keys16, tokens, scratch, base, live, causal, tx, lane, warp, False)
            if cutlass.const_expr(self.blocks):
                _merge(keys16, blocks, scratch, base, live, causal, tx, lane, warp, True)
        pitch = 2560 if cutlass.const_expr(self.blocks) else 512
        for i in cutlass.range_constexpr(pitch // 512):
            idx = tx + i * 512
            if cutlass.const_expr(i == 0):
                entry = tokens[tx]
            else:
                entry = blocks[idx - 512]
            result = Int32(-1)
            if entry != 0:
                result = Int32(entry & Int64(0xffffffff))
            output[row * pitch + Int64(idx)] = result


class V41OverlayL20Pilot(V41OverlayCarryPilot):
    blocks = True


class V41OverlayFollowerPilot(V41OverlayTop512Pilot):
    """Decoder follower. positions is the source's Int32 [rows,2048] list.

    Width must be 16384. Source blocks are strictly ascending with -1
    padding, so expanding each block in place preserves logical tie order.
    The metadata causal bound is also the candidate-expansion length.
    """
    block_pitch = 2048
    block_offset = 0

    @cute.jit
    def _logical(self, positions, row, col, width, causal):
        block = positions[row * self.block_pitch + self.block_offset + Int64(col // 8)]
        pos = Int64(-1)
        if block >= 0 and block < 131072 and causal <= Uint64(1048576):
            # _score16 masks pos >= causal before reading any pages.
            pos = Int64(block) * 8 + Int64(col % 8)
        return pos


class V41OverlayPackedFollowerPilot(V41OverlayFollowerPilot):
    """Read the combined Int32 [rows,2560] L20 pilot output directly."""
    block_pitch = 2560
    block_offset = 512
