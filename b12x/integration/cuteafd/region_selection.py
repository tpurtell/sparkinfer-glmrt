"""CuTe causal metadata with the shared deterministic, lower-logical-id top-k."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
import torch

from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


class _Selection:
    """Prepare the visible causal prefix only, over a bounded persistent grid.

    The shared radix top-k bounds every read with ``lengths``: it never reads
    ``normalized[visible:]``.  The frozen serving prepare normalized the whole
    capacity extent anyway -- 131,072 entries per row for a checkpoint whose
    runtime extent is 1M tokens -- so a short prompt paid ~128x dead traffic.
    Normalizing ``[0, visible)`` leaves the top-k bit-identical (the masked
    tail is unreachable and its bytes are ignored), and the persistent y grid
    keeps a short prefix from dispatching up to 512 empty tiles per row while
    a full extent still spreads across the SMs.

    ``TARGET_BLOCKS`` sizes the launch: ``ceil(TARGET_BLOCKS / count)`` parts
    per row, capped by the capacity tiles.  A block whose columns start past
    the visible prefix loads one scalar and exits, so the y extent has to stay
    small for short prompts; it still has to expose enough blocks to fill the
    card when every row is at full extent.  In the ``live_rows`` path the
    launch grid stays fixed from the static bucket size (``count * parts``
    CTAs), and ``prepare`` redistributes those CTAs evenly across the active
    ``live * groups`` pairs on device so small-``live`` replays keep full
    parallelism without host-side grid changes.
    """

    # Total blocks the prepare grid aims for.  At the captured serving shape
    # (64 rows x 4 groups, 8K prompt) 1,024 blocks cover the ~263K visible
    # entries once each; the full 131,072-entry extent still gets 1,024 blocks
    # of 256 threads over count=1,024 rows, enough to saturate memory.
    TARGET_BLOCKS = 1024
    MAX_LIVE_EXPAND_CTAS = 2048

    def __init__(self, groups, capacity, *, live_rows_scale: int = 1):
        from b12x.attention.dsa_indexer.tiled_topk import _build_row_topk_kernel, _resolve_smem_candidate_capacity
        self.groups, self.capacity = groups, capacity
        self.tiles = (capacity + 255) // 256
        # The top-k returns ascending ids through a bitmap over its two candidate buffers, 64
        # regions per slot. A longer row would keep arrival order, which changes from run to
        # run and with it the bits of the attention sum.
        self.topk = _build_row_topk_kernel(512, False,
            max(_resolve_smem_candidate_capacity(topk=512), (capacity + 63) // 64), True, True,
            live_rows_scale=live_rows_scale)

    @cute.jit
    def _launch(self, scores: cute.Pointer, positions: cute.Pointer,
                requests: cute.Pointer, selected: cute.Pointer,
                normalized: cute.Pointer, lengths: cute.Pointer,
                values: cute.Pointer, ids: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        count = rows * self.groups
        if rows > Int32(0):
            # Runtime row count, runtime grid: ceil(TARGET_BLOCKS/count) parts
            # per row, never more capacity tiles than the extent has.
            parts = min((Int32(self.TARGET_BLOCKS) + count - Int32(1)) // count,
                        Int32(self.tiles))
            if cutlass.const_expr(live_rows_ptr is None):
                self.prepare(scores, positions, requests, normalized, lengths).launch(
                    grid=(count, parts, 1), block=(256, 1, 1), stream=stream)
            else:
                self.prepare(scores, positions, requests, normalized, lengths,
                             rows, live_rows_ptr).launch(
                    grid=(count * parts, 1, 1), block=(256, 1, 1), stream=stream)
            score_tensor = cute.make_tensor(normalized, cute.make_layout((Int64(count) * self.capacity,)))
            length_tensor = cute.make_tensor(lengths, cute.make_layout((count,)))
            value_tensor = cute.make_tensor(values, cute.make_layout((Int64(count) * 512,)))
            id_tensor = cute.make_tensor(ids, cute.make_layout((Int64(count) * 512,)))
            if cutlass.const_expr(live_rows_ptr is None):
                self.topk(score_tensor, length_tensor, length_tensor, value_tensor, id_tensor,
                          value_tensor, id_tensor, length_tensor, Int32(0), count,
                          Int32(self.capacity), Int32(0), Int32(0), Int32(1), Int32(1),
                          Int32(512), Int32(0), Int32(self.capacity), Int32(0), Int32(1),
                          Int32(1), Int32(0), stream)
                self.expand(ids, positions, requests, selected).launch(
                    grid=(count, 17, 1), block=(256, 1, 1), stream=stream)
            else:
                self.topk(score_tensor, length_tensor, length_tensor, value_tensor, id_tensor,
                          value_tensor, id_tensor, length_tensor, Int32(0), count,
                          Int32(self.capacity), Int32(0), Int32(0), Int32(1), Int32(1),
                          Int32(512), Int32(0), Int32(self.capacity), Int32(0), Int32(1),
                          Int32(1), Int32(0), stream, live_rows_ptr)
                expand_grid = Int32(min(Int64(count) * Int64(17), Int64(self.MAX_LIVE_EXPAND_CTAS)))
                self.expand(ids, positions, requests, selected, rows, live_rows_ptr).launch(
                    grid=(expand_grid, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, scores: cute.Pointer, positions: cute.Pointer,
                 requests: cute.Pointer, selected: cute.Pointer,
                 normalized: cute.Pointer, lengths: cute.Pointer,
                 values: cute.Pointer, ids: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(scores, positions, requests, selected, normalized, lengths,
                     values, ids, rows, stream)

    @cute.kernel
    def prepare(self, scores: cute.Pointer, positions: cute.Pointer,
                requests: cute.Pointer, normalized: cute.Pointer, lengths: cute.Pointer,
                rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            row, part, _ = cute.arch.block_idx()
            query = row // self.groups
            _, parts, _ = cute.arch.grid_dim()
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            total_ctas = Int32(cute.arch.grid_dim()[0])
            linear_cta = Int32(cute.arch.block_idx()[0])
            active_pairs = live * Int32(self.groups)
            parts = min(total_ctas // active_pairs, Int32(self.tiles))
            part = linear_cta // active_pairs
            if part >= parts:
                exit_thread()
            row = linear_cta - part * active_pairs
            query = row // Int32(self.groups)
        thread, _, _ = cute.arch.thread_idx()
        visible = min(max(positions[query].to(Int64) // 8, Int64(0)), Int64(self.capacity))
        if requests[query] < 0:
            visible = Int64(0)
        if (part == 0) & (thread == 0):
            lengths[row] = Int32(visible)
        base = Int64(row) * self.capacity
        column = part * 256 + thread
        stride = parts * 256
        visible32 = Int32(visible)
        while column < visible32:
            offset = base + Int64(column)
            score = Float32(scores[offset])
            # IEEE +/-0 compare equal in the oracle. Radix ordering must see one
            # representation so its exact lower-id tie order remains identical.
            if score == Float32(0):
                score = Float32(0)
            normalized[offset] = score
            column = column + stride

    @cute.kernel
    def expand(self, ids: cute.Pointer, positions: cute.Pointer,
               requests: cute.Pointer, selected: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            row, tile, _ = cute.arch.block_idx()
            query = row // self.groups
            thread, _, _ = cute.arch.thread_idx()
            column = tile * 256 + thread
            if column < 4104:
                position = positions[query].to(Int64)
                region = position // 8
                if column < 4096:
                    region = ids[Int64(row) * 512 + column // 8].to(Int64)
                token = region * 8 + column % 8
                result = Int32(-1)
                if (requests[query] >= 0) & (region >= 0) & (token <= position):
                    result = Int32(token)
                selected[Int64(row) * 4104 + column] = result
        else:
            live = load_live_rows(rows, live_rows_ptr)
            if live <= Int32(0):
                exit_thread()
            active_tiles = live.to(Int64) * Int64(self.groups * 17)
            bid = Int64(cute.arch.block_idx()[0])
            if bid >= active_tiles:
                exit_thread()
            grid_stride = Int64(cute.arch.grid_dim()[0])
            thread, _, _ = cute.arch.thread_idx()
            t = bid
            while t < active_tiles:
                row = t // Int64(17)
                tile = Int32(t - row * Int64(17))
                query = row // Int64(self.groups)
                column = tile * Int32(256) + Int32(thread)
                if column < Int32(4104):
                    position = positions[query].to(Int64)
                    region = position // Int64(8)
                    if column < Int32(4096):
                        region = ids[row * Int64(512) + Int64(column // Int32(8))].to(Int64)
                    token = region * Int64(8) + Int64(column % Int32(8))
                    result = Int32(-1)
                    if (requests[query] >= Int32(0)) & (region >= Int64(0)) & (token <= position):
                        result = Int32(token)
                    selected[row * Int64(4104) + Int64(column)] = result
                t += grid_stride


class _SelectionLive:
    def __init__(self, inner: _Selection):
        self.inner = inner

    @cute.jit
    def __call__(self, scores: cute.Pointer, positions: cute.Pointer,
                 requests: cute.Pointer, selected: cute.Pointer,
                 normalized: cute.Pointer, lengths: cute.Pointer,
                 values: cute.Pointer, ids: cute.Pointer,
                 live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(scores, positions, requests, selected, normalized, lengths,
                           values, ids, rows, stream, live_rows_ptr=live_rows_ptr)


class _Sliding:
    @cute.jit
    def _launch(self, positions: cute.Pointer, requests: cute.Pointer,
                selected: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(positions, requests, selected).launch(
                grid=(rows, 2, 1), block=(256, 1, 1), stream=stream)
        else:
            if rows > Int32(0):
                self.kernel(positions, requests, selected, rows, live_rows_ptr).launch(
                    grid=(rows, 2, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, positions: cute.Pointer, requests: cute.Pointer,
                 selected: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(positions, requests, selected, rows, stream)

    @cute.kernel
    def kernel(self, positions: cute.Pointer, requests: cute.Pointer, selected: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row, tile, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        thread, _, _ = cute.arch.thread_idx()
        column = tile * 256 + thread
        token = positions[row].to(Int64) - 511 + column
        result = Int32(-1)
        if (requests[row] >= 0) & (token >= 0):
            result = Int32(token)
        selected[Int64(row) * 512 + column] = result


class _SlidingLive:
    def __init__(self, inner: _Sliding):
        self.inner = inner

    @cute.jit
    def __call__(self, positions: cute.Pointer, requests: cute.Pointer,
                 selected: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.inner._launch(positions, requests, selected, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_region_selection_aot(*, groups, capacity, live_rows: bool = False):
    _validate_live_rows(live_rows)
    groups, capacity = int(groups), int(capacity)
    if min(groups, capacity) <= 0:
        raise ValueError("positive provider groups and summary capacity required")
    inner = _Selection(groups, capacity, live_rows_scale=groups if live_rows else 1)
    launch = _SelectionLive(inner) if live_rows else inner
    program = compile_program(launch, name="region_selection", operands=with_live_rows((
        Operand("scores", torch.float32, f"[rows,{groups},{capacity}]"),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("requests", torch.int32, "[rows]", align=4),
        Operand("selected", torch.int32, f"[rows,{groups},4104]", "out", align=4),
        Operand("normalized", torch.float32, f"[rows,{groups},{capacity}]", "scratch"),
        Operand("lengths", torch.int32, f"[rows,{groups}]", "scratch", align=4),
        Operand("values", torch.float32, f"[rows,{groups},512]", "scratch"),
        Operand("ids", torch.int32, f"[rows,{groups},512]", "scratch", align=4)), live_rows),
        scalars=(Scalar("rows"),), key=(groups, capacity) + (("live_rows",) if live_rows else ()),
        geometry=dict(groups=groups, capacity=capacity, topk=512, region_tokens=8,
                      **({"live_rows": True} if live_rows else {})),
        scratch={"normalized": lambda rows: rows * groups * capacity * 4,
                 "lengths": lambda rows: rows * groups * 4,
                 "values": lambda rows: rows * groups * 512 * 4,
                 "ids": lambda rows: rows * groups * 512 * 4})
    return program


def compile_sliding_positions_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _Sliding()
    launch = _SlidingLive(inner) if live_rows else inner
    return compile_program(launch, name="sliding_positions", operands=with_live_rows((
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("requests", torch.int32, "[rows]", align=4),
        Operand("selected", torch.int32, "[rows,512]", "out", align=4)), live_rows),
        scalars=(Scalar("rows"),), key=(512,) + (("live_rows",) if live_rows else ()),
        geometry=dict(window=512, **({"live_rows": True} if live_rows else {})))
