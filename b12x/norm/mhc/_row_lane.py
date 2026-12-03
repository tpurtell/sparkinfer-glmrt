"""Row-per-lane mHC partial kernel for projections stored as [4H, mixes].

Writes the same FP32 partials as ``MHCPostPrePartialKernel`` (the 25
projection partials per source tile and the 10 packed Gram pairs), bit for
bit, for 32 rows per CTA.

The reference kernel gives each of its 128 threads one hidden column of a
source tile, reduces a value over a warp with a butterfly shuffle and then
adds the four warp sums in order. Here a lane is a row and a warp is a run
of ``columns`` consecutive columns: a thread folds its columns in the
butterfly's order (a balanced pairwise tree over the column index), the
warps' sums go through shared memory, and one thread per row finishes the
tree over the runs of each reference warp and adds the four reference-warp
sums in order. A row's arithmetic depends only on that row's data, never on
the row count or on the lane the row lands in.

Every lane of a warp reads the same projection weights (one address per
load) and its own row's stream values, both with vector loads; a CTA handles
one group of ``group_mixes`` mixes plus that group's Gram or square-sum
terms, so the grid is (source tiles * groups, ceil(rows / 32)).

In fused mode (``pre_only=False``) every thread first forms the post update
``out = post * x + comb^T residual`` rounded to BF16 (group 0 stores it) and
projects the rounded values, which is what a post launch followed by a pre
launch computes.

Operands are dense row-major with 16-byte aligned bases: residual and out
[rows, 4, H], x [rows, H], fn [4H, mixes], prev_post [rows, 4] and
prev_comb [rows, 4, 4].
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    get_ptr_as_int64,
    ld_global_v2_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)

from ._kernels import (
    _MHC_MULT,
    _MIXES,
    _SOURCE_TILE_H,
    _source_tiles_for_hidden,
    _split_k_for_hidden,
    _validate_split_k,
)

_ROWS = 32           # rows per CTA: one per lane
_REFERENCE_WARPS = 4
_REFERENCE_COLUMNS = _SOURCE_TILE_H // _REFERENCE_WARPS
# Packed Gram pairs (see _kernels._GRAM_PAIRS) as stream index pairs.
_GRAM_INDEX = ((0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# Extra values of each group: Gram pair numbers, and -1 for the square sum
# (projection partial 0).
_GROUP_EXTRAS = {
    8: ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, -1)),
    6: ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, -1)),
}


def _pairwise_push(stack: list, value) -> None:
    """Fold ``value`` into a balanced pairwise tree kept as (level, sum) carries."""
    level = 0
    while stack and stack[-1][0] == level:
        value = stack.pop()[1] + value
        level += 1
    stack.append((level, value))


def _pairwise_sum(values):
    stack = []
    for value in values:
        _pairwise_push(stack, value)
    assert len(stack) == 1
    return stack[0][1]


def _bf16_pair(word):
    """The two BF16 values packed in a 32-bit word, widened exactly to FP32."""
    return u32_as_f32(word << Uint32(16)), u32_as_f32(word & Uint32(0xFFFF0000))


@dsl_user_op
def _round_bf16_pair(low: Float32, high: Float32, *, loc=None, ip=None) -> Uint32:
    """Two FP32 values rounded to BF16 in one word, ``low`` in the low half.

    This is the packed conversion the post kernel's stores compile to; the
    scalar conversion breaks exact ties differently.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(low).ir_value(loc=loc, ip=ip), Float32(high).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _f32_asm(text: str, *operands, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip) for value in operands],
            text,
            "=f" + ",f" * len(operands),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Rounded product that is never contracted into a neighbouring add."""
    return _f32_asm("mul.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _fma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return _f32_asm("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


class MHCRowLanePartialKernel:
    """Projection and Gram partials, one row per lane (pre, or fused post + pre)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        split_k: int | None = None,
        pre_only: bool = False,
        columns: int = 8,
        group_mixes: int = 8,
    ):
        self.hidden_size = int(hidden_size)
        self.source_tiles = _source_tiles_for_hidden(self.hidden_size)
        self.split_k = _split_k_for_hidden(self.hidden_size) if split_k is None else int(split_k)
        _validate_split_k(self.hidden_size, self.split_k)
        self.gram_row0 = self.source_tiles
        self.pre_only = bool(pre_only)
        self.columns = int(columns)
        if self.columns not in (4, 8, 16):
            raise ValueError(f"columns must be 4, 8 or 16, got {columns}")
        self.group_mixes = int(group_mixes)
        if self.group_mixes not in _GROUP_EXTRAS:
            raise ValueError(f"group_mixes must be 6 or 8, got {group_mixes}")
        self.extras = _GROUP_EXTRAS[self.group_mixes]
        self.groups = _MIXES // self.group_mixes
        self.values = self.group_mixes + max(len(e) for e in self.extras)
        self.warps = _SOURCE_TILE_H // self.columns
        self.num_threads = 32 * self.warps

    def _storage(self):
        words = self.warps * self.values * _ROWS

        class RowLaneStorage:
            pass

        RowLaneStorage.__annotations__ = {
            "sums": cute.struct.Align[cute.struct.MemRange[Float32, words], 16],
        }
        return cute.struct(RowLaneStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        fn: cute.Tensor,
        partials: cute.Tensor,
        out: cute.Tensor,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        if const_expr(residual.element_type != cutlass.BFloat16):
            raise TypeError("residual must be BFloat16")
        if const_expr(fn.element_type != cutlass.Float32):
            raise TypeError("fn must be Float32")
        if const_expr(partials.element_type != cutlass.Float32):
            raise TypeError("partials must be Float32")
        if const_expr((not self.pre_only) and x.element_type != cutlass.BFloat16):
            raise TypeError("x must be BFloat16")
        if const_expr((not self.pre_only) and out.element_type != cutlass.BFloat16):
            raise TypeError("out must be BFloat16")
        row_blocks = (num_tokens + Int32(_ROWS - 1)) // Int32(_ROWS)
        self.kernel(x, residual, prev_post, prev_comb, fn, partials, out, num_tokens).launch(
            grid=(self.source_tiles * self.groups, row_blocks, 1),
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    def _load_bf16(self, tensor, offset):
        """``columns`` consecutive BF16 values at element ``offset`` as FP32."""
        address = get_ptr_as_int64(tensor, offset)
        if self.columns == 4:
            words = ld_global_v2_u32(address)
        else:
            words = []
            for part in range(self.columns // 8):
                words.extend(ld_global_v4_u32(address + Int64(16 * part)))
        loaded = []
        for word in words:
            loaded.extend(_bf16_pair(word))
        return loaded

    def _load_coefficients(self, row, prev_post, prev_comb, coeff):
        """coeff[5 * j] = post[j], coeff[5 * j + 1 + i] = comb[i, j]: five 16-byte loads per row."""
        post = ld_global_v4_f32(get_ptr_as_int64(prev_post, row * Int64(_MHC_MULT)))
        for index in range(_MHC_MULT):
            coeff[5 * index] = post[index]
        for source in range(_MHC_MULT):
            comb = ld_global_v4_f32(get_ptr_as_int64(
                prev_comb, (row * Int64(_MHC_MULT) + Int64(source)) * Int64(_MHC_MULT)))
            for index in range(_MHC_MULT):
                coeff[5 * index + 1 + source] = comb[index]

    def _post_update(self, row, h0, delta, streams, coeff, out, store):
        """Rounded ``post * x + comb^T residual`` of this thread's columns, as FP32 per stream."""
        updated = []
        for index in range(_MHC_MULT):
            base = 5 * index
            words = []
            for column in range(0, self.columns, 2):
                # The post kernel's operation order: the stream 0 product, then
                # the delta term and streams 1..3 as fused multiply-adds.
                pair = [
                    _fma(streams[3][c], coeff[base + 4],
                         _fma(streams[2][c], coeff[base + 3],
                              _fma(streams[1][c], coeff[base + 2],
                                   _fma(delta[c], coeff[base],
                                        _mul(streams[0][c], coeff[base + 1])))))
                    for c in (column, column + 1)
                ]
                words.append(_round_bf16_pair(pair[0], pair[1]))
            if store:
                address = get_ptr_as_int64(
                    out, (row * Int64(_MHC_MULT) + Int64(index)) * Int64(self.hidden_size) + h0)
                if self.columns == 4:
                    st_global_v2_u32(address, words[0], words[1])
                else:
                    for part in range(self.columns // 8):
                        st_global_v4_u32(address + Int64(16 * part), *words[4 * part:4 * part + 4])
            values = []
            for word in words:
                values.extend(_bf16_pair(word))
            updated.append(values)
        return updated

    def _load_fn(self, fn, k, group):
        """This group's mixes of projection row ``k``."""
        address = get_ptr_as_int64(fn, k * Int64(_MIXES) + Int64(group * self.group_mixes))
        if self.group_mixes == 8:
            return [*ld_global_v4_f32(address), *ld_global_v4_f32(address + Int64(16))]
        loaded = []
        for part in range(self.group_mixes // 2):
            loaded.extend(u32_as_f32(word) for word in ld_global_v2_u32(address + Int64(8 * part)))
        return loaded

    def _group(self, group, row, h0, x, residual, coeff, fn, out, values):
        """Emit one value group's pairwise reduction over this thread's columns."""
        hidden = self.hidden_size
        streams = [
            self._load_bf16(residual, (row * Int64(_MHC_MULT) + Int64(index)) * Int64(hidden) + h0)
            for index in range(_MHC_MULT)
        ]
        if not self.pre_only:
            delta = self._load_bf16(x, row * Int64(hidden) + h0)
            updated = self._post_update(row, h0, delta, streams, coeff, out, group == 0)
            streams = updated
        extras = self.extras[group]
        stacks = [[] for _ in range(self.group_mixes + len(extras))]
        for column in range(self.columns):
            h = h0 + Int64(column)
            r0, r1, r2, r3 = (streams[index][column] for index in range(_MHC_MULT))
            stream = (r0, r1, r2, r3)
            f0 = self._load_fn(fn, h, group)
            f1 = self._load_fn(fn, Int64(hidden) + h, group)
            f2 = self._load_fn(fn, Int64(2 * hidden) + h, group)
            f3 = self._load_fn(fn, Int64(3 * hidden) + h, group)
            for index in range(self.group_mixes):
                _pairwise_push(
                    stacks[index],
                    f0[index] * r0 + f1[index] * r1 + f2[index] * r2 + f3[index] * r3,
                )
            for index, extra in enumerate(extras):
                if extra < 0:
                    term = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
                else:
                    a, b = _GRAM_INDEX[extra]
                    term = stream[a] * stream[b]
                _pairwise_push(stacks[self.group_mixes + index], term)
        for index, stack in enumerate(stacks):
            assert len(stack) == 1
            values[index] = stack[0][1]

    def _total(self, sums, value, lane):
        """Finish the reference reduction of one value for this lane's row."""
        runs = _REFERENCE_COLUMNS // self.columns
        total = Float32(0.0)
        for reference_warp in range(_REFERENCE_WARPS):
            total = total + _pairwise_sum([
                Float32(sums[Int32(reference_warp * runs + run), Int32(value), lane])
                for run in range(runs)
            ])
        return total

    def _store(self, group, value, row, tile, partials, total):
        if value < self.group_mixes:
            partials[row, tile, Int32(1 + group * self.group_mixes + value)] = total
            return
        extra = self.extras[group][value - self.group_mixes]
        if extra < 0:
            partials[row, tile, Int32(0)] = total
        else:
            partials[row, Int32(self.gram_row0) + tile, Int32(extra)] = total

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        prev_post: cute.Tensor,
        prev_comb: cute.Tensor,
        fn: cute.Tensor,
        partials: cute.Tensor,
        out: cute.Tensor,
        num_tokens: Int32,
    ):
        tile_group, row_block, _ = cute.arch.block_idx()
        tidx = cute.arch.thread_idx()[0]
        lane = tidx % Int32(32)
        run = tidx // Int32(32)
        group = tile_group % Int32(self.groups)
        tile = tile_group // Int32(self.groups)
        row32 = row_block * Int32(_ROWS) + lane
        active = row32 < num_tokens
        row = Int64(row32)
        h0 = Int64(tile) * Int64(_SOURCE_TILE_H) + Int64(run) * Int64(self.columns)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        sums = storage.sums.get_tensor(cute.make_layout(
            (self.warps, self.values, _ROWS), stride=(self.values * _ROWS, _ROWS, 1)))

        values = cute.make_rmem_tensor(
            cute.make_layout((self.values,), stride=(1,)), Float32)
        for index in cutlass.range_constexpr(self.values):
            values[index] = Float32(0.0)
        coeff = cute.make_rmem_tensor(
            cute.make_layout((5 * _MHC_MULT,), stride=(1,)), Float32)

        if active:
            if const_expr(not self.pre_only):
                self._load_coefficients(row, prev_post, prev_comb, coeff)
            for candidate in cutlass.range_constexpr(self.groups):
                if group == Int32(candidate):
                    self._group(candidate, row, h0, x, residual, coeff, fn, out, values)

        for index in cutlass.range_constexpr(self.values):
            sums[run, Int32(index), lane] = values[index]
        cute.arch.sync_threads()

        # Value v of every row is finished by warp v % warps.
        if active:
            for index in cutlass.range_constexpr(self.values):
                if run == Int32(index % self.warps):
                    total = self._total(sums, index, lane)
                    for candidate in cutlass.range_constexpr(self.groups):
                        if const_expr(index < self.group_mixes + len(self.extras[candidate])):
                            if group == Int32(candidate):
                                self._store(candidate, index, row, tile, partials, total)


__all__ = ["MHCRowLanePartialKernel"]
