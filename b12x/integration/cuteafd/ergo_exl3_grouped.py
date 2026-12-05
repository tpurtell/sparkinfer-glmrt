"""Device-grouped local Ergo EXL3 K4 MUL1 rank, fixed native M16 route.

Same native dequantizer, split-K traversal, H128/F16 ingress and BF16 ReLU2
boundary as ergo_exl3_rank. All grouping and expert selection occurs on the
device. One compact route plane (no per-expert capacity padding); the weight
address table points into the retained, exact H128-unit-major arenas. The
rank writes unweighted BF16 partials in original row-slot order.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cuda.bindings import driver as cuda

from b12x._lib.intrinsics import ld_global_nc_u32, weight_stream_policy
from b12x.gemm.trellis_linear._native import NativeTrellisLinear, decode_tile
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from ._common import Operand, Scalar, compile_program
from ._fp8_moe_kernels import META_HEAD, MoePrep, meta_words
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .ergo_exl3_rank import HIDDEN, INTERMEDIATE, EXPERTS, TOPK, MUL1
from .pointwise import _mul, _view
from .trellis_linear import geometry

LOCAL_WIDTHS = (2048, 4096)
TILE_ROWS = 16


def _tiles(pairs):
    groups = min(pairs, EXPERTS)
    return groups + (pairs - groups) // TILE_ROWS


def scratch_extents(width, rows):
    if width not in LOCAL_WIDTHS or not 1 <= rows <= 4096:
        raise ValueError("local Ergo EXL3 requires TP1/2 and rows 1..4096")
    pairs = rows * TOPK
    split_stride = max(8 * width, ((width + 1023) // 1024) * HIDDEN)
    return dict(meta=meta_words(EXPERTS, _tiles(pairs)) * 4,
                pair_indices=pairs * 4, pair_pos=pairs * 4,
                rotated=pairs * HIDDEN * 2,
                partial=pairs * split_stride * 4,
                accum=pairs * HIDDEN * 4,
                activation=pairs * width * 2)


class _GroupedM16(NativeTrellisLinear):
    """Same fixed K4 native M16 MMA and ordered reduction as _legacy.

    MoePrep's compact M16 tile descriptor supplies expert and grouped-row
    start. Each group may have a tail; those A fragments are neutral and
    never stored. Unlike the four-dense-projection grouped ABI this accepts
    a runtime device table of 256 exact expert plane addresses.
    """

    @cute.jit
    def grouped(self, rotated, addresses, meta, partial, accum,
                tiles: Int32, pairs: Int32, cta_limit: Int32, stream: cuda.CUstream):
        self.multiply_routed(_view(rotated), _view(addresses), _view(meta), _view(partial)).launch(
            grid=(min(tiles * Int32(self.n // 128 * self.splits), cta_limit), 1, 1),
            block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
        self.reduce_routed(_view(partial), _view(accum), _view(meta)).launch(
            grid=(min(pairs * Int32(self.n // 128), cta_limit), 1, 1),
            block=(128, 1, 1), stream=stream)

    @cute.kernel
    def multiply_routed(self, input, addresses, meta, partial):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        tiles = Int32(self.n // 128 * self.splits)
        x = input.iterator.toint()
        while task < meta[1] * tiles:
            tile_id = task // tiles
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 128)
            code = meta[META_HEAD + 3 * EXPERTS + tile_id]
            expert, chunk = code & Int32(65535), code >> Int32(16)
            begin = meta[META_HEAD + EXPERTS + expert]
            end = begin + meta[META_HEAD + expert]
            # Exact packed weight plane; up is column-unit-major, down is
            # input-unit-major. Offsets stay native K4 bytes, never widened.
            payload_ptr = addresses[expert * Int32(6) + Int32(3 if self.input_units else 0)]
            policy = weight_stream_policy((chunk + Int32(1) ==
                (meta[META_HEAD + expert] + Int32(15)) // Int32(16)).to(Int32))
            row0 = begin + chunk * Int32(16) + lane // Int32(4)
            row1 = row0 + Int32(8)
            total = cute.make_rmem_tensor((4, 4), Float32)
            total.fill(Float32(0.0))
            for block in cutlass.range(8):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((4, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        k = kb * Int32(128) + Int32(k16 * 16) + (lane & Int32(3)) * Int32(2)
                        a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if row0 < end:
                            addr = x + (row0.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a0, a2 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        if row1 < end:
                            addr = x + (row1.to(Int64) * Int64(self.k) + k.to(Int64)) * Int64(2)
                            a1, a3 = ld_global_nc_u32(addr), ld_global_nc_u32(addr + Int64(16))
                        for n16 in cutlass.range_constexpr(2):
                            tile = nb * Int32(self.k // 16 * 8) + (kb * Int32(8) + Int32(k16)) * Int32(8) + warp * Int32(2) + Int32(n16)
                            if cutlass.const_expr(self.input_units):
                                tile = kb * Int32(self.n // 16 * 8) + nb * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                            b0, b1, b2, b3 = decode_tile(payload_ptr, tile, lane, self.bits, self.e4m3, self.mul1, policy)
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3],
                                a0, a1, a2, a3, b0, b1)
                            acc[2*n16, 0], acc[2*n16, 1], acc[2*n16, 2], acc[2*n16, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = self.mma(
                                acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3],
                                a0, a1, a2, a3, b2, b3)
                            acc[2*n16+1, 0], acc[2*n16+1, 1], acc[2*n16+1, 2], acc[2*n16+1, 3] = d0, d1, d2, d3
                    # The full ingress channel scales have already been
                    # applied before H128. E2's block scale is exactly one.
                    for n in cutlass.range_constexpr(4):
                        for v in cutlass.range_constexpr(4):
                            total[n, v] = total[n, v] + acc[n, v] * Float32(1.)
            for n in cutlass.range_constexpr(4):
                col = nb * Int32(128) + warp * Int32(32) + Int32(n*8) + (lane & Int32(3)) * Int32(2)
                at = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)
                if row0 < end:
                    partial[at], partial[at + Int64(1)] = total[n, 0], total[n, 1]
                if row1 < end:
                    at += Int64(8 * self.splits * self.n)
                    partial[at], partial[at + Int64(1)] = total[n, 2], total[n, 3]
            task += step

    @cute.kernel
    def reduce_routed(self, partial, output, meta):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        # Same ascending split additions as native reduce, no atomic sums.
        while task < meta[2] * Int32(self.n // 128):
            row = task // Int32(self.n // 128)
            col = task % Int32(self.n // 128) * Int32(128) + tid
            total = Float32(0.0)
            for split in cutlass.range(self.splits):
                total += partial[(row.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n) + col.to(Int64)]
            output[row.to(Int64) * Int64(self.n) + col.to(Int64)] = total
            task += step


class _RoutedTransform:
    """H128 input/output transform with the original route's own FP16 suh/svh."""
    def __init__(self, features, plane, ingress, gather=False, relu2=False, scatter=False):
        self.features = features
        self.plane = plane
        self.ingress, self.gather, self.relu2, self.scatter = ingress, gather, relu2, scatter

    @cute.jit
    def __call__(self, source, ids, addresses, meta, pair_indices, output,
                 pairs: Int32, cta_limit: Int32, stream: cuda.CUstream):
        self.kernel(*(_view(p) for p in (source, ids, addresses, meta, pair_indices, output))).launch(
            grid=(min((pairs * Int32(self.features // 128) + Int32(3)) // Int32(4), cta_limit), 1, 1),
            block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x, ids, addresses, meta, pair_indices, y):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)
        blocks = Int32(self.features // 128)
        while task < meta[2] * blocks:
            row, block = task // blocks, task % blocks
            slot = pair_indices[row]
            expert = ids[slot]
            s_ptr = cute.make_ptr(Float16, addresses[expert * Int32(6) + Int32(self.plane)],
                                  cute.AddressSpace.gmem, assumed_align=16)
            s = _view(s_ptr)
            col = block * Int32(128) + lane * Int32(4)
            src_row = slot // Int32(TOPK) if cutlass.const_expr(self.gather) else row
            dst_row = slot if cutlass.const_expr(self.scatter) else row
            at = src_row.to(Int64) * Int64(self.features) + col.to(Int64)
            dst = dst_row.to(Int64) * Int64(self.features) + col.to(Int64)
            v0, v1 = x[at].to(Float32), x[at + Int64(1)].to(Float32)
            v2, v3 = x[at + Int64(2)].to(Float32), x[at + Int64(3)].to(Float32)
            s0, s1 = s[col].to(Float32), s[col + Int32(1)].to(Float32)
            s2, s3 = s[col + Int32(2)].to(Float32), s[col + Int32(3)].to(Float32)
            if cutlass.const_expr(self.ingress):
                v0, v1, v2, v3 = _mul(v0,s0), _mul(v1,s1), _mul(v2,s2), _mul(v3,s3)
            h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
            if cutlass.const_expr(not self.ingress):
                h0, h1, h2, h3 = h0*s0, h1*s1, h2*s2, h3*s3
            if cutlass.const_expr(self.relu2):
                h0 = cutlass.max(BFloat16(h0).to(Float32), Float32(0.0))
                h1 = cutlass.max(BFloat16(h1).to(Float32), Float32(0.0))
                h2 = cutlass.max(BFloat16(h2).to(Float32), Float32(0.0))
                h3 = cutlass.max(BFloat16(h3).to(Float32), Float32(0.0))
                h0, h1, h2, h3 = _mul(h0,h0), _mul(h1,h1), _mul(h2,h2), _mul(h3,h3)
            y[dst], y[dst + Int64(1)] = h0.to(y.element_type), h1.to(y.element_type)
            y[dst + Int64(2)], y[dst + Int64(3)] = h2.to(y.element_type), h3.to(y.element_type)
            task += step


class _Rank:
    def __init__(self, width, max_rows):
        self.width, self.max_rows = width, max_rows
        pairs = max_rows * TOPK
        self.prep = MoePrep(experts=EXPERTS, top_k=TOPK, pad=1, max_tiles=_tiles(pairs),
                            tile_rows=TILE_ROWS, chunked=True, pair_indices=True)
        self.up_in = _RoutedTransform(HIDDEN, 1, True, gather=True)
        self.up_out = _RoutedTransform(width, 2, False, relu2=True)
        self.down_in = _RoutedTransform(width, 4, True)
        self.down_out = _RoutedTransform(HIDDEN, 5, False, scatter=True)
        self.up = _GroupedM16(geometry(HIDDEN, width, bits=4, codebook="mul1",
            max_rows=pairs, sharded_side=1, rotation_count=1))
        self.down = _GroupedM16(geometry(width, HIDDEN, bits=4, codebook="mul1",
            max_rows=pairs, sharded_side=2, rotation_count=1))

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, addresses: cute.Pointer,
                 meta: cute.Pointer, pair_indices: cute.Pointer, pair_pos: cute.Pointer,
                 rotated: cute.Pointer, partial: cute.Pointer, accum: cute.Pointer,
                 activation: cute.Pointer, out: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            pairs = rows * Int32(TOPK)
            groups = min(pairs, Int32(EXPERTS))
            tiles = groups + (pairs - groups) // Int32(TILE_ROWS)
            self.prep(ids, meta, pair_indices, pair_pos, rows, pairs, stream)
            self.clear_masked(_view(ids), _view(out), pairs).launch(
                grid=(min(pairs, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
            self.up_in(x, ids, addresses, meta, pair_indices, rotated, pairs, cta_limit, stream)
            self.up.grouped(rotated, addresses, meta, partial, accum, tiles, pairs, cta_limit, stream)
            self.up_out(accum, ids, addresses, meta, pair_indices, activation, pairs, cta_limit, stream)
            self.down_in(activation, ids, addresses, meta, pair_indices, rotated, pairs, cta_limit, stream)
            self.down.grouped(rotated, addresses, meta, partial, accum, tiles, pairs, cta_limit, stream)
            self.down_out(accum, ids, addresses, meta, pair_indices, out, pairs, cta_limit, stream)

    @cute.kernel
    def clear_masked(self, ids, out, pairs: Int32):
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        while task < pairs:
            if ids[task] < Int32(0) or ids[task] >= Int32(EXPERTS):
                for col in cutlass.range(tid, HIDDEN, 128, unroll=1):
                    out[task.to(Int64) * Int64(HIDDEN) + col.to(Int64)] = BFloat16(0.0)
            task += step


class _RankLive:
    def __init__(self, inner: _Rank):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, addresses: cute.Pointer,
                 meta: cute.Pointer, pair_indices: cute.Pointer, pair_pos: cute.Pointer,
                 rotated: cute.Pointer, partial: cute.Pointer, accum: cute.Pointer,
                 activation: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        if rows > Int32(0) and rows <= Int32(self.inner.max_rows) and cta_limit > Int32(0):
            pairs = rows * Int32(TOPK)
            groups = min(pairs, Int32(EXPERTS))
            tiles = groups + (pairs - groups) // Int32(TILE_ROWS)
            self.inner.prep._launch(ids, meta, pair_indices, pair_pos, rows, pairs, stream,
                                    live_rows_ptr=live_rows_ptr)
            self.clear_masked(_view(ids), _view(out), rows, live_rows_ptr).launch(
                grid=(min(pairs, cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
            self.inner.up_in(x, ids, addresses, meta, pair_indices, rotated, pairs, cta_limit, stream)
            self.inner.up.grouped(rotated, addresses, meta, partial, accum, tiles, pairs, cta_limit, stream)
            self.inner.up_out(accum, ids, addresses, meta, pair_indices, activation, pairs, cta_limit, stream)
            self.inner.down_in(activation, ids, addresses, meta, pair_indices, rotated, pairs, cta_limit, stream)
            self.inner.down.grouped(rotated, addresses, meta, partial, accum, tiles, pairs, cta_limit, stream)
            self.inner.down_out(accum, ids, addresses, meta, pair_indices, out, pairs, cta_limit, stream)

    @cute.kernel
    def clear_masked(self, ids, out, rows: Int32, live_rows_ptr: cute.Pointer):
        live_pairs = load_live_rows(rows, live_rows_ptr) * Int32(TOPK)
        if live_pairs <= Int32(0):
            exit_thread()
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        while task < live_pairs:
            if ids[task] < Int32(0) or ids[task] >= Int32(EXPERTS):
                for col in cutlass.range(tid, HIDDEN, 128, unroll=1):
                    out[task.to(Int64) * Int64(HIDDEN) + col.to(Int64)] = BFloat16(0.0)
            task += step


def compile_ergo_exl3_grouped_aot(*, width, max_rows=4096, live_rows: bool = False):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    scratch_extents(width, max_rows)
    rank = _Rank(width, max_rows)
    program_launch = _RankLive(rank) if live_rows else rank
    return compile_program(program_launch, name=f"ergo_exl3_grouped_{width}",
        operands=with_live_rows((
            Operand("x", torch.bfloat16, "[rows,8192]"),
            Operand("ids", torch.int32, "[rows,8]", align=4),
            Operand("addresses", torch.int64, "[256,6]"),
            Operand("meta", torch.int32, "[meta_words]", "scratch"),
            Operand("pair_indices", torch.int32, "[rows,8]", "scratch"),
            Operand("pair_pos", torch.int32, "[rows,8]", "scratch"),
            Operand("rotated", torch.float16, "[rows,8,8192]", "scratch"),
            Operand("partial", torch.float32, "[rows,8,split_stride]", "scratch"),
            Operand("accum", torch.float32, "[rows,8,8192]", "scratch"),
            Operand("activation", torch.bfloat16, f"[rows,8,{width}]", "scratch"),
            Operand("out", torch.bfloat16, "[rows,8,8192]", "out"),
        ), live_rows),
        scalars=(Scalar("rows"), Scalar("cta_limit")),
        key=(width, max_rows) + (("live_rows",) if live_rows else ()),
        geometry=dict(hidden=HIDDEN, intermediate=INTERMEDIATE, width=width, experts=EXPERTS,
                      topk=TOPK, bits=4, codebook="mul1", multiplier=MUL1, unit=128,
                      activation="relu2", projections=["up", "down"], max_rows=max_rows,
                      arithmetic_route="native_legacy_m16_device_grouped", output_dtype="bf16",
                      address_table_order=["up_trellis","up_suh","up_svh","down_trellis","down_suh","down_svh"],
                      **({"live_rows": True} if live_rows else {})),
        scratch={key: (lambda rows, key=key: scratch_extents(width, rows)[key])
                 for key in scratch_extents(width, max_rows)}, doc=__doc__)
