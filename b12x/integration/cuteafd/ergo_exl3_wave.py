"""One graph-capturable Ergo EXL3 Spark wave, including checked wire replies.

The six addresses per expert follow ergo_exl3_grouped. Widths are the exact
owned H128 extents (up N-major, down K-major), never a padded payload. The
caller binds valid widths <= width and a stable address table before capture.
IDs outside the local expert range produce zero replies. The live row count
bounds work within the launch bucket, leaving inactive output rows untouched.
The F32 rank result remains available in restored for exact comparisons.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    ld_global_nc_u32, ld_global_nc_v4_u32, st_global_v2_f32, st_global_v4_f32,
    u32_as_f32, weight_stream_policy,
)
from b12x.gemm.trellis_linear._native import (
    NativeTrellisLinear, _decode_k6_pair_shfl, decode_tile_from_base,
)
from b12x.moe._shared.kernels.w4a16.expert_partial import ExpertPartialChecked
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from ._common import Operand, Scalar, compile_program
from ._fp8_moe_kernels import META_HEAD, MoePrep, meta_words
from ._live_rows import load_live_rows, live_rows_operand
from .ergo_exl3_grouped import _RoutedTransform
from .ergo_exl3_rank import HIDDEN, TOPK, MUL1
from .pointwise import _mul, _view
from .trellis_linear import geometry


def _tiles(pairs, experts):
    groups = min(pairs, experts)
    return groups + (pairs - groups) // 16


class _Projection(NativeTrellisLinear):
    """Four warps per N64, each warp streaming a single native N16 stripe."""

    def __init__(self, k, n, bits, side, experts, cap):
        super().__init__(geometry(k, n, bits=bits, codebook="mul1", max_rows=cap,
                                  sharded_side=side, rotation_count=1))
        self.experts = experts

    @cute.jit
    def run(self, rotated, addresses, widths, meta, partial, pairs, limit, stream):
        self.multiply_wave(*(_view(p) for p in (rotated, addresses, widths, meta, partial))).launch(
            grid=(min(pairs * Int32(self.n // 64 * self.splits), limit), 1, 1),
            block=(128, 1, 1), stream=stream)

    @cute.kernel
    def multiply_wave(self, rotated, addresses, widths, meta, partial):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task, step = Int32(cute.arch.block_idx()[0]), Int32(cute.arch.grid_dim()[0])
        stripes = Int32(self.n // 64 * self.splits)
        while task < meta[1] * stripes:
            code = meta[META_HEAD + 3 * self.experts + task // stripes]
            expert, chunk = code & Int32(65535), code >> Int32(16)
            split = task % Int32(self.splits)
            nb = (task // Int32(self.splits)) % Int32(self.n // 64)
            units = widths[expert] // Int32(128)
            k_units, n_units = Int32(self.k // 128), units
            if cutlass.const_expr(self.input_units):
                k_units, n_units = units, Int32(self.n // 128)
            if nb < n_units * Int32(2) and split * Int32(8) < k_units:
                count = meta[META_HEAD + expert]
                begin = meta[META_HEAD + self.experts + expert]
                end = begin + count
                row0 = begin + chunk * Int32(16) + lane // Int32(4)
                row1 = row0 + Int32(8)
                # Clamp tail lanes to one live row. This keeps the inner
                # loop branch-free without touching a padded activation.
                x = Int64(rotated.iterator.toint()) + (lane & Int32(3)).to(Int64) * Int64(4)
                x0 = x + min(row0, end - Int32(1)).to(Int64) * Int64(self.k * 2)
                x1 = x + min(row1, end - Int32(1)).to(Int64) * Int64(self.k * 2)
                base = addresses[expert * Int32(6) + Int32(3 if self.input_units else 0)]
                tile = nb // Int32(2) * Int32(self.k // 128 * 64)
                if cutlass.const_expr(self.input_units):
                    tile = nb // Int32(2) * Int32(64)
                tile += (nb & Int32(1)) * Int32(4) + warp
                base += tile.to(Int64) * Int64(32 * self.bits)
                if cutlass.const_expr(self.bits == 6):
                    # Two lanes cover three ring words. Load their overlapping
                    # pairs and shuffle the preceding word for the 16-bit halo.
                    word = (lane >> Int32(1)) * Int32(3) + (lane & Int32(1))
                    base += word.to(Int64) * Int64(4)
                    prev = (lane + Int32(31)) & Int32(31)
                    shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
                policy = weight_stream_policy(((chunk + Int32(1)) * Int32(16) >= count).to(Int32))
                total = cute.make_rmem_tensor((2, 4), Float32)
                total.fill(Float32(0.0))
                # Match _legacy's eight independent K128 sums per split.
                for block in cutlass.range(min(Int32(8), k_units - split * Int32(8)), unroll=1):
                    kb = split * Int32(8) + block
                    ka = kb.to(Int64) * Int64(256)
                    kb_base = base + kb.to(Int64) * Int64(64 * 32 * self.bits * (
                        self.n // 128 if self.input_units else 1))
                    acc = cute.make_rmem_tensor((2, 4), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32(x0 + ka + Int64(k16 * 32))
                        a1 = ld_global_nc_u32(x1 + ka + Int64(k16 * 32))
                        a2 = ld_global_nc_u32(x0 + ka + Int64(k16 * 32 + 16))
                        a3 = ld_global_nc_u32(x1 + ka + Int64(k16 * 32 + 16))
                        if cutlass.const_expr(self.bits == 6):
                            b = _decode_k6_pair_shfl(kb_base, k16 * 1536, prev, shift,
                                                     False, True, False, policy)
                        else:
                            b = decode_tile_from_base(kb_base + Int64(k16 * 8 * 32 * self.bits),
                                                      lane, self.bits, False, True, policy)
                        for j in cutlass.range_constexpr(2):
                            d = self.mma(acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3],
                                         a0, a1, a2, a3, b[2*j], b[2*j+1])
                            for v in cutlass.range_constexpr(4):
                                acc[j, v] = d[v]
                    for j in cutlass.range_constexpr(2):
                        for v in cutlass.range_constexpr(4):
                            total[j, v] += acc[j, v]
                col = nb * Int32(64) + warp * Int32(16) + (lane & Int32(3)) * Int32(2)
                off = (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                dest = Int64(partial.iterator.toint()) + (off + col.to(Int64)) * Int64(4)
                for j in cutlass.range_constexpr(2):
                    if row0 < end:
                        st_global_v2_f32(dest + Int64(j * 32), total[j, 0], total[j, 1])
                    if row1 < end:
                        st_global_v2_f32(dest + Int64(j * 32 + 8 * self.splits * self.n * 4),
                                         total[j, 2], total[j, 3])
            task += step

    @cute.kernel
    def finish(self, partial, ids, addresses, widths, pos, output, row_map, rows: Int32, live):
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        task = Int32(cute.arch.block_idx()[0]) * Int32(4) + warp
        step = Int32(cute.arch.grid_dim()[0]) * Int32(4)
        blocks = Int32(self.n // 128)
        active = load_live_rows(rows, live)
        if cutlass.const_expr(self.input_units):
            # The checked writer skips out-of-range source rows.
            idx = task
            while idx < rows:
                if lane == Int32(0):
                    row_map[idx] = Uint32(cutlass.select_(idx < active, idx, rows))
                idx += step
        while task < active * Int32(TOPK) * blocks:
            slot, block = task // blocks, task % blocks
            row = pos[slot]
            col = block * Int32(128) + lane * Int32(4)
            h = cute.make_rmem_tensor((4,), Float32)
            h.fill(Float32(0.0))
            if row >= Int32(0):
                expert = ids[slot]
                width = widths[expert]
                if block * Int32(128) < width or cutlass.const_expr(self.input_units):
                    off = row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)
                    base = Int64(partial.iterator.toint()) + off * Int64(4)
                    for s in cutlass.range_constexpr(self.splits):
                        if cutlass.const_expr(not self.input_units or s == 0) or width > Int32(s * 1024):
                            v = ld_global_nc_v4_u32(base + Int64(s * self.n * 4))
                            for j in cutlass.range_constexpr(4):
                                h[j] += u32_as_f32(v[j])
                    vals = _w4a8_had128_quad(h[0], h[1], h[2], h[3], lane)
                    at = expert * Int32(6)
                    scale = _view(cute.make_ptr(Float16, addresses[at + Int32(5 if self.input_units else 2)],
                                                cute.AddressSpace.gmem, assumed_align=16))
                    for j in cutlass.range_constexpr(4):
                        h[j] = vals[j] * scale[col + Int32(j)].to(Float32)
                    if cutlass.const_expr(not self.input_units):
                        # Preserve both BF16 rounding points on the ReLU² boundary.
                        suh = _view(cute.make_ptr(Float16, addresses[at + Int32(4)],
                                                  cute.AddressSpace.gmem, assumed_align=16))
                        for j in cutlass.range_constexpr(4):
                            r = cutlass.max(BFloat16(h[j]).to(Float32), Float32(0.0))
                            a = BFloat16(_mul(r, r)).to(Float32)
                            h[j] = _mul(a, suh[col + Int32(j)].to(Float32))
                        rotated = _w4a8_had128_quad(h[0], h[1], h[2], h[3], lane)
                        dst = row.to(Int64) * Int64(self.n) + col.to(Int64)
                        for j in cutlass.range_constexpr(4):
                            output[dst + Int64(j)] = Float16(rotated[j])
            if cutlass.const_expr(self.input_units):
                dst = slot.to(Int64) * Int64(self.n) + col.to(Int64)
                st_global_v4_f32(Int64(output.iterator.toint()) + dst * Int64(4), h[0], h[1], h[2], h[3])
            task += step


class _Wave:
    def __init__(self, width, experts, bits, cap, fmt):
        self.width, self.experts, self.cap = width, experts, cap
        self.prep = MoePrep(experts=experts, top_k=TOPK, pad=1, max_tiles=_tiles(cap * TOPK, experts),
                            tile_rows=16, chunked=True, pair_indices=True)
        self.prep.threads = max(experts, 256)
        self.ingress = _RoutedTransform(HIDDEN, 1, True, gather=True)
        self.up = _Projection(HIDDEN, width, bits, 1, experts, cap)
        self.down = _Projection(width, HIDDEN, bits, 2, experts, cap)
        self.reply = ExpertPartialChecked(HIDDEN, TOPK, fmt, rotated=False)

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, addresses: cute.Pointer, widths: cute.Pointer,
                 meta: cute.Pointer, indices: cute.Pointer, pos: cute.Pointer, row_map: cute.Pointer,
                 rotated: cute.Pointer, partial: cute.Pointer, restored: cute.Pointer,
                 out: cute.Pointer, nonfinite: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        if rows > Int32(0) and rows <= Int32(self.cap) and cta_limit > Int32(0):
            pairs = rows * Int32(TOPK)
            self.prep._launch(ids, meta, indices, pos, rows, pairs, stream, live_rows_ptr=live_rows_ptr)
            self.ingress(x, ids, addresses, meta, indices, rotated, pairs, cta_limit, stream)
            self.up.run(rotated, addresses, widths, meta, partial, pairs, cta_limit, stream)
            self.up.finish(*(_view(p) for p in (partial, ids, addresses, widths, pos, rotated, row_map)),
                           rows, live_rows_ptr).launch(grid=(min(pairs * Int32(self.width // 128) // Int32(4),
                                                      cta_limit), 1, 1), block=(128, 1, 1), stream=stream)
            self.down.run(rotated, addresses, widths, meta, partial, pairs, cta_limit, stream)
            self.down.finish(*(_view(p) for p in (partial, ids, addresses, widths, pos, restored, row_map)),
                             rows, live_rows_ptr).launch(grid=(min(pairs * Int32(HIDDEN // 512), cta_limit),
                                                      1, 1), block=(128, 1, 1), stream=stream)
            self.reply(restored, rotated, ids, pos, row_map, out, nonfinite,
                       rows, rows, Int32(self.experts), Int32(self.experts), stream)


def compile_ergo_exl3_wave_aot(*, width=768, experts=256, bits=4, max_rows=64, format="bf16"):
    if type(width) is not int or width % 128 or not 128 <= width <= 4096:
        raise ValueError("width must be a positive H128 extent through 4096")
    if type(experts) is not int or experts not in (128, 256) or type(bits) is not int or bits not in (4, 6, 8):
        raise ValueError("expected 128/256 experts and K4/K6/K8")
    if type(max_rows) is not int or not 1 <= max_rows <= 64:
        raise ValueError("decode capacity must be 1..64")
    if format not in ("bf16", "i8", "fp8", "nvfp4r"):
        raise ValueError("unsupported Ergo reply format")
    op = _Wave(width, experts, bits, max_rows, format)
    stride = max(8 * width, ((width + 1023) // 1024) * HIDDEN)
    record = HIDDEN if format == "bf16" else op.reply.stride
    return compile_program(op, name="ergo_exl3_wave", operands=(
        Operand("x", torch.bfloat16, "[rows,8192]"),
        Operand("ids", torch.int32, "[rows,8]", align=4),
        Operand("addresses", torch.int64, f"[{experts},6]"),
        Operand("widths", torch.int32, f"[{experts}]", align=4),
        Operand("meta", torch.int32, "[meta_words]", "scratch"),
        Operand("indices", torch.int32, "[rows,8]", "scratch"),
        Operand("pos", torch.int32, "[rows,8]", "scratch"),
        Operand("row_map", torch.uint32, "[rows]", "scratch"),
        Operand("rotated", torch.float16, "[rows,8,8192]", "scratch"),
        Operand("partial", torch.float32, f"[rows,8,{stride}]", "scratch"),
        Operand("restored", torch.float32, "[rows,8,8192]", "scratch"),
        Operand("out", torch.bfloat16 if format == "bf16" else torch.uint8, f"[rows,8,{record}]", "out"),
        Operand("nonfinite", torch.uint32, "[1]", "inout", align=4),
        live_rows_operand(),
    ), scalars=(Scalar("rows"), Scalar("cta_limit")), key=(width, experts, bits, max_rows, format),
        geometry=dict(hidden=HIDDEN, width=width, experts=experts, topk=TOPK, bits=bits,
                      codebook="mul1", multiplier=MUL1, max_rows=max_rows, format=format,
                      row_bytes=op.reply.stride, activation="relu2", live_rows=True),
        scratch=dict(meta=lambda n: meta_words(experts, _tiles(n * TOPK, experts)) * 4,
                     indices=lambda n: n * TOPK * 4, pos=lambda n: n * TOPK * 4, row_map=lambda n: n * 4,
                     rotated=lambda n: n * TOPK * HIDDEN * 2, partial=lambda n: n * TOPK * stride * 4,
                     restored=lambda n: n * TOPK * HIDDEN * 4), doc=__doc__)
