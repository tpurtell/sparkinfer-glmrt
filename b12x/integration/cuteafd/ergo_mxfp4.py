"""Native two-projection Ergo TP expert partials on SM120/121.

Each warp computes a 16-route by 8-column tile with K64 MXFP4 MMA. Both
projections consume the packed checkpoint bytes and their exact K32 scale
rows. K32 tails mask the upper fragment of the final MMA. The same K traversal
and BF16 activation boundaries apply at every occupancy.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr

from b12x._lib.intrinsics import (
    cvt_e4m3_to_f32_via_f16, cvt_fp32x2_to_e2m1x2, div_rn_f32,
    get_ptr_as_int64, ld_global_nc_u32, mma_m16n8k64_mxfp4, pow2_ceil_ue8m0,
)
from b12x.moe._shared.kernels.w4a16.expert_partial import PartialWriter
from ._common import Operand, Scalar, compile_program
from ._fp8_moe_kernels import META_HEAD, MoePrep, meta_words
from ._tp_partials import _ue8m0_scale
from .pointwise import _view

HIDDEN, EXPERTS, TOPK = 8192, 256, 8
TILE_ROWS, TILE_COLS = 16, 32


def _tiles(pairs):
    # Largest possible sum_e ceil(count_e / TILE_ROWS) at this occupancy.
    groups = min(pairs, EXPERTS)
    return groups + (pairs - groups) // TILE_ROWS


def _size(bytes_):
    return (bytes_ + 15) // 16 * 16


def _regions(rows, width):
    pairs = rows * TOPK
    return (meta_words(EXPERTS, _tiles(pairs)) * 4, pairs * 4, pairs * 4,
            rows * (HIDDEN // 2), rows * (HIDDEN // 32),
            pairs * (width // 2), pairs * (width // 32))


@cute.jit
def _pack_quad(values, packed, scales, row, col, width: cutlass.Constexpr, mask=0xFFFFFFFF):
    # Eight adjacent lanes own a single output K32 group.
    amax = Float32(0)
    for j in cutlass.range_constexpr(4):
        amax = cutlass.max(amax, cute.math.abs(values[j]))
    for bit in cutlass.range_constexpr(3):
        amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << bit, mask=mask))
    # Keep zero/subnormal blocks in the representable E8M0 range.
    scale, code = pow2_ceil_ue8m0(div_rn_f32(cutlass.max(amax, Float32(6 * 2.0**-126)), Float32(6)))
    for j in cutlass.range_constexpr(2):
        packed[row * Int64(width // 2) + col // Int64(2) + Int64(j)] = Uint8(cvt_fp32x2_to_e2m1x2(
            div_rn_f32(values[2*j], scale), div_rn_f32(values[2*j+1], scale)))
    if col % Int64(32) == Int64(0):
        scales[row * Int64(width // 32) + col // Int64(32)] = Uint8(code)


@cute.jit
def _word(data, offset):
    return ld_global_nc_u32(get_ptr_as_int64(data, offset))


class ExpertProjection:
    def __init__(self, k, n, up, writer):
        self.k, self.n, self.up, self.writer = k, n, up, writer

    @cute.jit
    def __call__(self, act, act_sf, weight, weight_sf, meta, pair_indices,
                 out, out_sf, tiles, stream):
        self.kernel(*(_view(p) for p in (act, act_sf, weight, weight_sf, meta,
                                         pair_indices, out, out_sf))).launch(
            grid=(self.n // TILE_COLS, tiles, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, act, act_sf, weight, weight_sf, meta, pair_indices, out, out_sf):
        block_col, tile, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        warp, lane = thread // Int32(32), thread % Int32(32)
        slab = cutlass.utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((16 * 32,)))
        if tile < meta[1]:
            code = meta[META_HEAD + 3 * EXPERTS + tile]
            expert, chunk = code & Int32(65535), code >> Int32(16)
            count = meta[META_HEAD + expert] - chunk * Int32(TILE_ROWS)
            first = Int64(meta[META_HEAD + EXPERTS + expert]) + Int64(chunk) * Int64(TILE_ROWS)
            output_col = Int64(block_col) * Int64(TILE_COLS) + Int64(warp * Int32(8))
            weight_row = Int64(expert) * Int64(self.n) + output_col + Int64(lane // Int32(4))
            # Neutral register fragments stand in for the missing rows of a tile.
            source = cute.make_rmem_tensor((2,), Int64)
            for part in cutlass.range_constexpr(2):
                r = lane // Int32(4) + Int32(8 * part)
                source[part] = Int64(-1)
                if r < count:
                    at = first + Int64(r)
                    if const_expr(self.up):
                        at = Int64(pair_indices[at]) // Int64(TOPK)
                    source[part] = at
            # Keep the two row indices scalar so ptxas never allocates a local stack frame.
            scale_row = cutlass.select_(lane % Int32(2) == Int32(0), source[0], source[1])
            d0, d1, d2, d3 = Float32(0), Float32(0), Float32(0), Float32(0)
            for step in cutlass.range((self.k + 63) // 64, unroll=1):
                byte_col = Int64(step) * Int64(32) + Int64(lane % Int32(4)) * Int64(4)
                scale_col = Int64(step) * Int64(2)
                high = step * Int32(64) + Int32(32) < Int32(self.k)
                a = cute.make_rmem_tensor((4,), Uint32)
                a.fill(0)
                for part in cutlass.range_constexpr(2):
                    if source[part] >= Int64(0):
                        base = source[part] * Int64(self.k // 2) + byte_col
                        a[part] = _word(act, base)
                        if high:
                            a[2 + part] = _word(act, base + Int64(16))
                sfa = Uint32(0x7F7F)
                if scale_row >= Int64(0):
                    at = scale_row * Int64(self.k // 32) + scale_col
                    sfa = Uint32(act_sf[at])
                    if high:
                        sfa = sfa | (Uint32(act_sf[at + Int64(1)]) << Uint32(8))
                b = weight_row * Int64(self.k // 2) + byte_col
                bs = weight_row * Int64(self.k // 32) + scale_col
                b0, b1 = _word(weight, b), Uint32(0)
                sfb = Uint32(weight_sf[bs])
                if high:
                    b1 = _word(weight, b + Int64(16))
                    sfb = sfb | (Uint32(weight_sf[bs + Int64(1)]) << Uint32(8))
                d0, d1, d2, d3 = mma_m16n8k64_mxfp4(d0, d1, d2, d3, a[0], a[1], a[2], a[3], b0, b1, sfa, sfb)
            at = (lane // Int32(4)) * Int32(32) + warp * Int32(8) + (lane % Int32(4)) * Int32(2)
            slab[at], slab[at + 1] = d0, d1
            slab[at + 256], slab[at + 257] = d2, d3
            cute.arch.sync_threads()
            r = thread // Int32(8)
            if r < count:
                j0 = (thread % Int32(8)) * Int32(4)
                col = Int64(block_col) * Int64(TILE_COLS) + Int64(j0)
                values = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    v = slab[r * Int32(32) + j0 + Int32(j)]
                    if const_expr(self.up):
                        v = cutlass.max(Float32(BFloat16(v)), Float32(0))
                        v = Float32(BFloat16(v * v))
                    values[j] = v
                grouped = first + Int64(r)
                # A partial final tile may contain fewer than four rows per warp.
                mask = Uint32(255) << Uint32((lane // Int32(8)) * Int32(8))
                if const_expr(self.up):
                    _pack_quad(values, out, out_sf, grouped, col, self.n, mask)
                else:
                    self.writer.store(values, out, Int64(pair_indices[grouped]), col, lane, mask)


class ErgoMxfp4Partials:
    def __init__(self, width, input_format, format, max_rows):
        self.width, self.input_format = width, input_format
        self.max_rows = max_rows
        self.writer = PartialWriter(HIDDEN, format)
        self.prep = MoePrep(experts=EXPERTS, top_k=TOPK, pad=1, max_tiles=_tiles(max_rows * TOPK),
                            tile_rows=TILE_ROWS, chunked=True, pair_indices=True)
        self.up = ExpertProjection(HIDDEN, width, True, self.writer)
        self.down = ExpertProjection(width, HIDDEN, False, self.writer)

    @cute.kernel
    def compact_ids(self, ids, row_map, local_ids, out, rows: Int32):
        region, route, _ = cute.arch.block_idx()
        row = Int64(row_map[region])
        pair = Int64(region) * Int64(TOPK) + Int64(route)
        thread = Int32(cute.arch.thread_idx()[0])
        expert = Int32(-1)
        if row >= Int64(0) and row < Int64(rows):
            expert = ids[row * Int64(TOPK) + Int64(route)]
        if thread == Int32(0):
            local_ids[pair] = expert
        if expert < Int32(0) or expert >= Int32(EXPERTS):
            stride = HIDDEN if self.writer.format == "bf16" else self.writer.stride
            for off in cutlass.range(thread, stride, 128, unroll=1):
                out[pair * Int64(stride) + Int64(off)] = out.element_type(0)

    @cute.kernel
    def quantize_input(self, x, row_map, packed, scales, rows: Int32):
        group_tile, region, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        col = Int64(group_tile) * Int64(512) + Int64(thread) * Int64(4)
        row = Int64(row_map[region])
        values = cute.make_rmem_tensor((4,), Float32)
        values.fill(0)
        if row >= Int64(0) and row < Int64(rows):
            if const_expr(self.input_format == "fp8"):
                at = row * Int64(HIDDEN + HIDDEN // 32)
                scale = _ue8m0_scale(x[at + Int64(HIDDEN) + col // Int64(32)])
                for j in cutlass.range_constexpr(4):
                    values[j] = Float32(BFloat16(cvt_e4m3_to_f32_via_f16(
                        Uint32(x[at + col + Int64(j)])) * scale))
            else:
                for j in cutlass.range_constexpr(4):
                    values[j] = Float32(x[row * Int64(HIDDEN) + col + Int64(j)])
        _pack_quad(values, packed, scales, Int64(region), col, HIDDEN)

    @cute.jit
    def __call__(self, x: cute.Pointer, ids: cute.Pointer, up: cute.Pointer, up_scale: cute.Pointer,
                 down: cute.Pointer, down_scale: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 scratch: cute.Pointer, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_rows):
            pairs = region_rows * Int32(TOPK)
            groups = cutlass.min(pairs, Int32(EXPERTS))
            tiles = groups + (pairs - groups) // Int32(TILE_ROWS)
            at = Int64(scratch.toint())
            # The host uses the same seven exact 16-aligned regions. Compact IDs
            # double as prep's reverse permutation once that slot's ID is consumed.
            meta = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(META_HEAD + 3 * EXPERTS) * Int64(4) + Int64(tiles) * Int64(4))
            compact = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(4))
            indices = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(4))
            packed = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(region_rows) * Int64(HIDDEN // 2))
            scales = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(region_rows) * Int64(HIDDEN // 32))
            act = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(self.width // 2))
            act_sf = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            self.compact_ids(_view(ids), _view(row_map), _view(compact), _view(out), rows).launch(
                grid=(region_rows, TOPK, 1), block=(128, 1, 1), stream=stream)
            self.prep(compact, meta, indices, compact, region_rows, pairs, stream)
            self.quantize_input(_view(x), _view(row_map), _view(packed), _view(scales), rows).launch(
                grid=(HIDDEN // 512, region_rows, 1), block=(128, 1, 1), stream=stream)
            self.up(packed, scales, up, up_scale, meta, indices, act, act_sf, tiles, stream)
            self.down(act, act_sf, down, down_scale, meta, indices, out, act_sf, tiles, stream)


@cute.jit
def _aligned(n):
    return (n + Int64(15)) // Int64(16) * Int64(16)


def compile_ergo_mxfp4_partials_aot(*, slice_width, input_format, format, max_rows=4096):
    if not 32 <= slice_width <= 4096 or slice_width % 32:
        raise ValueError("Ergo intermediate slice must contain whole K32 blocks within 4096")
    if not 1 <= max_rows <= 4096 or input_format not in ("bf16", "fp8"):
        raise ValueError("Ergo partials require capacity 1..4096 and BF16 or FP8 K32 input")
    width = slice_width
    launch = ErgoMxfp4Partials(width, input_format, format, max_rows)
    record = HIDDEN if format == "bf16" else launch.writer.stride
    return compile_program(launch, name=f"ergo_mxfp4_{input_format}_w{width}_partials_{format}",
        operands=(Operand("x", torch.bfloat16 if input_format == "bf16" else torch.uint8,
                          "[rows,8192]" if input_format == "bf16" else "[rows,8448]"),
                  Operand("ids", torch.int32, "[rows,8]", align=4),
                  Operand("up", torch.uint8, f"[256,{width},4096]"),
                  Operand("up_scale", torch.uint8, f"[256,{width},256]"),
                  Operand("down", torch.uint8, f"[256,8192,{width//2}]"),
                  Operand("down_scale", torch.uint8, f"[256,8192,{width//32}]", align=1),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("out", torch.bfloat16 if format == "bf16" else torch.uint8,
                          f"[region_rows,8,{record}]", "out"),
                  Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")),
        scalars=(Scalar("region_rows"), Scalar("rows")),
        key=(width, input_format, format, max_rows),
        geometry=dict(hidden=HIDDEN, intermediate=4096, slice=width, experts=EXPERTS, top_k=TOPK,
                      max_rows=max_rows, weights="mxfp4", activations="a4", activation="relu2",
                      input_format=input_format, partial_format=format, row_bytes=launch.writer.stride),
        scratch={"scratch": lambda rows: sum(_size(n) for n in _regions(rows, width))})
