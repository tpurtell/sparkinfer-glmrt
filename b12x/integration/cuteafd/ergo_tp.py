"""Ergo routed branch, in reference route order, after rank-local partial replies.

Vectorized 128-bit streaming rank reduction with L2::evict_first on one-pass wire
payloads and outputs so the 8.4 MiB expert RMSNorm scale table stays pinned in L2.
Each format matches its per-pass column width to a full 16-byte v4.u32 load
(bf16: 8 cols/pass, fp8: 16 cols/pass, nvfp4: 32 cols/pass) with 2-rank pairing
while preserving the exact canonical tid + 256*i RMS reduction tree bit-for-bit.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cvt_e4m3_to_f32_via_f16,
    cvt_e4m3x4_to_f32x4,
    div_rn_f32,
    ld_global_nc_u32_l2hint,
    ld_global_nc_v4_u32_l2hint,
    ld_global_v4_f32,
    ld_shared_bf16_to_f32,
    ld_shared_v4_u32,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_bfloat2_rn,
    shared_ptr_to_u32,
    st_global_v4_u32_l2hint,
    st_shared_v2_u32,
    st_shared_v4_u32,
    weight_stream_policy,
)
from b12x.attention._shared.kv_int_quant import cvt_f16_bits_to_f32, u8x4_asym_sub_zp_to_bf16x2x2
from b12x.attention._shared.rht128 import rht128_hash_multipliers, rht128_warp_inverse
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _warp_sum
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._tp_partials import PartialReader, _ue8m0_scale
from b12x.moe._shared.kernels.w4a16.expert_partial import INTEGER_FORMATS
from .pointwise import _add, _mul, _sqrt_rn, _view


@dsl_user_op
def _cvt_e2m1x8_to_bf16x2x4(word: Uint32, *, loc=None, ip=None):
    """Decode 8 packed E2M1 nibbles (low nibble first) into 4 exact bf16x2 words."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b8 q0, q1, q2, q3;
            mov.b32 {q0, q1, q2, q3}, $4;
            cvt.rn.bf16x2.e2m1x2 $0, q0;
            cvt.rn.bf16x2.e2m1x2 $1, q1;
            cvt.rn.bf16x2.e2m1x2 $2, q2;
            cvt.rn.bf16x2.e2m1x2 $3, q3;
        }
        """,
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_global_nc_u8_l2hint(base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None) -> Uint32:
    """8-bit non-coherent global load with an L2 cache policy."""
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Uint64(cache_policy).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::cache_hint.u8 $0, [$1], $2;",
        "=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _ld_global_nc_u16_l2hint(base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None) -> Uint32:
    """16-bit non-coherent global load with an L2 cache policy, zero-extended to u32."""
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Uint64(cache_policy).ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 h; ld.global.nc.L2::cache_hint.u16 h, [$1], $2; cvt.u32.u16 $0, h; }",
        "=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


@dsl_user_op
def _ld_global_nc_f32_l2hint(base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None) -> Float32:
    """One F32 non-coherent global load with an L2 cache policy."""
    return Float32(llvm.inline_asm(
        T.f32(),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip), Uint64(cache_policy).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 w; ld.global.nc.L2::cache_hint.u32 w, [$1], $2; mov.b32 $0, w; }",
        "=f,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))


class ErgoTpCombine(PartialReader):
    reads_integer = True

    def __init__(self, width, topk, format):
        if width != 8192:
            raise ValueError(f"ErgoTpCombine is specialized for hidden width 8192, got {width}")
        super().__init__(width, topk, format)
        # Match each format's per-pass width to a single 16-byte (v4.u32) global load.
        # "nvfp4r" (row-scaled NVFP4, expert_partial.py) reads like "nvfp4" plus one row scale.
        # "i8" and "i8r" (K1 i8, rotated or not; expert_partial.py) are summed a 128-column
        # block per warp (_sum_integer); after that the row is BF16 like any other.
        self.integer = self.format in INTEGER_FORMATS
        self.elems_per_pass = 8 if self.format == "bf16" or self.integer else (16 if self.format == "fp8" else 32)
        self.passes = self.width // (256 * self.elems_per_pass)

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            # BF16-rounded rank sum for the active route (16 KiB at H=8192).
            "vals": cute.struct.Align[cute.struct.MemRange[Uint8, self.width * 2], 16],
            "totals": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
            "ptrs": cute.struct.Align[cute.struct.MemRange[Int64, 16], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, ids: cute.Pointer,
                 weights: cute.Pointer, scale: cute.Pointer, out: cute.Pointer,
                 ranks: Int32, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0):
            self.kernel(
                *(_view(p) for p in (rank_regions, row_map, ids, weights)),
                scale, out, ranks, rows, self._storage(),
            ).launch(grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def _rank_base(self, rank: Int32, ptrs, regions) -> Int64:
        b = Int64(0)
        if rank < Int32(16):
            b = ptrs[rank]
        else:
            b = Int64(regions[Int64(rank)])
        return b

    @cute.jit
    def _accum_bf16_8(self, summed: cute.Tensor, off: cutlass.Constexpr,
                      w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
        words = (w0, w1, w2, w3)
        for k in cutlass.range_constexpr(4):
            summed[off + 2 * k] = _add(summed[off + 2 * k], _bf16_lo(words[k]))
            summed[off + 2 * k + 1] = _add(summed[off + 2 * k + 1], _bf16_hi(words[k]))

    @cute.jit
    def _accum_fp8_8(self, summed: cute.Tensor, off: cutlass.Constexpr,
                     w0: Uint32, w1: Uint32, sc: Float32):
        f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(w0)
        f4, f5, f6, f7 = cvt_e4m3x4_to_f32x4(w1)
        summed[off + 0] = _add(summed[off + 0], _mul(f0, sc))
        summed[off + 1] = _add(summed[off + 1], _mul(f1, sc))
        summed[off + 2] = _add(summed[off + 2], _mul(f2, sc))
        summed[off + 3] = _add(summed[off + 3], _mul(f3, sc))
        summed[off + 4] = _add(summed[off + 4], _mul(f4, sc))
        summed[off + 5] = _add(summed[off + 5], _mul(f5, sc))
        summed[off + 6] = _add(summed[off + 6], _mul(f6, sc))
        summed[off + 7] = _add(summed[off + 7], _mul(f7, sc))

    @cute.jit
    def _accum_nvfp4_8(self, summed: cute.Tensor, off: cutlass.Constexpr,
                       word: Uint32, sc: Float32):
        b0, b1, b2, b3 = _cvt_e2m1x8_to_bf16x2x4(word)
        bwords = (b0, b1, b2, b3)
        for k in cutlass.range_constexpr(4):
            summed[off + 2 * k] = _add(summed[off + 2 * k], _mul(_bf16_lo(bwords[k]), sc))
            summed[off + 2 * k + 1] = _add(summed[off + 2 * k + 1], _mul(_bf16_hi(bwords[k]), sc))

    @cute.jit
    def _sum_integer(self, vals_smem: Int32, ptrs, regions, ranks: Int32, row_off: Int64,
                     thread: Int32, policy: Uint64):
        """The BF16 rank sum of one "i8" / "i8r" row, into vals_smem.

        Warp w owns the 128-column blocks w, w + 8, ...; lane l holds columns 4 l .. 4 l + 3
        of the block (RHT layout "contig4"). "i8r" ranks are summed in the rotated basis and
        the inverse rotation is applied once, before the BF16 round.
        """
        warp, lane = thread // Int32(32), thread % Int32(32)
        for p in cutlass.range_constexpr(self.width // 1024):
            col0 = Int64(p * 1024) + Int64(thread) * Int64(4)
            summed = cute.make_rmem_tensor((4,), Float32)
            summed.fill(0.0)
            for rank in cutlass.range(ranks, unroll=1):
                at = self._rank_base(rank, ptrs, regions) + row_off
                word = ld_global_nc_u32_l2hint(at + col0, policy)
                group = col0 // Int64(64)
                scale = cvt_f16_bits_to_f32(
                    _ld_global_nc_u16_l2hint(at + Int64(self.width) + group * Int64(2), policy))
                zero = _ld_global_nc_u8_l2hint(at + Int64(self.width + self.width // 32) + group, policy)
                # Exact code - zero point (at most 255 in magnitude), then one multiply.
                b0, b1 = u8x4_asym_sub_zp_to_bf16x2x2(word, zero)
                summed[0] = _add(summed[0], _mul(_bf16_lo(b0), scale))
                summed[1] = _add(summed[1], _mul(_bf16_hi(b0), scale))
                summed[2] = _add(summed[2], _mul(_bf16_lo(b1), scale))
                summed[3] = _add(summed[3], _mul(_bf16_hi(b1), scale))
            if const_expr(self.format == "i8r"):
                m = cute.make_rmem_tensor((4,), Float32)
                rht128_hash_multipliers(m, Int32(p * 8) + warp, lane, "contig4")
                rht128_warp_inverse(summed, m, lane)
            st_shared_v2_u32(vals_smem + Int32(col0) * Int32(2),
                             pack_f32x2_to_bfloat2(summed[0], summed[1]),
                             pack_f32x2_to_bfloat2(summed[2], summed[3]))

    @cute.jit
    def _load_one_rank(self, at: Int64, col0: Int64, policy: Uint64):
        if const_expr(self.format == "bf16"):
            return ld_global_nc_v4_u32_l2hint(at + col0 * Int64(2), policy, no_allocate=True)
        elif const_expr(self.format == "fp8"):
            w0, w1, w2, w3 = ld_global_nc_v4_u32_l2hint(at + col0, policy, no_allocate=True)
            s0 = _ld_global_nc_u8_l2hint(at + Int64(self.width) + col0 // Int64(32), policy)
            return (w0, w1, w2, w3, s0)
        else:
            w0, w1, w2, w3 = ld_global_nc_v4_u32_l2hint(at + col0 // Int64(2), policy, no_allocate=True)
            s0 = _ld_global_nc_u16_l2hint(at + Int64(self.width // 2) + col0 // Int64(16), policy)
            if const_expr(self.format == "nvfp4r"):
                return (w0, w1, w2, w3, s0, _ld_global_nc_f32_l2hint(
                    at + Int64(self.width // 2 + self.width // 16), policy))
            return (w0, w1, w2, w3, s0)

    @cute.jit
    def _accum_one_rank(self, summed: cute.Tensor, pkt):
        if const_expr(self.format == "bf16"):
            self._accum_bf16_8(summed, 0, pkt[0], pkt[1], pkt[2], pkt[3])
        elif const_expr(self.format == "fp8"):
            sc = _ue8m0_scale(pkt[4])
            self._accum_fp8_8(summed, 0, pkt[0], pkt[1], sc)
            self._accum_fp8_8(summed, 8, pkt[2], pkt[3], sc)
        else:
            sc0 = cvt_e4m3_to_f32_via_f16(pkt[4] & Uint32(0xFF))
            sc1 = cvt_e4m3_to_f32_via_f16(pkt[4] >> Uint32(8))
            if const_expr(self.format == "nvfp4r"):
                # Exact: a four-bit scale times a power of two.
                sc0, sc1 = _mul(sc0, pkt[5]), _mul(sc1, pkt[5])
            self._accum_nvfp4_8(summed, 0, pkt[0], sc0)
            self._accum_nvfp4_8(summed, 8, pkt[1], sc0)
            self._accum_nvfp4_8(summed, 16, pkt[2], sc1)
            self._accum_nvfp4_8(summed, 24, pkt[3], sc1)

    @cute.kernel
    def kernel(self, regions, row_map, ids, weights,
               scale_ptr: cute.Pointer, out_ptr: cute.Pointer,
               ranks: Int32, rows: Int32, Storage: cutlass.Constexpr):
        region = Int64(cute.arch.block_idx()[0])
        row = Int64(row_map[region])
        thread = Int32(cute.arch.thread_idx()[0])
        warp, lane = thread // Int32(32), thread % Int32(32)
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        vals_smem = shared_ptr_to_u32(storage.vals.data_ptr())
        totals = storage.totals.get_tensor(cute.make_layout((8,)))
        ptrs = storage.ptrs.get_tensor(cute.make_layout((16,)))
        if thread < ranks and thread < Int32(16):
            ptrs[thread] = Int64(regions[Int64(thread)])
        cute.arch.sync_threads()

        ep = self.elems_per_pass
        passes = self.passes
        accumulator = cute.make_rmem_tensor((32,), Float32)
        accumulator.fill(0.0)
        policy = weight_stream_policy(Int32(Int32(cute.arch.grid_dim()[0]) > Int32(16)))
        if row >= Int64(0) and row < Int64(rows):
            stride_bytes = Int64(self.width * 2 if const_expr(self.format == "bf16") else self.stride)
            scale_base = Int64(scale_ptr.toint())
            for route in cutlass.range(self.topk, unroll=1):
                slot = row * Int64(self.topk) + Int64(route)
                expert = Int64(ids[slot])
                # Masked slots carry an out-of-range ID (including 0xFFFFFFFF / -1,
                # which sign-extends when widened to Int64). They have no scale row.
                if expert >= Int64(0) and expert < Int64(256):
                    row_off = (region * Int64(self.topk) + Int64(route)) * stride_bytes
                    if const_expr(self.integer):
                        self._sum_integer(vals_smem, ptrs, regions, ranks, row_off, thread, policy)
                    for p in cutlass.range_constexpr(0 if self.integer else passes):
                        col0 = Int64(p * 256 * ep) + Int64(thread) * Int64(ep)
                        summed = cute.make_rmem_tensor((ep,), Float32)
                        summed.fill(0.0)
                        pairs_r = ranks // Int32(2)
                        for rp in cutlass.range(pairs_r, unroll=1):
                            r0 = rp * Int32(2)
                            p0 = self._load_one_rank(self._rank_base(r0, ptrs, regions) + row_off, col0, policy)
                            p1 = self._load_one_rank(
                                self._rank_base(r0 + Int32(1), ptrs, regions) + row_off, col0, policy)
                            self._accum_one_rank(summed, p0)
                            self._accum_one_rank(summed, p1)
                        if (ranks & Int32(1)) != Int32(0):
                            pr = self._load_one_rank(
                                self._rank_base(ranks - Int32(1), ptrs, regions) + row_off, col0, policy)
                            self._accum_one_rank(summed, pr)
                        for sub in cutlass.range_constexpr(ep // 8):
                            o = sub * 8
                            q0 = pack_f32x2_to_bfloat2(summed[o + 0], summed[o + 1])
                            q1 = pack_f32x2_to_bfloat2(summed[o + 2], summed[o + 3])
                            q2 = pack_f32x2_to_bfloat2(summed[o + 4], summed[o + 5])
                            q3 = pack_f32x2_to_bfloat2(summed[o + 6], summed[o + 7])
                            st_shared_v4_u32(vals_smem + (Int32(col0) + Int32(o)) * Int32(2), q0, q1, q2, q3)
                    cute.arch.sync_threads()
                    # Canonical RMS reduction tree: cols tid + 256*i, warp bfly, warp 0..7.
                    squares = Float32(0.0)
                    for i in cutlass.range_constexpr(self.width // 256):
                        v = ld_shared_bf16_to_f32(vals_smem + (thread + Int32(256 * i)) * Int32(2))
                        squares = _add(squares, _mul(v, v))
                    squares = _warp_sum(squares)
                    if lane == Int32(0):
                        totals[warp] = squares
                    cute.arch.sync_threads()
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        total = _add(total, totals[w])
                    inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(
                        div_rn_f32(total, Float32(self.width)), Float32(1e-12))))
                    weight = Float32(weights[slot])
                    exp_sc = scale_base + expert * Int64(self.width * 4)
                    for p in cutlass.range_constexpr(passes):
                        col0 = Int64(p * 256 * ep) + Int64(thread) * Int64(ep)
                        for sub in cutlass.range_constexpr(ep // 8):
                            o = sub * 8
                            b = p * ep + o
                            v0, v1, v2, v3 = ld_shared_v4_u32(vals_smem + (Int32(col0) + Int32(o)) * Int32(2))
                            s0, s1, s2, s3 = ld_global_v4_f32(exp_sc + (col0 + Int64(o)) * Int64(4))
                            accumulator[b + 0] = _add(
                                accumulator[b + 0], _mul(_bf16(_mul(_mul(_bf16_lo(v0), inv), s0)), weight))
                            accumulator[b + 1] = _add(
                                accumulator[b + 1], _mul(_bf16(_mul(_mul(_bf16_hi(v0), inv), s1)), weight))
                            accumulator[b + 2] = _add(
                                accumulator[b + 2], _mul(_bf16(_mul(_mul(_bf16_lo(v1), inv), s2)), weight))
                            accumulator[b + 3] = _add(
                                accumulator[b + 3], _mul(_bf16(_mul(_mul(_bf16_hi(v1), inv), s3)), weight))
                            s4, s5, s6, s7 = ld_global_v4_f32(exp_sc + (col0 + Int64(o + 4)) * Int64(4))
                            accumulator[b + 4] = _add(
                                accumulator[b + 4], _mul(_bf16(_mul(_mul(_bf16_lo(v2), inv), s4)), weight))
                            accumulator[b + 5] = _add(
                                accumulator[b + 5], _mul(_bf16(_mul(_mul(_bf16_hi(v2), inv), s5)), weight))
                            accumulator[b + 6] = _add(
                                accumulator[b + 6], _mul(_bf16(_mul(_mul(_bf16_lo(v3), inv), s6)), weight))
                            accumulator[b + 7] = _add(
                                accumulator[b + 7], _mul(_bf16(_mul(_mul(_bf16_hi(v3), inv), s7)), weight))
                    cute.arch.sync_threads()
            out_base = Int64(out_ptr.toint()) + row * Int64(self.width * 2)
            for p in cutlass.range_constexpr(passes):
                col0 = Int64(p * 256 * ep) + Int64(thread) * Int64(ep)
                for sub in cutlass.range_constexpr(ep // 8):
                    o = sub * 8
                    b = p * ep + o
                    o0 = pack_f32x2_to_bfloat2_rn(accumulator[b + 0], accumulator[b + 1])
                    o1 = pack_f32x2_to_bfloat2_rn(accumulator[b + 2], accumulator[b + 3])
                    o2 = pack_f32x2_to_bfloat2_rn(accumulator[b + 4], accumulator[b + 5])
                    o3 = pack_f32x2_to_bfloat2_rn(accumulator[b + 6], accumulator[b + 7])
                    st_global_v4_u32_l2hint(out_base + (col0 + Int64(o)) * Int64(2), o0, o1, o2, o3, policy)


class _ErgoTpCombineLive(ErgoTpCombine):
    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, ids: cute.Pointer,
                 weights: cute.Pointer, scale: cute.Pointer, out: cute.Pointer,
                 live_rows_ptr: cute.Pointer, ranks: Int32, region_rows: Int32, rows: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0):
            self.kernel_live(
                *(_view(p) for p in (rank_regions, row_map, ids, weights)),
                scale, out, live_rows_ptr, ranks, region_rows, rows, self._storage(),
            ).launch(grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel_live(self, regions, row_map, ids, weights,
                    scale_ptr: cute.Pointer, out_ptr: cute.Pointer,
                    live_rows_ptr: cute.Pointer, ranks: Int32, region_rows: Int32,
                    rows: Int32, Storage: cutlass.Constexpr):
        region = Int64(cute.arch.block_idx()[0])
        eff_region_rows = load_live_rows(region_rows, live_rows_ptr)
        if Int32(region) >= eff_region_rows:
            exit_thread()
        eff_rows = load_live_rows(rows, live_rows_ptr)
        row = Int64(row_map[region])
        thread = Int32(cute.arch.thread_idx()[0])
        warp, lane = thread // Int32(32), thread % Int32(32)
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        vals_smem = shared_ptr_to_u32(storage.vals.data_ptr())
        totals = storage.totals.get_tensor(cute.make_layout((8,)))
        ptrs = storage.ptrs.get_tensor(cute.make_layout((16,)))
        if thread < ranks and thread < Int32(16):
            ptrs[thread] = Int64(regions[Int64(thread)])
        cute.arch.sync_threads()

        ep = self.elems_per_pass
        passes = self.passes
        accumulator = cute.make_rmem_tensor((32,), Float32)
        accumulator.fill(0.0)
        policy = weight_stream_policy(Int32(eff_region_rows > Int32(16)))
        if row >= Int64(0) and row < Int64(eff_rows):
            stride_bytes = Int64(self.width * 2 if const_expr(self.format == "bf16") else self.stride)
            scale_base = Int64(scale_ptr.toint())
            for route in cutlass.range(self.topk, unroll=1):
                slot = row * Int64(self.topk) + Int64(route)
                expert = Int64(ids[slot])
                if expert >= Int64(0) and expert < Int64(256):
                    row_off = (region * Int64(self.topk) + Int64(route)) * stride_bytes
                    if const_expr(self.integer):
                        self._sum_integer(vals_smem, ptrs, regions, ranks, row_off, thread, policy)
                    for p in cutlass.range_constexpr(0 if self.integer else passes):
                        col0 = Int64(p * 256 * ep) + Int64(thread) * Int64(ep)
                        summed = cute.make_rmem_tensor((ep,), Float32)
                        summed.fill(0.0)
                        pairs_r = ranks // Int32(2)
                        for rp in cutlass.range(pairs_r, unroll=1):
                            r0 = rp * Int32(2)
                            p0 = self._load_one_rank(self._rank_base(r0, ptrs, regions) + row_off, col0, policy)
                            p1 = self._load_one_rank(
                                self._rank_base(r0 + Int32(1), ptrs, regions) + row_off, col0, policy)
                            self._accum_one_rank(summed, p0)
                            self._accum_one_rank(summed, p1)
                        if (ranks & Int32(1)) != Int32(0):
                            pr = self._load_one_rank(
                                self._rank_base(ranks - Int32(1), ptrs, regions) + row_off, col0, policy)
                            self._accum_one_rank(summed, pr)
                        for sub in cutlass.range_constexpr(ep // 8):
                            o = sub * 8
                            q0 = pack_f32x2_to_bfloat2(summed[o + 0], summed[o + 1])
                            q1 = pack_f32x2_to_bfloat2(summed[o + 2], summed[o + 3])
                            q2 = pack_f32x2_to_bfloat2(summed[o + 4], summed[o + 5])
                            q3 = pack_f32x2_to_bfloat2(summed[o + 6], summed[o + 7])
                            st_shared_v4_u32(vals_smem + (Int32(col0) + Int32(o)) * Int32(2), q0, q1, q2, q3)
                    cute.arch.sync_threads()
                    squares = Float32(0.0)
                    for i in cutlass.range_constexpr(self.width // 256):
                        v = ld_shared_bf16_to_f32(vals_smem + (thread + Int32(256 * i)) * Int32(2))
                        squares = _add(squares, _mul(v, v))
                    squares = _warp_sum(squares)
                    if lane == Int32(0):
                        totals[warp] = squares
                    cute.arch.sync_threads()
                    total = Float32(0.0)
                    for w in cutlass.range_constexpr(8):
                        total = _add(total, totals[w])
                    inv = div_rn_f32(Float32(1.0), _sqrt_rn(_add(
                        div_rn_f32(total, Float32(self.width)), Float32(1e-12))))
                    weight = Float32(weights[slot])
                    exp_sc = scale_base + expert * Int64(self.width * 4)
                    for p in cutlass.range_constexpr(passes):
                        col0 = Int64(p * 256 * ep) + Int64(thread) * Int64(ep)
                        for sub in cutlass.range_constexpr(ep // 8):
                            o = sub * 8
                            b = p * ep + o
                            v0, v1, v2, v3 = ld_shared_v4_u32(vals_smem + (Int32(col0) + Int32(o)) * Int32(2))
                            s0, s1, s2, s3 = ld_global_v4_f32(exp_sc + (col0 + Int64(o)) * Int64(4))
                            accumulator[b + 0] = _add(
                                accumulator[b + 0], _mul(_bf16(_mul(_mul(_bf16_lo(v0), inv), s0)), weight))
                            accumulator[b + 1] = _add(
                                accumulator[b + 1], _mul(_bf16(_mul(_mul(_bf16_hi(v0), inv), s1)), weight))
                            accumulator[b + 2] = _add(
                                accumulator[b + 2], _mul(_bf16(_mul(_mul(_bf16_lo(v1), inv), s2)), weight))
                            accumulator[b + 3] = _add(
                                accumulator[b + 3], _mul(_bf16(_mul(_mul(_bf16_hi(v1), inv), s3)), weight))
                            s4, s5, s6, s7 = ld_global_v4_f32(exp_sc + (col0 + Int64(o + 4)) * Int64(4))
                            accumulator[b + 4] = _add(
                                accumulator[b + 4], _mul(_bf16(_mul(_mul(_bf16_lo(v2), inv), s4)), weight))
                            accumulator[b + 5] = _add(
                                accumulator[b + 5], _mul(_bf16(_mul(_mul(_bf16_hi(v2), inv), s5)), weight))
                            accumulator[b + 6] = _add(
                                accumulator[b + 6], _mul(_bf16(_mul(_mul(_bf16_lo(v3), inv), s6)), weight))
                            accumulator[b + 7] = _add(
                                accumulator[b + 7], _mul(_bf16(_mul(_mul(_bf16_hi(v3), inv), s7)), weight))
                    cute.arch.sync_threads()
            out_base = Int64(out_ptr.toint()) + row * Int64(self.width * 2)
            for p in cutlass.range_constexpr(passes):
                col0 = Int64(p * 256 * ep) + Int64(thread) * Int64(ep)
                for sub in cutlass.range_constexpr(ep // 8):
                    o = sub * 8
                    b = p * ep + o
                    o0 = pack_f32x2_to_bfloat2_rn(accumulator[b + 0], accumulator[b + 1])
                    o1 = pack_f32x2_to_bfloat2_rn(accumulator[b + 2], accumulator[b + 3])
                    o2 = pack_f32x2_to_bfloat2_rn(accumulator[b + 4], accumulator[b + 5])
                    o3 = pack_f32x2_to_bfloat2_rn(accumulator[b + 6], accumulator[b + 7])
                    st_global_v4_u32_l2hint(out_base + (col0 + Int64(o)) * Int64(2), o0, o1, o2, o3, policy)


def compile_ergo_tp_combine_aot(*, format, live_rows: bool = False):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    if format == "i6":
        # Spark i6 replies combine eagerly: ergo_tp_ref's reader, with this ABI and no _live twin.
        if live_rows:
            raise ValueError("the i6 Spark-reply combine has no live_rows twin")
        from .ergo_tp_ref import compile_ergo_tp_combine_ref_aot
        return compile_ergo_tp_combine_ref_aot(format="i6", reference=False)
    width, topk = 8192, 8
    launch = (_ErgoTpCombineLive if live_rows else ErgoTpCombine)(width, topk, format)
    return compile_program(launch, name=f"ergo_tp_combine_{format}",
        operands=with_live_rows((Operand("rank_regions", torch.int64, "[ranks]", align=8),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("ids", torch.uint32, "[rows,8]", align=4),
                  Operand("weights", torch.float32, "[rows,8]", align=4),
                  Operand("scale", torch.float32, "[256,8192]"),
                  Operand("out", torch.bfloat16, "[rows,8192]", "out")), live_rows),
        scalars=tuple(Scalar(n) for n in ("ranks", "region_rows", "rows")),
        key=(width, topk, format) + (("live_rows",) if live_rows else ()),
        geometry=dict(width=width, topk=topk, format=format, eps=1e-12,
                      **({"live_rows": True} if live_rows else {})))
