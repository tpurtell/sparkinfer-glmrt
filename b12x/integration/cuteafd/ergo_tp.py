"""Ergo routed branch, in reference route order, after rank-local partial replies."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    cvt_e4m3_to_f32_via_f16,
    cvt_e4m3x4_to_f32x4,
    div_rn_f32,
    ld_global_nc_u8,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_f32,
    ld_shared_bf16_to_f32,
    ld_shared_v4_u32,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_bfloat2_rn,
    shared_ptr_to_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _warp_sum
from ._tp_partials import PartialReader, _ue8m0_scale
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


class ErgoTpCombine(PartialReader):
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
    def _accum_bf16_8(self, summed: cute.Tensor, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
        words = (w0, w1, w2, w3)
        for k in cutlass.range_constexpr(4):
            summed[2 * k] = _add(summed[2 * k], _bf16_lo(words[k]))
            summed[2 * k + 1] = _add(summed[2 * k + 1], _bf16_hi(words[k]))

    @cute.jit
    def _accum_fp8_8(self, summed: cute.Tensor, w0: Uint32, w1: Uint32, sc_byte: Uint32):
        sc = _ue8m0_scale(sc_byte)
        f0, f1, f2, f3 = cvt_e4m3x4_to_f32x4(w0)
        f4, f5, f6, f7 = cvt_e4m3x4_to_f32x4(w1)
        summed[0] = _add(summed[0], _mul(f0, sc))
        summed[1] = _add(summed[1], _mul(f1, sc))
        summed[2] = _add(summed[2], _mul(f2, sc))
        summed[3] = _add(summed[3], _mul(f3, sc))
        summed[4] = _add(summed[4], _mul(f4, sc))
        summed[5] = _add(summed[5], _mul(f5, sc))
        summed[6] = _add(summed[6], _mul(f6, sc))
        summed[7] = _add(summed[7], _mul(f7, sc))

    @cute.jit
    def _accum_nvfp4_8(self, summed: cute.Tensor, word: Uint32, sc_byte: Uint32):
        sc = cvt_e4m3_to_f32_via_f16(sc_byte)
        b0, b1, b2, b3 = _cvt_e2m1x8_to_bf16x2x4(word)
        bwords = (b0, b1, b2, b3)
        for k in cutlass.range_constexpr(4):
            summed[2 * k] = _add(summed[2 * k], _mul(_bf16_lo(bwords[k]), sc))
            summed[2 * k + 1] = _add(summed[2 * k + 1], _mul(_bf16_hi(bwords[k]), sc))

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

        # Four contiguous passes of 8 columns/thread cover H=8192 across 256 threads,
        # pairing consecutive ranks in flight while keeping register count <= 64.
        passes = self.width // (256 * 8)
        accumulator = cute.make_rmem_tensor((passes * 8,), Float32)
        accumulator.fill(0.0)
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
                    for p in cutlass.range_constexpr(passes):
                        col0 = Int64(p * 2048) + Int64(thread) * Int64(8)
                        summed = cute.make_rmem_tensor((8,), Float32)
                        summed.fill(0.0)
                        if const_expr(self.format == "nvfp4"):
                            for rank in cutlass.range(ranks, unroll=1):
                                rbase = Int64(0)
                                if rank < Int32(16):
                                    rbase = ptrs[rank]
                                else:
                                    rbase = Int64(regions[Int64(rank)])
                                at = rbase + row_off
                                w0 = ld_global_nc_u32(at + col0 // Int64(2))
                                s0 = ld_global_nc_u8(at + Int64(self.width // 2) + col0 // Int64(16))
                                self._accum_nvfp4_8(summed, w0, s0)
                        else:
                            pairs_r = ranks // Int32(2)
                            for rp in cutlass.range(pairs_r, unroll=1):
                                r0 = rp * Int32(2)
                                r1 = r0 + Int32(1)
                                b0 = Int64(0)
                                b1 = Int64(0)
                                if r1 < Int32(16):
                                    b0 = ptrs[r0]
                                    b1 = ptrs[r1]
                                else:
                                    b0 = Int64(regions[Int64(r0)])
                                    b1 = Int64(regions[Int64(r1)])
                                at0 = b0 + row_off
                                at1 = b1 + row_off
                                if const_expr(self.format == "bf16"):
                                    a0, a1, a2, a3 = ld_global_nc_v4_u32(at0 + col0 * Int64(2))
                                    c0, c1, c2, c3 = ld_global_nc_v4_u32(at1 + col0 * Int64(2))
                                    self._accum_bf16_8(summed, a0, a1, a2, a3)
                                    self._accum_bf16_8(summed, c0, c1, c2, c3)
                                else:
                                    a0, a1 = ld_global_nc_v2_u32(at0 + col0)
                                    s0 = ld_global_nc_u8(at0 + Int64(self.width) + col0 // Int64(32))
                                    c0, c1 = ld_global_nc_v2_u32(at1 + col0)
                                    s1 = ld_global_nc_u8(at1 + Int64(self.width) + col0 // Int64(32))
                                    self._accum_fp8_8(summed, a0, a1, s0)
                                    self._accum_fp8_8(summed, c0, c1, s1)
                            if (ranks & Int32(1)) != Int32(0):
                                rl = ranks - Int32(1)
                                bl = Int64(0)
                                if rl < Int32(16):
                                    bl = ptrs[rl]
                                else:
                                    bl = Int64(regions[Int64(rl)])
                                atl = bl + row_off
                                if const_expr(self.format == "bf16"):
                                    a0, a1, a2, a3 = ld_global_nc_v4_u32(atl + col0 * Int64(2))
                                    self._accum_bf16_8(summed, a0, a1, a2, a3)
                                else:
                                    a0, a1 = ld_global_nc_v2_u32(atl + col0)
                                    s0 = ld_global_nc_u8(atl + Int64(self.width) + col0 // Int64(32))
                                    self._accum_fp8_8(summed, a0, a1, s0)
                        p0 = pack_f32x2_to_bfloat2(summed[0], summed[1])
                        p1 = pack_f32x2_to_bfloat2(summed[2], summed[3])
                        p2 = pack_f32x2_to_bfloat2(summed[4], summed[5])
                        p3 = pack_f32x2_to_bfloat2(summed[6], summed[7])
                        st_shared_v4_u32(vals_smem + Int32(col0) * Int32(2), p0, p1, p2, p3)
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
                        col0 = Int64(p * 2048) + Int64(thread) * Int64(8)
                        v0, v1, v2, v3 = ld_shared_v4_u32(vals_smem + Int32(col0) * Int32(2))
                        b = p * 8
                        s0, s1, s2, s3 = ld_global_v4_f32(exp_sc + col0 * Int64(4))
                        accumulator[b] = _add(accumulator[b], _mul(_bf16(_mul(_mul(_bf16_lo(v0), inv), s0)), weight))
                        accumulator[b + 1] = _add(accumulator[b + 1], _mul(_bf16(_mul(_mul(_bf16_hi(v0), inv), s1)), weight))
                        accumulator[b + 2] = _add(accumulator[b + 2], _mul(_bf16(_mul(_mul(_bf16_lo(v1), inv), s2)), weight))
                        accumulator[b + 3] = _add(accumulator[b + 3], _mul(_bf16(_mul(_mul(_bf16_hi(v1), inv), s3)), weight))
                        s4, s5, s6, s7 = ld_global_v4_f32(exp_sc + (col0 + Int64(4)) * Int64(4))
                        accumulator[b + 4] = _add(accumulator[b + 4], _mul(_bf16(_mul(_mul(_bf16_lo(v2), inv), s4)), weight))
                        accumulator[b + 5] = _add(accumulator[b + 5], _mul(_bf16(_mul(_mul(_bf16_hi(v2), inv), s5)), weight))
                        accumulator[b + 6] = _add(accumulator[b + 6], _mul(_bf16(_mul(_mul(_bf16_lo(v3), inv), s6)), weight))
                        accumulator[b + 7] = _add(accumulator[b + 7], _mul(_bf16(_mul(_mul(_bf16_hi(v3), inv), s7)), weight))
                    cute.arch.sync_threads()
            out_base = Int64(out_ptr.toint()) + row * Int64(self.width * 2)
            for p in cutlass.range_constexpr(passes):
                col0 = Int64(p * 2048) + Int64(thread) * Int64(8)
                b = p * 8
                o0 = pack_f32x2_to_bfloat2_rn(accumulator[b], accumulator[b + 1])
                o1 = pack_f32x2_to_bfloat2_rn(accumulator[b + 2], accumulator[b + 3])
                o2 = pack_f32x2_to_bfloat2_rn(accumulator[b + 4], accumulator[b + 5])
                o3 = pack_f32x2_to_bfloat2_rn(accumulator[b + 6], accumulator[b + 7])
                st_global_v4_u32(out_base + col0 * Int64(2), o0, o1, o2, o3)


def compile_ergo_tp_combine_aot(*, format):
    width, topk = 8192, 8
    return compile_program(ErgoTpCombine(width, topk, format), name=f"ergo_tp_combine_{format}",
        operands=(Operand("rank_regions", torch.int64, "[ranks]", align=8),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("ids", torch.uint32, "[rows,8]", align=4),
                  Operand("weights", torch.float32, "[rows,8]", align=4),
                  Operand("scale", torch.float32, "[256,8192]"),
                  Operand("out", torch.bfloat16, "[rows,8192]", "out")),
        scalars=tuple(Scalar(n) for n in ("ranks", "region_rows", "rows")),
        key=(width, topk, format), geometry=dict(width=width, topk=topk, format=format, eps=1e-12))
