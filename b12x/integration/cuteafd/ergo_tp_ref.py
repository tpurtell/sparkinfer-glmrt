"""Ergo coordinator combine of referenced replies (CuteAFD RFC #573) and of i6 replies.

``ergo_tp_combine_{fp8,nvfp4r,i8,i6}_ref`` read records written by ``expert_partial_ref``
(the residual ``rho = fma(-g, q, y)`` plus the trailer gain ``g``) and add ``g_r * q_r`` back
per rank, in the format's locked order, with ``s`` the F32 column accumulator and ranks in
index order (CuteAFD ``cuteafd_core::reply_ref::combine``):

- fp8, nvfp4r and i6 (interleaved): per rank ``s = s + decode_r[i]``, then
  ``s = fma(g_r, q_r[i], s)``;
- i8 (ranks first, ``_sum_integer``): ``s = s + decode_r[i]`` for every rank, then per rank
  ``s = fma(g_r, q_r[i], s)``.

``q_r`` comes from the coordinator's staging slot ``staging[256][ranks][8192]`` BF16 (the
gather kernel's output for this unit). After the sum, the BF16 pack, RMS norm, expert scale
and route weight are ``ergo_tp.ErgoTpCombine``'s, unchanged. ``ergo_tp_combine_i6`` reads
transform-off i6 records with ``ergo_tp_combine``'s ABI. The transform-off fp8/nvfp4r/i8
programs stay ``ergo_tp``'s. No ``_live`` twins: the Spark combine runs eagerly.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64, const_expr

from b12x._lib.intrinsics import (
    div_rn_f32,
    ld_global_nc_u32_l2hint,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_f32,
    ld_shared_bf16_to_f32,
    ld_shared_v4_u32,
    pack_f32x2_to_bfloat2,
    pack_f32x2_to_bfloat2_rn,
    shared_ptr_to_u32,
    st_global_v4_f32,
    st_global_v4_u32_l2hint,
    st_shared_v2_u32,
    st_shared_v4_u32,
    weight_stream_policy,
)
from b12x.attention._shared.kv_int_quant import cvt_f16_bits_to_f32, u8x4_asym_sub_zp_to_bf16x2x2
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo
from b12x.moe._shared.kernels.w4a16.expert_partial_ref import (REF_FORMATS, _check_combination, e5m3_value,
                                                              gain_offset, i6_field_value, reference_row_bytes)
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import _bf16, _warp_sum
from .ergo_tp import (ErgoTpCombine, _ld_global_nc_f32_l2hint, _ld_global_nc_u8_l2hint,
                      _ld_global_nc_u16_l2hint)
from .pointwise import _add, _fma, _mul, _sqrt_rn, _view

WIDTH, TOPK, EXPERTS = 8192, 8, 256


class ErgoTpCombineRef(ErgoTpCombine):
    reads_integer = True

    def __init__(self, width, topk, format, reference):
        if width != WIDTH or topk != TOPK:
            raise ValueError(f"ErgoTpCombineRef is specialized for width {WIDTH} and topk {TOPK}")
        if format not in REF_FORMATS:
            raise ValueError(f"referenced combines read {'/'.join(REF_FORMATS)}, not {format}")
        if not reference and format != "i6":
            raise ValueError(f"the transform-off {format} combine is ergo_tp's")
        # Not ErgoTpCombine.__init__: partial_row_bytes knows no i6 record.
        self.width, self.topk, self.format, self.reference = width, topk, format, reference
        self.stride = reference_row_bytes(width, format, reference)
        self.gain_at = gain_offset(width, format)
        self.integer = format == "i8"
        self.elems_per_pass = {"fp8": 16, "nvfp4r": 32, "i6": 32, "i8": 8}[format]
        self.passes = self.width // (256 * self.elems_per_pass)

    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, ids: cute.Pointer,
                 weights: cute.Pointer, scale: cute.Pointer, staging: cute.Pointer, out: cute.Pointer,
                 ranks: Int32, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0):
            self.kernel_ref(
                *(_view(p) for p in (rank_regions, row_map, ids, weights)),
                scale, staging, out, ranks, rows, self._storage(),
            ).launch(grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)

    # -- the rank sum ----------------------------------------------------------------------

    @cute.jit
    def _add_back(self, summed: cute.Tensor, count: cutlass.Constexpr, at: Int64, q_addr: Int64,
                  policy: Uint64):
        """summed[k] = fma(g, q[k], summed[k]) for ``count`` columns of one rank."""
        g = _ld_global_nc_f32_l2hint(at + Int64(self.gain_at), policy)
        if const_expr(count == 4):
            w0, w1 = ld_global_nc_v2_u32(q_addr)
            words = (w0, w1)
            for k in cutlass.range_constexpr(2):
                summed[2 * k] = _fma(g, _bf16_lo(words[k]), summed[2 * k])
                summed[2 * k + 1] = _fma(g, _bf16_hi(words[k]), summed[2 * k + 1])
        else:
            for v in cutlass.range_constexpr(count // 8):
                w0, w1, w2, w3 = ld_global_nc_v4_u32(q_addr + Int64(16 * v))
                words = (w0, w1, w2, w3)
                for k in cutlass.range_constexpr(4):
                    summed[8 * v + 2 * k] = _fma(g, _bf16_lo(words[k]), summed[8 * v + 2 * k])
                    summed[8 * v + 2 * k + 1] = _fma(g, _bf16_hi(words[k]), summed[8 * v + 2 * k + 1])

    @cute.jit
    def _accum_i6(self, summed: cute.Tensor, at: Int64, thread: Int32, policy: Uint64):
        """Add one rank's i6 group (thread t owns group t: columns 32 t .. 32 t + 31)."""
        codes = Int64(self.width * 6 // 8)
        base = at + Int64(thread) * Int64(24)
        words = cute.make_rmem_tensor((6,), Uint32)
        for k in cutlass.range_constexpr(6):
            words[k] = ld_global_nc_u32_l2hint(base + Int64(4 * k), policy)
        sigma = e5m3_value(_ld_global_nc_u8_l2hint(at + codes + Int64(thread), policy))
        s_row = _ld_global_nc_f32_l2hint(at + codes + Int64(self.width // 32), policy)
        for j in cutlass.range_constexpr(32):
            bit = 6 * j
            word, shift = bit // 32, bit % 32
            field = words[word] >> Uint32(shift)
            if const_expr(shift > 26):
                field = field | (words[word + 1] << Uint32(32 - shift))
            summed[j] = _add(summed[j], i6_field_value(field & Uint32(63), sigma, s_row))

    @cute.jit
    def _sum_float(self, summed: cute.Tensor, ptrs, regions, ranks: Int32, row_off: Int64, col0: Int64,
                   staging_route: Int64, thread: Int32, policy: Uint64):
        """Interleaved order: per rank, the decoded record, then its add-back."""
        ep = self.elems_per_pass
        for rank in cutlass.range(ranks, unroll=1):
            at = self._rank_base(rank, ptrs, regions) + row_off
            if const_expr(self.format == "i6"):
                self._accum_i6(summed, at, thread, policy)
            else:
                self._accum_one_rank(summed, self._load_one_rank(at, col0, policy))
            if const_expr(self.reference):
                q_addr = staging_route + (Int64(rank) * Int64(self.width) + col0) * Int64(2)
                self._add_back(summed, ep, at, q_addr, policy)

    @cute.jit
    def _sum_integer_ref(self, summed: cute.Tensor, ptrs, regions, ranks: Int32, row_off: Int64,
                         col0: Int64, staging_route: Int64, policy: Uint64):
        """Ranks first: ErgoTpCombine._sum_integer's "i8" sum of four columns, then every
        rank's add-back."""
        for rank in cutlass.range(ranks, unroll=1):
            at = self._rank_base(rank, ptrs, regions) + row_off
            word = ld_global_nc_u32_l2hint(at + col0, policy)
            group = col0 // Int64(64)
            scale = cvt_f16_bits_to_f32(
                _ld_global_nc_u16_l2hint(at + Int64(self.width) + group * Int64(2), policy))
            zero = _ld_global_nc_u8_l2hint(at + Int64(self.width + self.width // 32) + group, policy)
            b0, b1 = u8x4_asym_sub_zp_to_bf16x2x2(word, zero)
            summed[0] = _add(summed[0], _mul(_bf16_lo(b0), scale))
            summed[1] = _add(summed[1], _mul(_bf16_hi(b0), scale))
            summed[2] = _add(summed[2], _mul(_bf16_lo(b1), scale))
            summed[3] = _add(summed[3], _mul(_bf16_hi(b1), scale))
        for rank in cutlass.range(ranks, unroll=1):
            at = self._rank_base(rank, ptrs, regions) + row_off
            q_addr = staging_route + (Int64(rank) * Int64(self.width) + col0) * Int64(2)
            self._add_back(summed, 4, at, q_addr, policy)

    @cute.jit
    def route_sum(self, vals_smem: Int32, ptrs, regions, ranks: Int32, row_off: Int64,
                  staging_route: Int64, thread: Int32, policy: Uint64, sums: Int64,
                  f32_sink: cutlass.Constexpr):
        """The F32 rank sum of one (row, route), packed to BF16 into ``vals_smem`` (or, with
        ``f32_sink``, stored as F32 at ``sums``: the test oracle's view of the same sum)."""
        if const_expr(self.integer):
            for p in cutlass.range_constexpr(self.width // 1024):
                col0 = Int64(p * 1024) + Int64(thread) * Int64(4)
                summed = cute.make_rmem_tensor((4,), Float32)
                summed.fill(0.0)
                self._sum_integer_ref(summed, ptrs, regions, ranks, row_off, col0, staging_route, policy)
                if const_expr(f32_sink):
                    st_global_v4_f32(sums + col0 * Int64(4), summed[0], summed[1], summed[2], summed[3])
                else:
                    st_shared_v2_u32(vals_smem + Int32(col0) * Int32(2),
                                     pack_f32x2_to_bfloat2(summed[0], summed[1]),
                                     pack_f32x2_to_bfloat2(summed[2], summed[3]))
        else:
            ep = self.elems_per_pass
            for p in cutlass.range_constexpr(self.passes):
                col0 = Int64(p * 256 * ep) + Int64(thread) * Int64(ep)
                summed = cute.make_rmem_tensor((ep,), Float32)
                summed.fill(0.0)
                self._sum_float(summed, ptrs, regions, ranks, row_off, col0, staging_route, thread, policy)
                for sub in cutlass.range_constexpr(ep // 8):
                    o = sub * 8
                    if const_expr(f32_sink):
                        st_global_v4_f32(sums + (col0 + Int64(o)) * Int64(4),
                                         summed[o], summed[o + 1], summed[o + 2], summed[o + 3])
                        st_global_v4_f32(sums + (col0 + Int64(o + 4)) * Int64(4),
                                         summed[o + 4], summed[o + 5], summed[o + 6], summed[o + 7])
                    else:
                        q0 = pack_f32x2_to_bfloat2(summed[o + 0], summed[o + 1])
                        q1 = pack_f32x2_to_bfloat2(summed[o + 2], summed[o + 3])
                        q2 = pack_f32x2_to_bfloat2(summed[o + 4], summed[o + 5])
                        q3 = pack_f32x2_to_bfloat2(summed[o + 6], summed[o + 7])
                        st_shared_v4_u32(vals_smem + (Int32(col0) + Int32(o)) * Int32(2), q0, q1, q2, q3)

    # -- the routed branch -----------------------------------------------------------------

    @cute.kernel
    def kernel_ref(self, regions, row_map, ids, weights, scale_ptr: cute.Pointer,
                   staging_ptr: cute.Pointer, out_ptr: cute.Pointer, ranks: Int32, rows: Int32,
                   Storage: cutlass.Constexpr):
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

        # The normalization pass keeps ErgoTpCombine's column layout for every format.
        ep = 8 if self.integer else self.elems_per_pass
        passes = self.width // (256 * ep)
        accumulator = cute.make_rmem_tensor((32,), Float32)
        accumulator.fill(0.0)
        policy = weight_stream_policy(Int32(Int32(cute.arch.grid_dim()[0]) > Int32(16)))
        if row >= Int64(0) and row < Int64(rows):
            scale_base = Int64(scale_ptr.toint())
            staging = Int64(staging_ptr.toint())
            for route in cutlass.range(self.topk, unroll=1):
                slot = row * Int64(self.topk) + Int64(route)
                expert = Int64(ids[slot])
                # Masked slots carry an out-of-range ID (including 0xFFFFFFFF / -1).
                if expert >= Int64(0) and expert < Int64(EXPERTS):
                    row_off = (region * Int64(self.topk) + Int64(route)) * Int64(self.stride)
                    staging_route = staging + expert * Int64(ranks) * Int64(self.width * 2)
                    self.route_sum(vals_smem, ptrs, regions, ranks, row_off, staging_route, thread,
                                   policy, Int64(0), False)
                    cute.arch.sync_threads()
                    # ErgoTpCombine's canonical RMS tree: cols tid + 256*i, warp bfly, warp 0..7.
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


class ErgoTpCombineI6(ErgoTpCombineRef):
    """The transform-off i6 combine, with ergo_tp_combine's ABI."""

    def __init__(self, width, topk):
        super().__init__(width, topk, "i6", False)

    @cute.jit
    def __call__(self, rank_regions: cute.Pointer, row_map: cute.Pointer, ids: cute.Pointer,
                 weights: cute.Pointer, scale: cute.Pointer, out: cute.Pointer,
                 ranks: Int32, region_rows: Int32, rows: Int32, stream: cuda.CUstream):
        if region_rows > Int32(0):
            # The staging operand is constexpr-unused without a reference.
            self.kernel_ref(
                *(_view(p) for p in (rank_regions, row_map, ids, weights)),
                scale, scale, out, ranks, rows, self._storage(),
            ).launch(grid=(region_rows, 1, 1), block=(256, 1, 1), stream=stream)


def compile_ergo_tp_combine_ref_aot(*, format, reference=True):
    """``ergo_tp_combine_{format}_ref`` (``reference``) or the transform-off ``ergo_tp_combine_i6``.
    Any other combination is refused: the transform-off fp8/nvfp4r/i8 combines are ``ergo_tp``'s."""
    _check_combination(format, reference, "ergo_tp_combine")
    launch = ErgoTpCombineRef(WIDTH, TOPK, format, True) if reference else ErgoTpCombineI6(WIDTH, TOPK)
    name = f"ergo_tp_combine_{format}" + ("_ref" if reference else "")
    staging = ((Operand("staging", torch.bfloat16, f"[{EXPERTS},ranks,{WIDTH}]",
                        note="this unit's staging slot: canonical q per (expert, rank)"),)
               if reference else ())
    return compile_program(launch, name=name,
        operands=(Operand("rank_regions", torch.int64, "[ranks]", align=8),
                  Operand("row_map", torch.uint32, "[region_rows]", align=4),
                  Operand("ids", torch.uint32, f"[rows,{TOPK}]", align=4),
                  Operand("weights", torch.float32, f"[rows,{TOPK}]", align=4),
                  Operand("scale", torch.float32, f"[{EXPERTS},{WIDTH}]"),
                  *staging,
                  Operand("out", torch.bfloat16, f"[rows,{WIDTH}]", "out")),
        scalars=tuple(Scalar(n) for n in ("ranks", "region_rows", "rows")),
        key=(WIDTH, TOPK, format, reference),
        geometry=dict(width=WIDTH, topk=TOPK, format=format, eps=1e-12, reference=reference,
                      row_bytes=launch.stride, gain_offset=launch.gain_at if reference else None,
                      order="ranks_first" if format == "i8" else "interleaved"))
