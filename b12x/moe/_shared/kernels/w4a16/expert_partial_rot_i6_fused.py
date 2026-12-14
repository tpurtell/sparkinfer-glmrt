"""Production grouped Ergo EXL3 i6 reply writers (CuteAFD #804), fused into the ExpertPartial epilogue.

Byte for byte the records, gains and failure flags of the checked writers
``expert_partial_rot_i6`` (plain) and ``expert_partial_rot_i6_ref`` (RFC #573 mean direction
and gain), which stay the oracle. One 256-thread CTA per (region row, route) record, as an i6
record needs the row maximum before any code. What changes is how the epilogue gets there,
following the SM121 i8 epilogue (``ExpertPartialCheckedSM121``):

- launch with PDL: the static ``svh`` (and ``q``) rows are loaded with 64-bit predicated loads
  before ``griddepcontrol_wait``, then all eight BF16 FC2 slabs of a thread are in flight at
  once (64-bit evict-first loads), instead of 2-byte element loads per column;
- the inverse rotation is the same branchless H128 butterfly (same operations, same order);
- the mean variant computes each product ``y_c * q_c`` once in the loading thread and stages
  the products, not the restored row, in shared memory; thread ``t`` then sums columns
  ``t + 256 i`` in the canonical order of ``ExpertPartialRef._gain``. The products buffer is
  reused for the record, so the CTA holds 32 KiB of shared memory, not 39 KiB;
- the record is staged with aligned 32-bit shared stores (a lane quad's three code words and a
  warp's four scale bytes), not three byte stores per lane, then copied out as 16-byte stores.

The numerics are the checked writers' own helpers (``i6_row_scale``, ``i6_group_scale``,
``e5m3_value``, ``i6_code``) on the same values; the row and group maxima are NaN-propagating
maxima, so their reduction order does not change them.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr

from b12x._lib.intrinsics import (
    create_l2_evict_first_policy, f16x2_to_f32x2, ld_shared_f32, ld_shared_v4_u32, shared_ptr_to_u32,
    st_global_v4_u32, st_shared_u32, st_shared_v4_u32, u32_as_f32,
)
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _add, _fma, _mul, _view
from .expert_partial import (
    ExpertPartial, _atomic_or_global_u32, _ballot_sync_nz, _bf16x2_to_f32x2, _is_nonfinite_f32,
    _ld_global_nc_v2_u32_ef_pred_barrier, _ld_global_nc_v2_u32_pred,
)
from .expert_partial_ref import (
    e5m3_value, f32_bits, gain_offset, i6_code, i6_group_scale, i6_row_bytes, i6_row_scale,
)
from .kernel import _lane_bit_sign_f32

THREADS = 256
WARPS = THREADS // 32


class ExpertPartialRotI6Fused:
    """Grouped BF16 rotated FC2 ``[rows, topk, width]`` -> i6 records, plain or with the mean."""

    def __init__(self, width, topk, mean, *, use_pdl=True):
        if width <= 0 or width % 1024 or width > 8192:
            raise ValueError("grouped i6 replies require an H1024 width of at most 8192")
        if topk <= 0:
            raise ValueError("expert partials require positive topk")
        if type(mean) is not bool:
            raise ValueError("mean must be a bool")
        self.width, self.topk, self.mean = width, topk, mean
        self.use_pdl = bool(use_pdl)
        self.stride = i6_row_bytes(width)
        self.slabs = width // 1024
        self.code_bytes = width * 6 // 8
        self.max_region_rows = 0x7FFF_FFFF // topk
        # The branchless H128 of the SM121 i8 epilogue (ExpertPartialCheckedSM121).
        self.hadamard = ExpertPartial(width, topk, "bf16", rotated=True, fc2_dtype="bf16").hadamard

    def _storage(self):
        # The mean variant stages its F32 products here first, then the record.
        stage_n = max(4 * self.width if self.mean else 0, (self.stride + 15) // 16 * 16)

        class Storage:
            pass

        Storage.__annotations__ = {
            "maxima": cute.struct.Align[cute.struct.MemRange[Float32, WARPS], 16],
            "totals": cute.struct.Align[cute.struct.MemRange[Float32, WARPS], 16],
            "stage": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, stage_n], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, q: cute.Pointer, out: cute.Pointer,
                 nonfinite_flag: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            self.kernel(fc2, svh, ids, expert_map, row_map, q, out, nonfinite_flag,
                        rows, local_experts, experts, self._storage()).launch(
                grid=(region_rows * Int32(self.topk), 1, 1), block=(THREADS, 1, 1), stream=stream,
                use_pdl=self.use_pdl)

    @cute.jit
    def _unrotate(self, p01: Uint32, p23: Uint32, s01: Uint32, s23: Uint32, valid: Int32,
                  sg0: Float32, sg1: Float32, sg2: Float32, sg3: Float32, sg4: Float32):
        """ExpertPartial._load_quad (rotated, BF16 FC2) on preloaded words: H128 then svh."""
        v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if valid != Int32(0):
            f0, f1 = _bf16x2_to_f32x2(p01)
            f2, f3 = _bf16x2_to_f32x2(p23)
            h0, h1, h2, h3 = self.hadamard._had128_quad_branchless(f0, f1, f2, f3, sg0, sg1, sg2, sg3, sg4)
            s0, s1 = f16x2_to_f32x2(s01)
            s2, s3 = f16x2_to_f32x2(s23)
            v0 = h0 * s0
            v1 = h1 * s1
            v2 = h2 * s2
            v3 = h3 * s3
        return v0, v1, v2, v3

    @cute.jit
    def _stage(self, values, record: Int32, thread: Int32, warp: Int32, lane: Int32,
               gain: Float32, maxima):
        """ExpertPartialRef._stage_i6, with word-aligned shared stores."""
        amax = Float32(0.0)
        for k in cutlass.range_constexpr(4 * self.slabs):
            amax = cutlass.max(amax, cute.math.abs(values[k]))
        for shift in cutlass.range_constexpr(5):
            amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift))
        if lane == Int32(0):
            maxima[warp] = amax
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(WARPS):
            amax = cutlass.max(amax, Float32(maxima[w]))
        s_row = i6_row_scale(amax)
        quad = lane & Int32(3)
        for i in cutlass.range_constexpr(self.slabs):
            gmax = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                gmax = cutlass.max(gmax, cute.math.abs(values[4 * i + j]))
            for shift in cutlass.range_constexpr(3):
                gmax = cutlass.max(gmax, cute.arch.shuffle_sync_bfly(gmax, offset=1 << shift))
            word, code = Uint32(0), Uint32(0)
            if s_row > Float32(0.0):
                code = i6_group_scale(gmax, s_row)
                step = _mul(e5m3_value(code), s_row)
                for j in cutlass.range_constexpr(4):
                    word = word | (i6_code(values[4 * i + j], step) << Uint32(6 * j))
            # A lane quad's four 24-bit words are three little-endian u32: lane j < 3 of the
            # quad stores bytes 4j..4j+3 = (word_j >> 8j) | (word_{j+1} << (24 - 8j)).
            following = Uint32(cute.arch.shuffle_sync_down(word, offset=1))
            if quad < Int32(3):
                shift = Uint32(quad) << Uint32(3)
                packed = (word >> shift) | (following << (Uint32(24) - shift))
                st_shared_u32(record + Int32(i * 768) + warp * Int32(96) + (lane >> Int32(2)) * Int32(12)
                              + quad * Int32(4), packed)
            # Lanes 0, 8, 16, 24 hold the warp's four group codes (each group's eight lanes agree).
            c1 = Uint32(cute.arch.shuffle_sync_down(code, offset=8))
            c2 = Uint32(cute.arch.shuffle_sync_down(code, offset=16))
            c3 = Uint32(cute.arch.shuffle_sync_down(code, offset=24))
            if lane == Int32(0):
                st_shared_u32(record + Int32(self.code_bytes + i * 32) + warp * Int32(4),
                              code | (c1 << Uint32(8)) | (c2 << Uint32(16)) | (c3 << Uint32(24)))
        if thread == Int32(0):
            st_shared_v4_u32(record + Int32(self.code_bytes + self.width // 32),
                             f32_bits(s_row), f32_bits(gain), Uint32(0), Uint32(0))

    @cute.kernel
    def kernel(self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
               expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, q_ptr: cute.Pointer,
               out_ptr: cute.Pointer, flag_ptr: cute.Pointer,
               rows: Int32, local_experts: Int32, experts: Int32, Storage: cutlass.Constexpr):
        pair = Int64(cute.arch.block_idx()[0])
        row_map = _view(row_map_ptr)
        row = Int64(row_map[pair // Int64(self.topk)])
        # row_map is uint32: Int64() sign-extends 0xFFFFFFFF to -1, so bound both sides.
        # The row is CTA-uniform, so all threads enter or skip the barriers together.
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp, lane = thread >> Int32(5), thread & Int32(31)
            source = row * Int64(self.topk) + pair % Int64(self.topk)
            ids, expert_map = _view(ids_ptr), _view(expert_map_ptr)
            raw = Int32(ids[source])
            expert = Int32(-1)
            if raw >= Int32(0) and raw < experts:
                expert = Int32(expert_map[Int64(raw)])
            valid = (expert >= Int32(0) and expert < local_experts).to(Int32)

            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            maxima = storage.maxima.get_tensor(cute.make_layout((WARPS,)))
            totals = storage.totals.get_tensor(cute.make_layout((WARPS,)))
            stage = shared_ptr_to_u32(storage.stage.data_ptr())

            # Static per-expert rows first (safe before the PDL wait), as the SM121 i8 epilogue.
            svh_addr = Int64(svh_ptr.toint())
            q_addr = Int64(q_ptr.toint())
            expert_col0 = Int64(expert) * Int64(self.width)
            s01s, s23s, q01s, q23s = [], [], [], []
            for i in cutlass.range_constexpr(self.slabs):
                col = Int64(i * 1024) + Int64(thread) * Int64(4)
                s01, s23 = _ld_global_nc_v2_u32_pred(svh_addr + (expert_col0 + col) * Int64(2), valid)
                s01s.append(s01)
                s23s.append(s23)
                if const_expr(self.mean):
                    q01, q23 = _ld_global_nc_v2_u32_pred(q_addr + (expert_col0 + col) * Int64(2), valid)
                    q01s.append(q01)
                    q23s.append(q23)

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            fc2_addr = Int64(fc2_ptr.toint()) + source * Int64(self.width * 2)
            policy = create_l2_evict_first_policy()
            p01s, p23s = [], []
            for i in cutlass.range_constexpr(self.slabs):
                col = Int64(i * 1024) + Int64(thread) * Int64(4)
                p01, p23 = _ld_global_nc_v2_u32_ef_pred_barrier(fc2_addr + col * Int64(2), valid, policy)
                p01s.append(p01)
                p23s.append(p23)

            sg0 = _lane_bit_sign_f32(lane, Int32(1))
            sg1 = _lane_bit_sign_f32(lane, Int32(2))
            sg2 = _lane_bit_sign_f32(lane, Int32(4))
            sg3 = _lane_bit_sign_f32(lane, Int32(8))
            sg4 = _lane_bit_sign_f32(lane, Int32(16))
            values = cute.make_rmem_tensor((4 * self.slabs,), Float32)
            nf = Uint32(0)
            for i in cutlass.range_constexpr(self.slabs):
                v0, v1, v2, v3 = self._unrotate(p01s[i], p23s[i], s01s[i], s23s[i], valid,
                                                sg0, sg1, sg2, sg3, sg4)
                values[4 * i] = v0
                values[4 * i + 1] = v1
                values[4 * i + 2] = v2
                values[4 * i + 3] = v3
                nf = nf | _is_nonfinite_f32(v0) | _is_nonfinite_f32(v1) | _is_nonfinite_f32(v2) \
                    | _is_nonfinite_f32(v3)

            gain = Float32(0.0)
            if const_expr(self.mean):
                if valid != Int32(0):
                    # Products in column order: thread t then reads columns t + 256 i.
                    for i in cutlass.range_constexpr(self.slabs):
                        q0, q1 = _bf16x2_to_f32x2(q01s[i])
                        q2, q3 = _bf16x2_to_f32x2(q23s[i])
                        st_shared_v4_u32(stage + Int32(i * 4096) + thread * Int32(16),
                                         f32_bits(_mul(values[4 * i], q0)),
                                         f32_bits(_mul(values[4 * i + 1], q1)),
                                         f32_bits(_mul(values[4 * i + 2], q2)),
                                         f32_bits(_mul(values[4 * i + 3], q3)))
                    cute.arch.sync_threads()
                    partial = Float32(0.0)
                    for i in cutlass.range_constexpr(self.width // THREADS):
                        partial = _add(partial, ld_shared_f32(stage + thread * Int32(4) + Int32(4 * THREADS * i)))
                    for shift in cutlass.range_constexpr(5):
                        partial = _add(partial, Float32(cute.arch.shuffle_sync_bfly(partial, offset=1 << shift)))
                    if lane == Int32(0):
                        totals[warp] = partial
                    # Also retires every products read before the record reuses the buffer.
                    cute.arch.sync_threads()
                    for w in cutlass.range_constexpr(WARPS):
                        gain = _add(gain, Float32(totals[w]))
                    nf = nf | _is_nonfinite_f32(gain)
                    negative = u32_as_f32(f32_bits(gain) ^ Uint32(0x80000000))
                    for i in cutlass.range_constexpr(self.slabs):
                        q0, q1 = _bf16x2_to_f32x2(q01s[i])
                        q2, q3 = _bf16x2_to_f32x2(q23s[i])
                        qs = (q0, q1, q2, q3)
                        for j in cutlass.range_constexpr(4):
                            residual = _fma(negative, qs[j], values[4 * i + j])
                            values[4 * i + j] = residual
                            nf = nf | _is_nonfinite_f32(residual)

            fault_mask = _ballot_sync_nz(nf)
            if lane == Int32(0) and fault_mask != Uint32(0):
                _atomic_or_global_u32(Int64(flag_ptr.toint()), Uint32(1))

            self._stage(values, stage, thread, warp, lane, gain, maxima)
            cute.arch.sync_threads()
            dst = Int64(out_ptr.toint()) + pair * Int64(self.stride)
            for k in cutlass.range_constexpr((self.stride // 16 + THREADS - 1) // THREADS):
                index = thread + Int32(THREADS * k)
                if index < Int32(self.stride // 16):
                    w0, w1, w2, w3 = ld_shared_v4_u32(stage + index * Int32(16))
                    st_global_v4_u32(dst + Int64(index) * Int64(16), w0, w1, w2, w3)


class _Plain(ExpertPartialRotI6Fused):
    """The 7-pointer ABI of the plain writer (no direction operand)."""

    def __init__(self, width, topk):
        super().__init__(width, topk, False)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, out: cute.Pointer,
                 nonfinite_flag: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            # q is constexpr-unused without the mean.
            self.kernel(fc2, svh, ids, expert_map, row_map, svh, out, nonfinite_flag,
                        rows, local_experts, experts, self._storage()).launch(
                grid=(region_rows * Int32(self.topk), 1, 1), block=(THREADS, 1, 1), stream=stream,
                use_pdl=self.use_pdl)


def compile_expert_partial_rot_i6_fused_aot(*, width, topk, fc2_dtype, mean):
    """The production grouped i6 writer: the plain ABI and geometry of
    ``expert_partial_rot_i6`` (``mean=False``) or those of ``expert_partial_rot_i6_ref``
    (``mean=True``, direction operand ``q``)."""
    fc2_dtype = str(fc2_dtype).strip().lower()
    if fc2_dtype != "bf16":
        raise ValueError("rotated i6 requires bf16 fc2")
    if type(mean) is not bool:
        raise ValueError("mean must be a bool")
    op = ExpertPartialRotI6Fused(width, topk, True) if mean else _Plain(width, topk)
    name = "expert_partial_rot_i6_mean_fused" if mean else "expert_partial_rot_i6_fused"

    def validate(scalars):
        if int(scalars[0]) > op.max_region_rows:
            raise ValueError(f"{name}: grid.x overflow")

    geometry = dict(width=width, topk=topk, format="i6", rotated=True, row_bytes=op.stride)
    if mean:
        geometry.update(reference=True, gain_offset=gain_offset(width, "i6"))
    geometry.update(fc2_dtype=fc2_dtype, check_nonfinite=True, max_region_rows=op.max_region_rows)
    return compile_program(
        op, name=name,
        operands=(
            Operand("fc2", torch.bfloat16, f"[rows,{topk},{width}]"),
            Operand("svh", torch.float16, f"[local_experts,{width}]"),
            Operand("ids", torch.int32, f"[rows,{topk}]", align=4),
            Operand("expert_map", torch.int32, "[experts]", align=4),
            Operand("row_map", torch.uint32, "[region_rows]", align=4),
            *((Operand("q", torch.bfloat16, f"[local_experts,{width}]"),) if mean else ()),
            Operand("out", torch.uint8, f"[region_rows,{topk},{op.stride}]", "out"),
            Operand("nonfinite_flag", torch.uint32, "[1]", "inout", align=4),
        ),
        scalars=tuple(Scalar(n) for n in ("region_rows", "rows", "local_experts", "experts")),
        key=(width, topk, "i6", True, fc2_dtype, True, mean, "fused"),
        geometry=geometry,
        validate_scalars=validate,
    )
