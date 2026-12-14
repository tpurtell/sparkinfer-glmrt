"""Checked grouped Ergo epilogue. One CTA restores a route and removes its mean direction before packing."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import u32_as_f32, ld_shared_v4_u32, shared_ptr_to_u32, st_global_v4_u32
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _fma, _view
from .expert_partial import (
    ExpertPartial, _atomic_or_global_u32, _ballot_sync_nz, _is_nonfinite_f32,
)
from .expert_partial_ref import ExpertPartialRef, f32_bits, gain_offset


class ExpertPartialRotI6Ref(ExpertPartialRef):
    def __init__(self, width, topk):
        super().__init__(width, topk, "i6", True)
        # Only the grouped loader is used. The wire layout belongs to _stage_i6.
        self.loader = ExpertPartial(width, topk, "bf16", rotated=True, fc2_dtype="bf16")

    def _storage(self):
        # Preserve the rank kernel’s gain reduction order across the inverse rotation.
        class Storage:
            pass

        Storage.__annotations__ = {
            "restored": cute.struct.Align[cute.struct.MemRange[Float32, self.width], 16],
            "totals": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
            "maxima": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
            "record": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.stride], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, fc2: cute.Pointer, svh: cute.Pointer, ids: cute.Pointer,
                 expert_map: cute.Pointer, row_map: cute.Pointer, q: cute.Pointer, out: cute.Pointer,
                 nonfinite_flag: cute.Pointer,
                 region_rows: Int32, rows: Int32, local_experts: Int32, experts: Int32,
                 stream: cuda.CUstream):
        if region_rows > Int32(0) and region_rows <= Int32(self.max_region_rows):
            self.rot_kernel(fc2, svh, ids, expert_map, row_map, q, out, nonfinite_flag,
                            rows, local_experts, experts, self._storage()).launch(
                grid=(region_rows * Int32(self.topk), 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def rot_kernel(self, fc2_ptr: cute.Pointer, svh_ptr: cute.Pointer, ids_ptr: cute.Pointer,
                   expert_map_ptr: cute.Pointer, row_map_ptr: cute.Pointer, q_ptr: cute.Pointer, out_ptr: cute.Pointer,
                   flag_ptr: cute.Pointer, rows: Int32, local_experts: Int32, experts: Int32,
                   Storage: cutlass.Constexpr):
        pair = Int64(cute.arch.block_idx()[0])
        row_map = _view(row_map_ptr)
        row = Int64(row_map[pair // Int64(self.topk)])
        if row >= Int64(0) and row < Int64(rows):
            thread = Int32(cute.arch.thread_idx()[0])
            warp, lane = thread >> Int32(5), thread & Int32(31)
            source = row * Int64(self.topk) + pair % Int64(self.topk)
            ids, expert_map = _view(ids_ptr), _view(expert_map_ptr)
            raw = Int32(ids[source])
            expert = Int32(-1)
            if raw >= Int32(0) and raw < experts:
                expert = Int32(expert_map[Int64(raw)])

            fc2, svh = _view(fc2_ptr), _view(svh_ptr)
            storage = cutlass.memory.SmemAllocator().allocate(Storage)
            restored = storage.restored.get_tensor(cute.make_layout((self.width,)))
            totals = storage.totals.get_tensor(cute.make_layout((8,)))
            values = cute.make_rmem_tensor((4 * self.slabs,), Float32)
            nf = Uint32(0)
            for i in cutlass.range_constexpr(self.slabs):
                col = Int64(i * 1024) + Int64(thread) * Int64(4)
                quad = self.loader._load_quad(Int64(fc2_ptr.toint()), fc2, svh,
                                              source * Int64(self.width), expert, col, lane, local_experts)
                for j in cutlass.range_constexpr(4):
                    values[4 * i + j] = quad[j]
                    restored[col + Int64(j)] = quad[j]
                    nf = nf | _is_nonfinite_f32(quad[j])
            cute.arch.sync_threads()
            gain = Float32(0.0)
            if expert >= Int32(0) and expert < local_experts:
                qv = _view(q_ptr)
                q_base = Int64(expert) * Int64(self.width)
                gain = self._gain(restored, qv, Int64(0), q_base, thread, warp, lane, totals)
                nf = nf | _is_nonfinite_f32(gain)
                negative = u32_as_f32(f32_bits(gain) ^ Uint32(0x80000000))
                for i in cutlass.range_constexpr(self.slabs):
                    col = q_base + Int64(i * 1024) + Int64(thread) * Int64(4)
                    for j in cutlass.range_constexpr(4):
                        residual = _fma(negative, Float32(qv[col + Int64(j)]), values[4 * i + j])
                        values[4 * i + j] = residual
                        nf = nf | _is_nonfinite_f32(residual)
            fault_mask = _ballot_sync_nz(nf)
            if lane == Int32(0) and fault_mask != Uint32(0):
                _atomic_or_global_u32(Int64(flag_ptr.toint()), Uint32(1))

            maxima = storage.maxima.get_tensor(cute.make_layout((8,)))
            record = shared_ptr_to_u32(storage.record.data_ptr())
            self._stage_i6(values, record, thread, warp, lane, gain, maxima)
            cute.arch.sync_threads()
            dst = Int64(out_ptr.toint()) + pair * Int64(self.stride)
            for k in cutlass.range_constexpr((self.stride // 16 + 255) // 256):
                index = thread + Int32(256 * k)
                if index < Int32(self.stride // 16):
                    w0, w1, w2, w3 = ld_shared_v4_u32(record + index * Int32(16))
                    st_global_v4_u32(dst + Int64(index) * Int64(16), w0, w1, w2, w3)


def compile_expert_partial_rot_i6_ref_aot(*, width, topk, fc2_dtype):
    fc2_dtype = str(fc2_dtype).strip().lower()
    if fc2_dtype != "bf16":
        raise ValueError("rotated i6 requires bf16 fc2")
    op = ExpertPartialRotI6Ref(width, topk)

    def validate(scalars):
        if int(scalars[0]) > op.max_region_rows:
            raise ValueError("expert_partial_rot_i6_ref: grid.x overflow")

    return compile_program(
        op, name="expert_partial_rot_i6_ref",
        operands=(
            Operand("fc2", torch.bfloat16, f"[rows,{topk},{width}]"),
            Operand("svh", torch.float16, f"[local_experts,{width}]"),
            Operand("ids", torch.int32, f"[rows,{topk}]", align=4),
            Operand("expert_map", torch.int32, "[experts]", align=4),
            Operand("row_map", torch.uint32, "[region_rows]", align=4),
            Operand("q", torch.bfloat16, f"[local_experts,{width}]"),
            Operand("out", torch.uint8, f"[region_rows,{topk},{op.stride}]", "out"),
            Operand("nonfinite_flag", torch.uint32, "[1]", "inout", align=4),
        ),
        scalars=tuple(Scalar(n) for n in ("region_rows", "rows", "local_experts", "experts")),
        key=(width, topk, "i6", True, fc2_dtype, True, True),
        geometry=dict(width=width, topk=topk, format="i6", rotated=True, row_bytes=op.stride,
                      reference=True, gain_offset=gain_offset(width, "i6"),
                      fc2_dtype=fc2_dtype, check_nonfinite=True, max_region_rows=op.max_region_rows),
        validate_scalars=validate,
    )
