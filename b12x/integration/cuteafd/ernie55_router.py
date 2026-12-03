"""F32 dual-router for ERNIE 5.5, including both full precision weight projections.

Only corrected scores compete for IDs. Output weights use the two uncorrected
sigmoids, normalize over the ten winners, then apply the gathered learned scale.
Ties within our selection order go to the lower expert ID. A fixed projection tile shares weight vectors over eight rows, with the
same per-row accumulation and reduction order at every live width.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from b12x._lib.intrinsics import div_rn_f32, fmax_f32
from ._common import Operand, Scalar, compile_program
from ._qwen4_kernels import _sigmoid
from .minimax_router import RouterF32Gemv
from .pointwise import _view


class _DualProjection(RouterF32Gemv):
    @cute.kernel
    def project_pair(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer,
                     scratch: cute.Pointer, rows: Int32):
        # Independent CTAs from both projections can occupy the device together
        # even for single-token decode. Only the grid and tail masks depend on M.
        plane = Int32(cute.arch.block_idx()[2])
        address = Int64(w0.toint())
        if plane == 1:
            address = Int64(w1.toint())
        w = cute.make_ptr(Float32, address, cute.AddressSpace.gmem, assumed_align=16)
        out = scratch + Int64(plane) * Int64(rows) * 512
        self._tile(x, w, out, rows)


class _DualRouter:
    def __init__(self):
        self.project = _DualProjection(512, 4096, cols=2, rows_per_tile=8)

    @cute.jit
    def __call__(self, x: cute.Pointer, w0: cute.Pointer, w1: cute.Pointer, bias: cute.Pointer,
                 scale: cute.Pointer, ids: cute.Pointer, weights: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        logits0 = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        logits1 = logits0 + Int64(rows) * 512
        self.project.project_pair(x, w0, w1, logits0, rows).launch(
            grid=(512 // self.project.cols, cute.ceil_div(rows, self.project.rows_per_tile), 2),
            block=(self.project.threads, 1, 1), stream=stream)
        self.select(logits0, logits1, bias, scale, ids, weights).launch(
            grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def select(self, logits0: cute.Pointer, logits1: cute.Pointer, bias: cute.Pointer,
               scale: cute.Pointer, ids: cute.Pointer, weights: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        lane = Int32(cute.arch.thread_idx()[0])
        logits0, logits1, bias = _view(logits0), _view(logits1), _view(bias)
        scale, ids, weights = _view(scale), _view(ids), _view(weights)
        scores = cute.make_rmem_tensor((16,), Float32)
        raw = cute.make_rmem_tensor((16,), Float32)
        for i in cutlass.range_constexpr(16):
            expert = i * 32 + lane
            at = row * 512 + expert
            raw[i] = _sigmoid(logits0[at]) + _sigmoid(logits1[at])
            scores[i] = raw[i] + bias[expert]
        denominator = Float32(0)
        my_score = Float32(0)
        my_expert = Int32(0)
        for k in cutlass.range_constexpr(10):
            best = Float32(-float("inf"))
            index = Int32(512)
            local_raw = Float32(0)
            for i in cutlass.range_constexpr(16):
                if scores[i] > best:
                    best, index = scores[i], i * 32 + lane
                    local_raw = raw[i]
            for shift in cutlass.range_constexpr(5):
                other = Float32(cute.arch.shuffle_sync_bfly(best, offset=1 << shift))
                other_id = Int32(cute.arch.shuffle_sync_bfly(index, offset=1 << shift))
                if (other > best) | ((other == best) & (other_id < index)):
                    best, index = other, other_id
            for i in cutlass.range_constexpr(16):
                if index == i * 32 + lane:
                    scores[i] = Float32(-float("inf"))
            score = Float32(cute.arch.shuffle_sync(local_raw, index % Int32(32)))
            denominator = denominator + score
            if lane == k:
                my_score = score
                my_expert = index
        if lane < 10:
            at = row * 10 + lane
            ids[at] = my_expert
            weights[at] = div_rn_f32(my_score, fmax_f32(denominator, Float32(1e-20))) * scale[my_expert]


def compile_ernie55_router_aot():
    return compile_program(_DualRouter(), name='ernie55_router',
        operands=(Operand('x', torch.bfloat16, '[rows,4096]'),
                  Operand('w0', torch.float32, '[512,4096]'), Operand('w1', torch.float32, '[512,4096]'),
                  Operand('bias', torch.float32, '[512]'), Operand('scale', torch.float32, '[512]'),
                  Operand('ids', torch.int32, '[rows,10]', 'out', align=4),
                  Operand('weights', torch.float32, '[rows,10]', 'out', align=4),
                  Operand('scratch', torch.float32, '[2,rows,512]', 'scratch')),
        scalars=(Scalar('rows'),), key=(), geometry=dict(experts=512, topk=10),
        scratch={'scratch': lambda rows: 4096 * rows}, doc=__doc__)
