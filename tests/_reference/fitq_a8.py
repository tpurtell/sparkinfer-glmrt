"""SM120 flat FITQ A8 reference for the broadcast-SUH, SiLU, S32 path.

Use FitqProjection's independent CPU decode (2q - 2*centre) throughout.
Only reciprocal and exp2 need the GPU's approximate instructions. Everything
else follows the rounding order of the routed computation in PyTorch.
"""

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32, T, dsl_user_op
import torch


_RS = 128 ** -0.5


@dsl_user_op
def _approx(x, instruction, *, loc=None, ip=None):
    return Float32(llvm.inline_asm(
        T.f32(), [Float32(x).ir_value(loc=loc, ip=ip)], instruction, "=f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    ))


@lru_cache
def _probe(op, n, device):
    instruction = {"rcp": "rcp.approx.ftz.f32 $0, $1;", "ex2": "ex2.approx.ftz.f32 $0, $1;"}[op]

    @cute.kernel
    def kernel(src: cute.Tensor, dst: cute.Tensor):
        i = cute.arch.block_idx()[0] * Int32(256) + cute.arch.thread_idx()[0]
        if i < Int32(n):
            dst[i] = _approx(src[i], instruction)

    @cute.jit
    def launch(src: cute.Tensor, dst: cute.Tensor, stream):
        kernel(src, dst).launch(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream)

    sample = torch.empty(n, dtype=torch.float32, device=device)
    return cute.compile(launch, from_dlpack(sample), from_dlpack(torch.empty_like(sample)),
                        cuda.CUstream(torch.cuda.current_stream().cuda_stream))


def _device_op(op, x):
    src = x.contiguous().view(-1)
    dst = torch.empty_like(src)
    _probe(op, src.numel(), src.device)(
        from_dlpack(src), from_dlpack(dst), cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    )
    return dst.view_as(x)


def _fma(a, b, c):
    """One rounding to FP32. Round the exact FP64 product plus c to odd
    using the TwoSum residual, avoiding double rounding at FP32 midpoints.
    """
    prod, c = a.double() * b.double(), c.double()
    total = prod + c
    delta = total - prod
    error = (prod - (total - delta)) + (c - delta)
    bits = total.view(torch.int64)
    adjust = (error != 0) & ((bits & 1) == 0)
    step = torch.where((error > 0) == (total > 0), 1, -1)
    return torch.where(adjust, bits + step, bits).view(torch.float64).float()


def _hadamard(x, bits=range(7)):
    """Unnormalized H128. Round each butterfly in the input dtype."""
    shape = x.shape
    for bit in bits:
        lo, hi = x.reshape(-1, 2, 1 << bit).unbind(1)
        x = torch.stack((lo + hi, lo - hi), 1)
    return x.reshape(shape)


def _rotate(x, suh):
    # Bring the largest BF16 magnitude in each K128 block into [16,32)
    # before the packed FP16 butterfly. Undo that scaling in the metadata.
    blocks = x.float().reshape(len(x), -1, 128)
    exponent = blocks.abs().amax(-1).view(torch.int32) >> 23
    power = (258 - exponent).clamp(1, 254) - 127
    factor = torch.where(exponent > 0, torch.exp2(power.float()), 0.)
    values = (blocks * factor[..., None]).half() * suh.reshape(1, -1, 128)
    values = _hadamard(values, (5, 6, 0, 1, 2, 3, 4)).float()
    top = values.abs().amax(-1)
    inv = torch.where(top > 2.**-126, _device_op("rcp", top) * 126.9995, 0.).half().float()
    scale = torch.where(inv > 0, (torch.exp2(-power.float()) * _RS) * _device_op("rcp", inv), 0.)
    return (values * inv[..., None]).round(), scale


def _project(projection, q, scale):
    # Integer K128 sums are exact in FP32 (128 * 127 * 229 < 2**24).
    # This deliberately never consumes the kernel's stored row sums.
    weights = projection.fragments.to(q.device, torch.float32)
    acc = q.new_zeros(len(q), weights.shape[1])
    for block, w in enumerate(weights.split(128)):
        dot = q[:, block] @ w
        acc = _fma(dot, scale[:, block:block + 1], acc)
    return acc * projection.scale


def _activate(gate, up, signs):
    sg, su, sd = signs.float().chunk(3)
    g = _hadamard(gate.half().float()) * _RS * sg
    u = _hadamard(up.half().float()) * _RS * su
    silu = g * _device_op("rcp", _device_op("ex2", g * -1.4426950216293335) + 1.)
    a = silu * u
    # First butterfly fuses the even lane's sign multiply.
    odd = a[:, 1::2] * sd[1::2]
    plus = _fma(a[:, ::2], sd[::2], odd)
    minus = _fma(a[:, ::2], sd[::2], -odd)
    h = _hadamard(torch.stack((plus, minus), -1), range(1, 7)).reshape(len(a), -1, 128)
    top = h.abs().amax(-1)
    inv = torch.where(top > 2.**-126, _device_op("rcp", top) * 126.9995, 0.)
    return (h.double() * inv[..., None].double()).round().float(), top * (_RS / 127.)


def routed_a8(x, weights, ids, gate, up, down, rotations, shift):
    """Evaluate each expert independently, then reduce routes in integer space."""
    q, scale = _rotate(x, rotations.gate_suh)
    values = x.new_empty((*ids.shape, x.shape[1]), dtype=torch.float32)
    largest = torch.empty_like(weights)
    for expert in ids.unique().tolist():
        row, slot = torch.where(ids == expert)
        g = _project(gate[expert], q[row], scale[row])
        u = _project(up[expert], q[row], scale[row])
        q2, scale2 = _activate(g, u, rotations.intermediate[expert])
        values[row, slot] = _hadamard(_project(down[expert], q2, scale2))
        largest[row, slot] = scale2.amax(-1)

    exponent = (largest * weights.abs()).amax(-1).view(torch.int32) >> 23
    power = torch.where(exponent > 0, shift + 127 - exponent, 0).float()
    signs = rotations.down_svh[ids.long()].float() * _RS
    scaled = values * (weights * torch.exp2(power[:, None]))[..., None] * signs
    terms = scaled.round()
    assert terms.abs().max() < 2**31
    total = terms.long().sum(1)
    assert total.abs().max() < 2**31
    return torch.where(exponent[:, None] > 0, total.float() * torch.exp2(-power[:, None]), 0.)
