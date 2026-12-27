"""FITQ 2.0 codes below 2 bits in the routed kernels (#1052): lane decode, on the GPU.

Bitwise against the independent bit-serial CPU oracle ``tests/_reference/fitq2_lowbit.py``. Tiles are
random and edge streams (any U32 stream is a valid tile), not encoder output.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Int32
import pytest
import torch

from tests._reference import fitq2_lowbit as lowref
from tests.moe.test_fitq2_lowbit_cpu import MARKERS
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

_TARGETS = ["codes", "f16", "s8", "f16_fused", "s8_fused"]


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("name", list(MARKERS))
def test_low_lane_decode_exact(name, target):
    """Option C registers of every lane for random and edge tiles: through the routed helpers the kernels call
    (``fitq2_load_lane_codes_shared`` / ``fitq2_codes_to_half2x4`` / ``fitq2_native_s8_shared``) and through the
    fused decode with hoisted lane constants."""
    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import fitq2_low_decode, fitq2_low_lane_consts
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_codes_to_half2x4,
        fitq2_load_lane_codes_shared,
        fitq2_native_s8_shared,
    )

    code = f"fitq_{name}"
    width = lowref.CODES[name].words
    gen = torch.Generator().manual_seed(1052 + width)
    tiles = torch.cat([lowref.edge_tiles(name), lowref.random_tiles(gen, 56, name)])
    count = int(tiles.shape[0])
    frags = lowref.lane_fragments(lowref.decode_codes(tiles, name), name)
    device = torch.device("cuda", torch.cuda.current_device())
    words = tiles.to(torch.int64).to(torch.int32).reshape(-1).to(device)  # wraps to the U32 bit pattern
    n_out = 4 if target.startswith("f16") else 2
    out = torch.zeros(count * 32 * n_out, dtype=torch.int32, device=device)

    @cute.kernel
    def _decode(w_t: cute.Tensor, o_t: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout(16), byte_alignment=16)
        first = tile * Int32(width)
        if lane < Int32(width):
            buf[lane] = w_t[first + lane]
        cute.arch.sync_threads()
        tb = shared_ptr_to_u32(buf.iterator)
        if cutlass.const_expr(target == "codes"):
            regs = fitq2_load_lane_codes_shared(tb, lane, code)
        elif cutlass.const_expr(target == "f16"):
            r0, r1 = fitq2_load_lane_codes_shared(tb, lane, code)
            regs = fitq2_codes_to_half2x4(r0, r1, code)
        elif cutlass.const_expr(target == "s8"):
            regs = fitq2_native_s8_shared(tb, lane, code)
        else:
            consts = fitq2_low_lane_consts(lane, code)
            regs = fitq2_low_decode(tb, lane, consts, code, target.removesuffix("_fused"))
        for i in cutlass.range_constexpr(len(regs)):
            o_t[(tile * Int32(32) + lane) * Int32(len(regs)) + Int32(i)] = Int32(regs[i])

    @cute.jit
    def _launch(w_t: cute.Tensor, o_t: cute.Tensor, stream):
        _decode(w_t, o_t).launch(grid=(count, 1, 1), block=(32, 1, 1), stream=stream)

    _launch(from_dlpack(words), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize(device)
    got = (out.cpu().to(torch.int64) & 0xFFFFFFFF).reshape(count, 32, n_out)
    want = frags["f16" if target.startswith("f16") else ("codes" if target == "codes" else "s8")]
    assert torch.equal(got, want.reshape(count, 32, n_out)), f"{name} {target}"
