"""The scale divisions of the routed INT8 FITQ 2.0 decode on the GPU, bit for bit against ``div.rn.f32``."""
from __future__ import annotations

import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import from_dlpack
import numpy as np
import pytest
import torch

from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")


def test_a8_decode_quant_div127_exact():
    """Review #3839: device exactness proof for BOTH ``a8_inv127`` and ``_a8r_div_by_127`` vs hardware
    ``div.rn.f32`` on SM120 and SM121 over every reachable ``amax`` (all 31,744 finite non-negative FP16 values,
    ``0.0``, ``A8D_AMAX_FLOOR`` (``1e-8``), sub-floor floats, ``+inf``, ``NaN``, ``2^-100``/``2^+100`` scaling
    thresholds, ``FLT_MAX``) plus an exhaustive on-device sweep of 8 full FP32 binades (all 2^23 mantissas each,
    including all 2^23 - 1 positive subnormals for ``a8_inv127``)."""
    from b12x._lib.intrinsics import atomic_add_global_i32, get_ptr_as_int64, u32_as_f32
    from b12x.gemm.trellis_linear._fitq_a8 import _fmax_f32
    from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_AMAX_FLOOR, _div_rn_f32, _f32_bits
    from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import _a8r_div_by_127
    from b12x.moe._shared.kernels.w4a16.ws_a8 import a8_inv127

    @cute.kernel
    def vec_probe_k(amax_in: cute.Tensor, out: cute.Tensor, n: Int32, apply_floor: Int32):
        i = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(cute.arch.thread_idx()[0])
        if i < n:
            a = amax_in[i]
            if apply_floor != Int32(0):
                a = _fmax_f32(a, Float32(A8D_AMAX_FLOOR))
            out[i * Int32(4)] = a8_inv127(a)
            out[i * Int32(4) + Int32(1)] = _a8r_div_by_127(a)
            out[i * Int32(4) + Int32(2)] = _div_rn_f32(Float32(127.0), a)
            out[i * Int32(4) + Int32(3)] = _div_rn_f32(a, Float32(127.0))

    @cute.jit
    def vec_probe(amax_in: cute.Tensor, out: cute.Tensor, n: Int32, apply_floor: Int32, stream):
        vec_probe_k(amax_in, out, n, apply_floor).launch(
            grid=((n + Int32(255)) // Int32(256), 1, 1), block=(256, 1, 1), stream=stream,
        )

    @cute.kernel
    def binade_probe_k(exp_bits: Int32, check_div: Int32, bad: cute.Tensor):
        idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(cute.arch.thread_idx()[0])
        if exp_bits != Int32(0) or idx != Int32(0):
            x = u32_as_f32(Uint32(exp_bits | idx))
            if _f32_bits(a8_inv127(x)) != _f32_bits(_div_rn_f32(Float32(127.0), x)):
                atomic_add_global_i32(get_ptr_as_int64(bad, Int64(0)), Int32(1))
            if check_div != Int32(0):
                if _f32_bits(_a8r_div_by_127(x)) != _f32_bits(_div_rn_f32(x, Float32(127.0))):
                    atomic_add_global_i32(get_ptr_as_int64(bad, Int64(1)), Int32(1))

    @cute.jit
    def binade_probe(exp_bits: Int32, check_div: Int32, bad: cute.Tensor, stream):
        binade_probe_k(exp_bits, check_div, bad).launch(grid=(32768, 1, 1), block=(256, 1, 1), stream=stream)

    # Build exhaustive reachable FP16 + boundary FP32 vector.
    fp16_all = np.arange(0x7C00, dtype=np.uint16).view(np.float16).astype(np.float32)  # 31,744 finite non-neg FP16
    fp16_nan = np.uint16(0x7E00).view(np.float16).astype(np.float32).view(np.uint32)
    nans_u32 = np.array([0x7FC00000, 0x7FC12345, 0x7FA00001, int(fp16_nan)], dtype=np.uint32)
    floor_bits = int(np.float32(A8D_AMAX_FLOOR).view(np.uint32))
    boundary_u32 = np.array(
        [
            0x00000001, 0x00400000, 0x007FFFFF, 0x00800000,        # FP32 subnormals + FLT_MIN
            floor_bits - 1, floor_bits, floor_bits + 1,            # A8D_AMAX_FLOOR neighbours
            (27 << 23) - 1, (27 << 23), (27 << 23) + 1,            # a8_inv127 lo scaling threshold (2^-100)
            (227 << 23) - 1, (227 << 23), (227 << 23) + 1,         # a8_inv127 hi scaling threshold (2^+100)
            0x42FE0000, 0x43000000, 0x7F7FFFFF, 0x7F800000,        # 127.0, 128.0, FLT_MAX, +inf
        ],
        dtype=np.uint32,
    )
    rng = np.random.default_rng(3839)
    mid_fp32 = np.exp(rng.uniform(np.log(1e-8), np.log(1e30), size=4096)).astype(np.float32)
    floored_in = np.concatenate([fp16_all, boundary_u32.view(np.float32), mid_fp32, nans_u32.view(np.float32)])
    direct_pos = np.concatenate([fp16_all[1:], boundary_u32[4:].view(np.float32), mid_fp32])  # all >= 1e-8 (or +inf)
    direct_in = np.concatenate([direct_pos, np.array([0.0], dtype=np.float32), nans_u32.view(np.float32)])

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    max_n = max(floored_in.size, direct_in.size)
    amax_t = torch.zeros(max_n, dtype=torch.float32, device="cuda")
    out_t = torch.empty(max_n * 4, dtype=torch.float32, device="cuda")
    compiled_vec = cute.compile(vec_probe, from_dlpack(amax_t), from_dlpack(out_t), Int32(max_n), Int32(1), stream)

    # 1. Quantizer path (after _fmax_f32(amax, A8D_AMAX_FLOOR)): exact uint32 equality on every entry.
    amax_t[:floored_in.size].copy_(torch.from_numpy(floored_in.view(np.int32).copy()).view(torch.float32))
    compiled_vec(from_dlpack(amax_t), from_dlpack(out_t), Int32(floored_in.size), Int32(1), stream)
    torch.cuda.synchronize()
    got = out_t[:floored_in.size * 4].cpu().view(torch.int32).reshape(-1, 4)
    assert torch.equal(got[:, 0], got[:, 2]), f"floored a8_inv127 mismatches: {int((got[:, 0] != got[:, 2]).sum())}"
    assert torch.equal(got[:, 1], got[:, 3]), f"floored _a8r_div_by_127 mismatches: {int((got[:, 1] != got[:, 3]).sum())}"

    # 2. Direct unfloored path: positive FP16 + normal FP32 + +inf are bitwise identical; 0.0 and NaN follow contract.
    n_pos = direct_pos.size
    amax_t[:direct_in.size].copy_(torch.from_numpy(direct_in.view(np.int32).copy()).view(torch.float32))
    compiled_vec(from_dlpack(amax_t), from_dlpack(out_t), Int32(direct_in.size), Int32(0), stream)
    torch.cuda.synchronize()
    got_d_f32 = out_t[:direct_in.size * 4].cpu().reshape(-1, 4)
    got_d = got_d_f32.view(torch.int32)
    assert torch.equal(got_d[:n_pos, 0], got_d[:n_pos, 2]), (
        f"direct a8_inv127 mismatches: {int((got_d[:n_pos, 0] != got_d[:n_pos, 2]).sum())}"
    )
    assert torch.equal(got_d[:n_pos, 1], got_d[:n_pos, 3]), (
        f"direct _a8r_div_by_127 mismatches: {int((got_d[:n_pos, 1] != got_d[:n_pos, 3]).sum())}"
    )
    # +0.0: a8_inv127(0) == 0.0 by contract; _a8r_div_by_127(0) == div.rn(0, 127) == 0.0.
    assert int(got_d[n_pos, 0]) == 0 and int(got_d[n_pos, 1]) == int(got_d[n_pos, 3]) == 0
    # NaN: a8_inv127(NaN) == 0.0 by selp contract; _a8r_div_by_127(NaN) preserves NaN bits and matches div.rn NaN.
    nan_rows = got_d[n_pos + 1:]
    nan_f32 = got_d_f32[n_pos + 1:]
    assert (nan_rows[:, 0] == 0).all()
    assert torch.isnan(nan_f32[:, 1]).all() and torch.isnan(nan_f32[:, 3]).all()
    assert np.array_equal(nan_rows[:, 1].numpy().view(np.uint32), nans_u32)

    # 3. Exhaustive full-binade on-device sweep (8 full binades = 67,108,863 FP32 values, all 2^23 mantissas).
    bad = torch.zeros(2, dtype=torch.int32, device="cuda")
    compiled_binade = cute.compile(binade_probe, Int32(0), Int32(0), from_dlpack(bad), stream)
    for exp, check_div in ((0, 0), (26, 1), (27, 1), (100, 1), (127, 1), (134, 1), (227, 1), (254, 1)):
        bad.zero_()
        compiled_binade(Int32(exp << 23), Int32(check_div), from_dlpack(bad), stream)
        torch.cuda.synchronize()
        inv_bad, div_bad = int(bad[0].item()), int(bad[1].item())
        assert (inv_bad, div_bad) == (0, 0), f"exp={exp}: a8_inv127 bad={inv_bad}, _a8r_div_by_127 bad={div_bad}"
