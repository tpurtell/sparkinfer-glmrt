"""CPU contract tests for ERNIE 5.5 mHC AOT option validation and vectorized post alignment."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.compile_plan import compile_only_launches
from b12x.integration.cuteafd import ernie55_mhc
from b12x.norm.mhc import _kernels as mhc_kernels


def _aligned_view(n_bytes: int, alignment: int, offset_bytes: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    assert n_bytes % elem_bytes == 0
    if offset_bytes % elem_bytes == 0:
        raw = torch.empty(n_bytes + alignment + offset_bytes, dtype=torch.uint8)
        base = (-raw.data_ptr()) % alignment + offset_bytes
        return raw[base : base + n_bytes].view(dtype).view(*shape)
    buf = bytearray(n_bytes + alignment + offset_bytes)
    base_ptr = torch.frombuffer(buf, dtype=torch.uint8).data_ptr()
    base = (-base_ptr) % alignment + offset_bytes
    return torch.frombuffer(memoryview(buf)[base : base + n_bytes], dtype=dtype).view(*shape)


def test_ernie55_mhc_head_aot_rejects_unsupported_mode_options(monkeypatch) -> None:
    captured: list[tuple[object, dict]] = []

    def fake_compile(kernel, **kwargs):
        captured.append((kernel, kwargs))
        return kernel, kwargs

    monkeypatch.setattr(ernie55_mhc, "compile_program", fake_compile)

    # Default mode='split' accepts default args and split-mode knobs.
    default_kernel, default_kw = ernie55_mhc.compile_ernie55_mhc_head_aot()
    assert isinstance(default_kernel, ernie55_mhc._HeadSplit)
    assert default_kw["key"] == (4096, 1.0e-6, "ernie_head_final_v3", "split", 256, 2, True, True, True, ())

    split_kernel, split_kw = ernie55_mhc.compile_ernie55_mhc_head_aot(
        mode="split", finalize_threads=256, chunk_rows=1024,
    )
    assert isinstance(split_kernel, ernie55_mhc._HeadSplit)
    assert split_kernel.finish.threads == 256
    assert split_kernel.chunk_rows == 1024
    assert split_kw["key"][-1] == (("chunk_rows", 1024), ("finalize_threads", 256))

    # Single-mode options must fail closed when mode='split' (explicit or default).
    for bad_opts in (
        {"threads": 128},
        {"threads": 256},
        {"vec_elems": 2},
        {"cache_r": False},
        {"coalesced_fn": True},
        {"mode": "split", "threads": 128},
        {"mode": "split", "unknown_flag": 1},
    ):
        with pytest.raises(ValueError, match="Unsupported options for mode='split'"):
            ernie55_mhc.compile_ernie55_mhc_head_aot(**bad_opts)

    # Valid mode='single' options succeed and construct MhcHeadKernel directly.
    single_kernel, single_kw = ernie55_mhc.compile_ernie55_mhc_head_aot(
        mode="single", threads=128, vec_elems=4, use_pdl=True, cache_r=False, coalesced_fn=False,
    )
    assert isinstance(single_kernel, ernie55_mhc.MhcHeadKernel)
    assert (single_kernel.threads, single_kernel.vec_elems) == (128, 4)
    assert (single_kernel.use_pdl, single_kernel.cache_r, single_kernel.coalesced_fn) == (True, False, False)
    assert single_kw["key"] == (4096, 1.0e-6, "ernie_head_final_v3", "single", 128, 4, True, False, False, ())

    # Split-mode or unknown options must fail closed when mode='single'.
    for bad_opts in (
        {"mode": "single", "chunk_rows": 1024},
        {"mode": "single", "large_chunk_rows": 512},
        {"mode": "single", "max_m_tiles": 8},
        {"mode": "single", "unknown_flag": 1},
    ):
        with pytest.raises(ValueError, match="Unsupported options for mode='single'"):
            ernie55_mhc.compile_ernie55_mhc_head_aot(**bad_opts)

    with pytest.raises(ValueError, match="Unknown head mode"):
        ernie55_mhc.compile_ernie55_mhc_head_aot(mode="invalid")

    # Split mode must fail closed when use_pdl=True and wait_pdl=False.
    with pytest.raises(ValueError, match="use_pdl=True requires wait_pdl=True"):
        ernie55_mhc.compile_ernie55_mhc_head_aot(wait_pdl=False)
    with pytest.raises(ValueError, match="use_pdl=True requires wait_pdl=True"):
        ernie55_mhc.compile_ernie55_mhc_head_aot(mode="split", use_pdl=True, wait_pdl=False)
    nopdl_kernel, _ = ernie55_mhc.compile_ernie55_mhc_head_aot(mode="split", use_pdl=False, wait_pdl=False)
    assert isinstance(nopdl_kernel, ernie55_mhc._HeadSplit)
    assert (nopdl_kernel.partial.use_pdl, nopdl_kernel.partial.wait_pdl) == (False, False)


def test_mhc_post_vector_launch_alignment_validation(monkeypatch) -> None:
    tokens, hidden = 2, 4096
    x_ok = _aligned_view(tokens * hidden * 2, 16, 0, (tokens, hidden), torch.bfloat16)
    r_ok = _aligned_view(tokens * 4 * hidden * 2, 16, 0, (tokens, 4, hidden), torch.bfloat16)
    out_ok = _aligned_view(tokens * 4 * hidden * 2, 16, 0, (tokens, 4, hidden), torch.bfloat16)
    # 4-byte aligned only (ptr % 16 == 4) confirms FP32 scalar mixing tensors do not require 16B alignment.
    pp_4b = _aligned_view(tokens * 4 * 4, 16, 4, (tokens, 4), torch.float32)
    pc_4b = _aligned_view(tokens * 4 * 4 * 4, 16, 4, (tokens, 4, 4), torch.float32)

    # Misaligned BF16 views (e.g. 1-element storage offset -> ptr % 16 == 2) fail closed before CUDA stream calls.
    for bad_name, offset in (("x", 2), ("x", 4), ("x", 8), ("residual", 2), ("out", 2)):
        kw = dict(x=x_ok, residual=r_ok, prev_post=pp_4b, prev_comb=pc_4b, out=out_ok)
        shape = kw[bad_name].shape
        kw[bad_name] = _aligned_view(kw[bad_name].numel() * 2, 16, offset, shape, torch.bfloat16)
        assert kw[bad_name].is_contiguous() and kw[bad_name].data_ptr() % 16 != 0
        with pytest.raises(ValueError, match=rf"{bad_name} data pointer must be 16-byte aligned"):
            mhc_kernels._run_mhc_post_launch(**kw)

    # Misaligned FP32 scalar views (ptr % 4 == 2) fail closed cleanly.
    for bad_name in ("prev_post", "prev_comb"):
        kw = dict(x=x_ok, residual=r_ok, prev_post=pp_4b, prev_comb=pc_4b, out=out_ok)
        shape = kw[bad_name].shape
        kw[bad_name] = _aligned_view(kw[bad_name].numel() * 4, 16, 2, shape, torch.float32)
        assert kw[bad_name].is_contiguous() and kw[bad_name].data_ptr() % 4 != 0
        with pytest.raises(ValueError, match=rf"{bad_name} data pointer must be 4-byte aligned"):
            mhc_kernels._run_mhc_post_launch(**kw)

    # Non-contiguous view fails closed cleanly.
    non_contig_x = torch.empty((tokens * 2, hidden), dtype=torch.bfloat16)[::2]
    assert not non_contig_x.is_contiguous()
    with pytest.raises(ValueError, match="x must be contiguous"):
        mhc_kernels._run_mhc_post_launch(
            x=non_contig_x, residual=r_ok,
            prev_post=pp_4b, prev_comb=pc_4b, out=out_ok,
        )

    # Aligned tensors pass validation into prepared execution.
    calls: list[tuple] = []
    monkeypatch.setattr(mhc_kernels, "_to_kernel_tensor", lambda tensor, dtype, **_kw: (tensor.shape, dtype))
    monkeypatch.setattr(mhc_kernels, "current_cuda_stream", lambda: "fake-stream")
    monkeypatch.setattr(mhc_kernels, "run_compiled", lambda prepared, args: calls.append((prepared, args)) or "launched")
    res = mhc_kernels._run_mhc_post_launch(
        x=x_ok, residual=r_ok, prev_post=pp_4b, prev_comb=pc_4b, out=out_ok, _prepared="prog",
    )
    assert res == "launched" and len(calls) == 1


def test_mhc_post_vector_launch_faketensor_compile_skips_alignment(monkeypatch) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    tokens, hidden = 2, 4096
    monkeypatch.setattr(mhc_kernels, "current_cuda_stream", lambda: "fake-stream")
    monkeypatch.setattr(mhc_kernels, "b12x_launch", lambda *args, **kwargs: "compiled")
    with FakeTensorMode(), compile_only_launches():
        fx = torch.empty((tokens, hidden), dtype=torch.bfloat16)
        fr = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16)
        fpp = torch.empty((tokens, 4), dtype=torch.float32)
        fpc = torch.empty((tokens, 4, 4), dtype=torch.float32)
        fout = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16)
        assert mhc_kernels._run_mhc_post_launch(
            x=fx, residual=fr, prev_post=fpp, prev_comb=fpc, out=fout,
        ) == "compiled"
