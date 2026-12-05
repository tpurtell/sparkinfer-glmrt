"""Regression tests for unaligned named barriers in warp-specialized contiguous attention.

In PTX ISA, ``bar.sync id, count`` (emitted by ``cute.arch.barrier``) is
implicitly ``.aligned`` and requires every participating thread to reach the
same textual instruction. ``ContiguousAttentionForwardKernel`` synchronizes
warp-specialized producer and compute warps across distinct PCs, so it must
emit unaligned ``barrier.sync id, count`` via ``nvvm.barrier_cta_sync(...,
aligned=False)``; otherwise ``compute-sanitizer --tool synccheck`` fails with
divergent-thread barrier errors on SM12x.
"""

import pathlib
import re

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_ptr

from b12x.attention._shared.contiguous import forward as contiguous_forward
from b12x.attention._shared.contiguous.api import _VarlenAttentionForwardLaunch
from b12x.attention._shared.contiguous.named_barrier import (
    NamedBarrierFwd,
    sync_named_barrier,
)


def test_contiguous_forward_uses_unaligned_named_barriers():
    src = pathlib.Path(contiguous_forward.__file__).read_text()
    assert "cute.arch.barrier(" not in src, (
        "ContiguousAttentionForwardKernel must use sync_named_barrier (unaligned "
        "barrier.cta.sync) rather than aligned cute.arch.barrier inside warp-role branches"
    )
    assert src.count("sync_named_barrier(") >= 4
    assert "NamedBarrierFwd.Epilogue" in src
    assert "NamedBarrierFwd.PFull" in src


@pytest.mark.parametrize("arch", (120, 121))
def test_sync_named_barrier_emits_unaligned_ptx(tmp_path, monkeypatch, arch):
    monkeypatch.chdir(tmp_path)

    @cute.kernel
    def split_pc_named_barrier_kernel():
        warp_idx = cute.arch.warp_idx()
        if warp_idx == cutlass.Int32(4):
            sync_named_barrier(
                barrier_id=int(NamedBarrierFwd.PFull),
                number_of_threads=160,
            )
        else:
            sync_named_barrier(
                barrier_id=int(NamedBarrierFwd.PFull),
                number_of_threads=160,
            )

    @cute.jit
    def launch():
        split_pc_named_barrier_kernel().launch(grid=(1, 1, 1), block=(160, 1, 1))

    cute.compile(launch, options=f"--keep-ptx --dump-dir={tmp_path} --gpu-arch=sm_{arch}a")
    ptx_files = sorted(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected --keep-ptx to write PTX"
    ptx = "\n".join(p.read_text() for p in ptx_files)

    unaligned = re.findall(r"\bbarrier\.sync\s+2,\s*160;", ptx)
    assert len(unaligned) == 2, f"expected 2 unaligned barrier.sync 2, 160 ops, got {unaligned}"
    assert not re.search(r"\bbar\.(?:sync|arrive)\s+2\b", ptx)
    assert not re.search(r"\.aligned\s+2\b", ptx)


@pytest.mark.parametrize("arch", (120, 121))
def test_vision_d72_contiguous_forward_ptx_uses_unaligned_named_barriers(tmp_path, monkeypatch, arch):
    monkeypatch.chdir(tmp_path)

    capacity = 16384
    shape = (capacity, 16, 72)

    class _VisionD72Launch:
        def __init__(self):
            self.launch = _VarlenAttentionForwardLaunch(
                q_shape=shape,
                k_shape=shape,
                v_shape=shape,
                cu_seqlens_q_shape=(2,),
                cu_seqlens_k_shape=(2,),
                dtype=torch.bfloat16,
                causal=False,
                window_size_left=-1,
                window_size_right=-1,
                has_attention_sink_bias=False,
                max_seqlen_q=capacity,
                max_seqlen_k=capacity,
                tile_m=128,
                tile_n=64,
            )

        @cute.jit
        def __call__(
            self,
            q_ptr: cute.Pointer,
            k_ptr: cute.Pointer,
            v_ptr: cute.Pointer,
            o_ptr: cute.Pointer,
            lse_ptr: cute.Pointer,
            cu_seqlens_q_ptr: cute.Pointer,
            cu_seqlens_k_ptr: cute.Pointer,
            attention_sink_bias_ptr: cute.Pointer,
            softmax_scale: cutlass.Float32,
            l2_cache_size: cutlass.Int32,
            current_stream: cuda.CUstream,
        ):
            self.launch(
                q_ptr,
                k_ptr,
                v_ptr,
                o_ptr,
                lse_ptr,
                cu_seqlens_q_ptr,
                cu_seqlens_k_ptr,
                attention_sink_bias_ptr,
                softmax_scale,
                l2_cache_size,
                current_stream,
            )

    pointers = [make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16) for _ in range(4)]
    pointers += [make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4)]
    pointers += [make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4) for _ in range(2)]
    pointers += [make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4)]

    cute.compile(
        _VisionD72Launch(),
        *pointers,
        cutlass.Float32(1.0),
        cutlass.Int32(0),
        cuda.CUstream(0),
        options=f"--keep-ptx --dump-dir={tmp_path} --gpu-arch=sm_{arch}a",
    )
    ptx_files = sorted(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected --keep-ptx to write PTX"
    ptx = "\n".join(p.read_text() for p in ptx_files)

    # Epilogue (id=1, count=128) and PFull (id=2, count=160) must be unaligned barrier.sync.
    assert len(re.findall(r"\bbarrier\.sync\s+1,\s*128;", ptx)) >= 2
    assert len(re.findall(r"\bbarrier\.sync\s+2,\s*160;", ptx)) >= 2
    for bar_id in (1, 2):
        assert not re.search(rf"\bbar\.(?:sync|arrive)\s+{bar_id}\b", ptx)
        assert not re.search(rf"\.aligned\s+{bar_id}\b", ptx)
