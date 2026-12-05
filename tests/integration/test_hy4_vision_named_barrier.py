"""Regression tests for unaligned named barriers in Hy4DynamicVisionAttention.

In PTX ISA, ``bar.sync id, count`` (emitted by ``cute.arch.barrier``) and
``bar.arrive id, count`` (emitted by ``cute.arch.barrier_arrive(..., aligned=True)``)
are implicitly ``.aligned`` and require every participating thread to reach the
identical textual instruction. ``Hy4DynamicVisionAttention`` synchronizes
warp-specialized producer (warp 8) and compute (warps 0..7) branches on
``NamedBarrierFwd.PFull`` (id=2, count=288), ping-pongs WG0 (warps 0..3) and
WG1 (warps 4..7) via ``_BAR_WG0``/``_BAR_WG1`` (ids=5/6, count=256), and syncs
compute warps on ``NamedBarrierFwd.Epilogue`` (id=1, count=256). All of these
must emit unaligned ``barrier.sync`` / ``barrier.arrive``; otherwise
``compute-sanitizer --tool synccheck`` aborts on SM121 with divergent-thread
barrier errors and ``cudaErrorLaunchFailure``.
"""

from __future__ import annotations

import ast
import pathlib
import re

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_ptr

from b12x.integration.cuteafd import _hy4_vision_kernels as hy4_vision
from b12x.integration.cuteafd._hy4_vision_kernels import Hy4DynamicVisionAttention
from b12x.integration.cuteafd.vision_dynamic_attention import (
    compile_dynamic_vision_attention_aot,
)
from tests._reference.helpers import require_b12x


def test_hy4_vision_kernels_use_unaligned_named_barriers():
    src = pathlib.Path(hy4_vision.__file__).read_text()
    assert "cute.arch.barrier(" not in src, (
        "Hy4DynamicVisionAttention must use sync_named_barrier (unaligned "
        "barrier.cta.sync) rather than aligned cute.arch.barrier inside warp-role branches"
    )
    assert src.count("sync_named_barrier(") >= 6

    tree = ast.parse(src, str(hy4_vision.__file__))
    arrive_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "cute.arch.barrier_arrive":
            aligned_kw = [kw for kw in node.keywords if kw.arg == "aligned"]
            assert aligned_kw and isinstance(aligned_kw[0].value, ast.Constant) and aligned_kw[0].value.value is False, (
                f"cute.arch.barrier_arrive at line {node.lineno} must explicitly pass aligned=False"
            )
            arrive_calls.append(node.lineno)
    assert len(arrive_calls) >= 5


@pytest.mark.parametrize("arch", (120, 121))
def test_hy4_dynamic_vision_attention_ptx_uses_unaligned_named_barriers(
    tmp_path, monkeypatch, arch
):
    monkeypatch.chdir(tmp_path)

    launch = Hy4DynamicVisionAttention()
    pointers = [
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        for _ in range(4)
    ]
    pointers += [make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4)]
    pointers += [make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)]

    cute.compile(
        launch,
        *pointers,
        cutlass.Int32(1024),
        cutlass.Float32(1.0),
        cutlass.Int32(0),
        cuda.CUstream(0),
        options=f"--keep-ptx --dump-dir={tmp_path} --gpu-arch=sm_{arch}a",
    )
    ptx_files = sorted(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected --keep-ptx to write PTX"
    ptx = "\n".join(p.read_text() for p in ptx_files)

    # Epilogue (id=1, count=256), PFull (id=2, count=288), and WG0/WG1 ping-pong (ids=5/6, count=256)
    # must all emit unaligned barrier.sync / barrier.arrive instructions.
    assert len(re.findall(r"\bbarrier\.sync\s+1,\s*256;", ptx)) >= 2
    assert len(re.findall(r"\bbarrier\.sync\s+2,\s*288;", ptx)) >= 2
    assert len(re.findall(r"\bbarrier\.sync\s+5,\s*256;", ptx)) >= 4
    assert len(re.findall(r"\bbarrier\.sync\s+6,\s*256;", ptx)) >= 4
    assert len(re.findall(r"\bbarrier\.arrive\s+5,\s*256;", ptx)) >= 3
    assert len(re.findall(r"\bbarrier\.arrive\s+6,\s*256;", ptx)) >= 4

    assert not re.search(r"\bbar\.sync\s+[1256],\s*(?:256|288);", ptx)
    assert not re.search(r"\bbar\.arrive\s+[1256],\s*(?:256|288);", ptx)
    assert not re.search(r"\bbarrier\.sync\.aligned\s+[1256],\s*(?:256|288);", ptx)
    assert not re.search(r"\bbarrier\.arrive\.aligned\s+[1256],\s*(?:256|288);", ptx)


def test_hy4_dynamic_vision_attention_gpu_oracle():
    dev = require_b12x()
    props = torch.cuda.get_device_properties(dev)
    heads, dim, segments = 16, 72, 8
    scale = dim**-0.5
    l2_bytes = props.L2_cache_size

    prog = compile_dynamic_vision_attention_aot(heads=heads, dim=dim, segments=segments)

    # Cover single-block (n_block_max==1), 2-block peeled path (n_block_max==2),
    # and steady-state ping-pong loop (n_block_max>=3) on one compiled callable.
    cases = (
        (101, [64, 128, 96]),
        (102, [192, 256, 144]),
        (103, [384, 576, 128, 196, 64, 512]),
    )
    for seed, seg_lens in cases:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        rows = sum(seg_lens)
        q = (torch.randn(rows, heads, dim, generator=gen) * 0.3).to(
            dtype=torch.bfloat16, device=dev
        ).contiguous()
        k = (torch.randn(rows, heads, dim, generator=gen) * 0.3).to(
            dtype=torch.bfloat16, device=dev
        ).contiguous()
        v = (torch.randn(rows, heads, dim, generator=gen) * 0.3).to(
            dtype=torch.bfloat16, device=dev
        ).contiguous()
        out = torch.full_like(q, float("nan"))
        lse = torch.full((heads, rows), float("nan"), dtype=torch.float32, device=dev)
        cum = [0]
        for s in seg_lens:
            cum.append(cum[-1] + s)
        while len(cum) < segments + 1:
            cum.append(cum[-1])
        lengths = torch.tensor(cum, dtype=torch.int32, device=dev)

        prog.launch(q, k, v, out, lse, lengths, scalars=(rows, scale, l2_bytes))
        torch.cuda.synchronize()

        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()
        assert out.abs().max().item() > 0

        ref = torch.empty(rows, heads, dim, dtype=torch.float32, device=dev)
        off = 0
        for s in seg_lens:
            qs = q[off : off + s].float().transpose(0, 1)
            ks = k[off : off + s].float().transpose(0, 1)
            vs = v[off : off + s].float().transpose(0, 1)
            scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale
            probs = torch.softmax(scores, dim=-1)
            ref[off : off + s] = torch.matmul(probs, vs).transpose(0, 1)
            off += s
        assert (out.float() - ref).abs().max().item() <= 0.02
