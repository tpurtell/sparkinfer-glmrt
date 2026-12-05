"""Regression tests for unaligned named barriers in MoEDynamicKernelBackend.

In CUTLASS 4.8.1, ``pipeline.NamedBarrier.wait_unaligned()`` (and
``arrive_and_wait()``) delegate to ``cute.arch.barrier(...)``, which lowers to
``nvvm.barrier`` (PTX ``bar.sync``, implicitly ``.aligned``). Pairing an
aligned ``bar.sync`` on one warp role with an unaligned ``barrier.arrive`` on
another warp role at a distinct PC violates the PTX ISA ``.aligned`` contract.

``MoEDynamicKernelBackend`` uses split-PC producer/consumer handoffs on:
- ``pass_gate_barrier`` (id=2) and ``pass_final_barrier`` (id=3)
- ``w4a8_ready_barrier_{0,1}`` (ids=7, 8) and ``w4a8_done_barrier_{0,1}``
  (ids=9, 10) when ``w4a8_named_pipeline=True``.

All waits on those barriers must use ``sync_named_barrier``
(``nvvm.barrier_cta_sync(..., aligned=False)`` -> PTX ``barrier.sync``).
"""

from __future__ import annotations

import pathlib
import re

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_ptr

from b12x.moe._shared.kernels import dynamic as dynamic_mod
from b12x.moe._shared.kernels.dynamic import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.reference import compare_to_reference
from b12x.moe.fused_moe._impl import _DynamicMoELaunch, _DynamicMoEW4A8Launch
from tests._reference.helpers import require_b12x


def test_dynamic_moe_uses_unaligned_named_barriers():
    src = pathlib.Path(dynamic_mod.__file__).read_text()
    assert ".wait_unaligned(" not in src, (
        "MoEDynamicKernelBackend must not call CUTLASS NamedBarrier.wait_unaligned(), "
        "which emits aligned bar.sync; use sync_named_barrier instead"
    )
    for attr in (
        "w4a8_ready_barrier_0",
        "w4a8_ready_barrier_1",
        "w4a8_done_barrier_0",
        "w4a8_done_barrier_1",
    ):
        assert f"{attr}.arrive_and_wait(" not in src, (
            f"{attr} pairs with arrive_unaligned across warp roles and must use sync_named_barrier"
        )
    assert src.count("sync_named_barrier(") >= 7


@pytest.mark.parametrize("arch", (120, 121))
@pytest.mark.parametrize(
    ("case_id", "recipe", "tile_m", "w4a8_repacked"),
    [
        ("nvfp4_m128", "nvfp4", 128, False),
        ("w4a8_mx_m128", "w4a8_mx", 128, False),
        ("w4a8_nvfp4_m32", "w4a8_nvfp4", 32, False),
        ("w4a8_mx_rep_m32", "w4a8_mx", 32, True),
    ],
)
def test_dynamic_moe_ptx_uses_unaligned_split_pc_barriers(
    tmp_path, monkeypatch, arch, case_id, recipe, tile_m, w4a8_repacked
):
    del case_id
    monkeypatch.chdir(tmp_path)

    E, K, n, top_k = 8, 512, 512, 2
    w1_n = 2 * n
    is_w4a8 = recipe.startswith("w4a8")
    kernel = MoEDynamicKernelBackend(
        16,
        (tile_m, 128),
        activation="silu",
        quant_recipe=recipe,
        w4a8_repacked=w4a8_repacked,
    )
    threads = kernel.threads_per_cta
    stage_threads = (kernel.num_mma_warps + 1) * 32

    weight_dtype = cutlass.Float4E2M1FN
    sf_dtype = cutlass.Float8E4M3FN
    b_w13_fake = make_fake_compact_tensor(
        weight_dtype, (w1_n, K, E), stride_order=(1, 0, 2), assumed_align=16
    )
    b_down_fake = make_fake_compact_tensor(
        weight_dtype, (K, n, E), stride_order=(1, 0, 2), assumed_align=16
    )
    fu8 = lambda: make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    fi32 = lambda: make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    fu32 = lambda: make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16)
    fsf = lambda: make_ptr(sf_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    ti32 = lambda s: make_fake_compact_tensor(cutlass.Int32, s, assumed_align=4)
    tf32 = lambda s: make_fake_compact_tensor(cutlass.Float32, s, assumed_align=16)

    opts = f"--keep-ptx --dump-dir={tmp_path} --gpu-arch=sm_{arch}a --opt-level=2"
    if is_w4a8:
        launch = _DynamicMoEW4A8Launch(kernel, k=K, n=n, w1_n=w1_n, num_topk=top_k)
        cute.compile(
            launch,
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            fi32(),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(weight_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
            fsf(),
            fu8(),
            fu8(),
            fu32(),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            b_w13_fake,
            fsf(),
            b_down_fake,
            fsf(),
            fu8(),
            fu8(),
            fu8(),
            fu8(),
            fu32(),
            fu32(),
            fu32(),
            fu32(),
            ti32((E,)),
            ti32((E,)),
            ti32((E + 1,)),
            tf32((E,)),
            tf32((E,)),
            tf32((E,)),
            tf32((E,)),
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            fi32(),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            cuda.CUstream(0),
            options=opts,
        )
    else:
        launch = _DynamicMoELaunch(kernel, k=K, n=n, w1_n=w1_n, num_topk=top_k)
        cute.compile(
            launch,
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            fi32(),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(weight_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
            fsf(),
            fu8(),
            fu8(),
            fu32(),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            ti32((1,)),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            fi32(),
            b_w13_fake,
            fsf(),
            fsf(),
            b_down_fake,
            fsf(),
            ti32((E,)),
            ti32((E,)),
            ti32((E + 1,)),
            tf32((E,)),
            tf32((E,)),
            tf32((E,)),
            tf32((E,)),
            make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
            fi32(),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            cuda.CUstream(0),
            options=opts,
        )

    ptx_files = sorted(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected --keep-ptx to write PTX"
    ptx = "\n".join(p.read_text() for p in ptx_files)

    # pass_final_barrier (id=3) is always paired with arrive_unaligned -> must be unaligned barrier.sync.
    assert len(re.findall(rf"\bbarrier\.sync\s+3,\s*{threads};", ptx)) >= 1
    assert len(re.findall(rf"\bbarrier\.arrive\s+3,\s*{threads};", ptx)) >= 1
    assert not re.search(rf"\bbar\.(?:sync|arrive)\s+[23],\s*{threads};", ptx)
    assert not re.search(rf"\bbarrier\.(?:sync|arrive)\.aligned\s+[23],\s*{threads};", ptx)

    # pass_gate_barrier (id=2) waits in non-w4a8 and in w4a8_nvfp4 small-M.
    if (not is_w4a8) or (recipe == "w4a8_nvfp4" and tile_m <= 32):
        assert len(re.findall(rf"\bbarrier\.sync\s+2,\s*{threads};", ptx)) >= 1
        assert len(re.findall(rf"\bbarrier\.arrive\s+2,\s*{threads};", ptx)) >= 1

    # w4a8_named_pipeline (ids 7..10) pairs arrive_unaligned + sync_named_barrier.
    if kernel.w4a8_named_pipeline:
        for bar_id in (7, 8, 9, 10):
            assert len(re.findall(rf"\bbarrier\.sync\s+{bar_id},\s*{stage_threads};", ptx)) >= 1
            assert len(re.findall(rf"\bbarrier\.arrive\s+{bar_id},\s*{stage_threads};", ptx)) >= 1
            assert not re.search(rf"\bbar\.(?:sync|arrive)\s+{bar_id},\s*{stage_threads};", ptx)
            assert not re.search(
                rf"\bbarrier\.(?:sync|arrive)\.aligned\s+{bar_id},\s*{stage_threads};", ptx
            )


def test_dynamic_moe_named_barrier_gpu_oracle():
    require_b12x()
    from tests.moe.test_dynamic_w4a8_trellis import _run_trellis_dynamic
    from tests.moe.test_nvfp4_phase_kernels import _build_domain
    from tests.moe.test_nvfp4_split_backend import (
        _compile_launch,
        _make_launcher,
        _split_workspace,
    )
    from tests.moe.test_w4a8_dynamic_kernel import _run_w4a8_dynamic

    # 1. NVFP4 monolithic dynamic MoE (pass_gate_barrier + pass_final_barrier)
    domain = _build_domain(E=4, m=64, K=512, n=128, top_k=1, seed=29402)
    ws = _split_workspace(domain)
    compiled = _compile_launch(domain, materialize=False, spec_name="test.dyn_bar.nvfp4")
    _make_launcher(compiled, domain, ws)()
    torch.cuda.synchronize()
    out_nv = ws["scatter_output"]
    assert torch.isfinite(out_nv).all() and int(torch.count_nonzero(out_nv).item()) > 0
    assert compare_to_reference(out_nv.float(), domain["oracle"]).cos > 0.999

    # 2. W4A8 MX M=128 (pass_final_barrier) & W4A8 NVFP4 M=32 (pass_gate + pass_final)
    for recipe, tile_m, m in (("w4a8_mx", 128, 64), ("w4a8_nvfp4", 32, 32)):
        out, ref = _run_w4a8_dynamic(
            recipe=recipe, activation="silu", E=4, m=m, K=512, n=128, top_k=1, seed=29403, tile_m=tile_m
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all() and int(torch.count_nonzero(out).item()) > 0
        assert compare_to_reference(out.float(), ref).cos > 0.999

    # 3. W4A8 trellis M=16 repacked (w4a8_named_pipeline ids 7..10 + pass_final_barrier)
    out_tr, ref_tr = _run_trellis_dynamic(
        activation="silu", E=4, m=16, K=512, n=128, top_k=1, seed=29404, tile_m=16, split_materialized=False
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_tr).all() and int(torch.count_nonzero(out_tr).item()) > 0
    assert compare_to_reference(out_tr.float(), ref_tr).cos > 0.995
