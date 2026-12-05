"""Regression tests for unaligned named barriers in MoEDynamicKernelBackend.

In CUTLASS 4.8.1, ``pipeline.NamedBarrier.wait_unaligned()`` (and
``arrive_and_wait()``) delegate to ``cute.arch.barrier(...)``, which lowers to
``nvvm.barrier`` (PTX ``bar.sync``, implicitly ``.aligned``). Pairing an
aligned ``bar.sync`` on one warp role with an unaligned ``barrier.arrive`` on
another warp role at a distinct PC violates the PTX ISA ``.aligned`` contract.

``MoEDynamicKernelBackend`` uses split-PC producer/consumer handoffs on:
- ``pass_gate_barrier`` (id=2) and ``pass_final_barrier`` (id=3)
- ``w4a8_ready_barrier_{0,1}`` (ids=7, 8) and ``w4a8_done_barrier_{0,1}``
  (ids=9, 10) when ``w4a8_named_pipeline=True``
- barrier ``id=0`` (unaligned ``barrier.sync 0, threads_per_cta``) in
  ``_run_w4a8_materialized_fc2`` when ``materialize_intermediate=True`` and
  ``not external_materialized_fc2``.

All waits on those barriers must use ``sync_named_barrier``
(``nvvm.barrier_cta_sync(..., aligned=False)`` -> PTX ``barrier.sync``).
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
    assert src.count("sync_named_barrier(") >= 11

    tree = ast.parse(src, str(dynamic_mod.__file__))
    fc2_fn = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_run_w4a8_materialized_fc2"
        ),
        None,
    )
    assert fc2_fn is not None, "could not locate _run_w4a8_materialized_fc2"
    fc2_calls = [ast.unparse(node.func) for node in ast.walk(fc2_fn) if isinstance(node, ast.Call)]
    assert not any("sync_threads" in fn for fn in fc2_calls), (
        "_run_w4a8_materialized_fc2 must not call aligned cute.arch.sync_threads() "
        "across split MMA/DMA warp branches; use sync_named_barrier instead"
    )
    assert sum(1 for fn in fc2_calls if fn == "sync_named_barrier") == 4


@pytest.mark.parametrize("arch", (120, 121))
@pytest.mark.parametrize(
    ("case_id", "recipe", "tile_m", "w4a8_repacked", "materialize_intermediate", "direct_routing"),
    [
        ("nvfp4_m128", "nvfp4", 128, False, False, False),
        ("w4a8_mx_m128", "w4a8_mx", 128, False, False, False),
        ("w4a8_nvfp4_m32", "w4a8_nvfp4", 32, False, False, False),
        ("w4a8_mx_rep_m32", "w4a8_mx", 32, True, False, False),
        ("w4a8_mx_rep_m32_mat", "w4a8_mx", 32, True, True, False),
        ("w4a8_mx_rep_m16_dmat", "w4a8_mx", 16, True, True, True),
    ],
)
def test_dynamic_moe_ptx_uses_unaligned_split_pc_barriers(
    tmp_path,
    monkeypatch,
    arch,
    case_id,
    recipe,
    tile_m,
    w4a8_repacked,
    materialize_intermediate,
    direct_routing,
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
        materialize_intermediate=materialize_intermediate,
        direct_routing=direct_routing,
        share_input_across_experts=materialize_intermediate,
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
    for bar_id in (2, 3):
        assert not re.search(rf"\bbar\.(?:sync|arrive)\s+{bar_id}\b", ptx)
        assert not re.search(rf"\.aligned\s+{bar_id}\b", ptx)

    # pass_gate_barrier (id=2) waits in non-w4a8 and in w4a8_nvfp4 small-M.
    if (not is_w4a8) or (recipe == "w4a8_nvfp4" and tile_m <= 32):
        assert len(re.findall(rf"\bbarrier\.sync\s+2,\s*{threads};", ptx)) >= 1
        assert len(re.findall(rf"\bbarrier\.arrive\s+2,\s*{threads};", ptx)) >= 1

    # w4a8_named_pipeline (ids 7..10) pairs arrive_unaligned + sync_named_barrier.
    if kernel.w4a8_named_pipeline:
        for bar_id in (7, 8, 9, 10):
            assert len(re.findall(rf"\bbarrier\.sync\s+{bar_id},\s*{stage_threads};", ptx)) >= 1
            assert len(re.findall(rf"\bbarrier\.arrive\s+{bar_id},\s*{stage_threads};", ptx)) >= 1
            assert not re.search(rf"\bbar\.(?:sync|arrive)\s+{bar_id}\b", ptx)
            assert not re.search(rf"\.aligned\s+{bar_id}\b", ptx)

    # _run_w4a8_materialized_fc2 synchronizes MMA and DMA branches across distinct PCs on id=0.
    if kernel.materialize_intermediate and not kernel.external_materialized_fc2:
        assert len(re.findall(rf"\bbarrier\.sync\s+0,\s*{threads};", ptx)) >= 4
        assert not re.search(r"\bbar\.(?:sync|arrive)\s+0,", ptx)
        assert not re.search(r"\.aligned\s+0\b", ptx)


def test_dynamic_moe_named_barrier_gpu_oracle():
    require_b12x()
    from b12x.moe._shared.kernels.reference import moe_reference_w4a8_mx
    from b12x.moe.fused_moe import _impl as moe_impl
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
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

    # 4. W4A8 MX M=32 repacked with materialize_intermediate=True (_run_w4a8_materialized_fc2 id=0)
    device = torch.device("cuda", torch.cuda.current_device())
    E, K, n, topk, m = 8, 512, 256, 3, 64
    gen = torch.Generator(device=device).manual_seed(29801)
    integers = lambda lo, hi, shape: torch.randint(lo, hi, shape, dtype=torch.uint8, device=device, generator=gen)
    weight_plan = moe_impl.plan_b12x_fp4_moe_weights(
        quant_modes="w4a8_mx",
        source_format="fp4_e8m0_k32",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=E,
        hidden_size=K,
        intermediate_size=n,
        w13_layout="w13",
    )
    ones = torch.ones(E, dtype=torch.float32, device=device)
    w1_fp4 = integers(0, 256, (E, 2 * n, K // 2))
    w1_bs = integers(120, 130, (E, 2 * n, K // 32))
    w2_fp4 = integers(0, 256, (E, K, n // 2))
    w2_bs = integers(120, 130, (E, K, n // 32))
    # prepare_b12x_fp4_moe_weights repacks fp4_e8m0_k32 tensors in place; pass clones so the
    # Torch oracle receives the original logical layout.
    prepared = moe_impl.prepare_b12x_fp4_moe_weights(
        plan=weight_plan,
        w1_fp4=w1_fp4.clone(),
        w1_blockscale=w1_bs.clone(),
        w1_global_scale=ones,
        a1_gscale=ones[:1],
        w2_fp4=w2_fp4.clone(),
        w2_blockscale=w2_bs.clone(),
        w2_global_scale=ones,
        a2_gscale=ones[:1],
        params_dtype=torch.bfloat16,
    )
    plan = moe_impl.plan_tp_moe_scratch(
        moe_impl.TPMoEScratchCaps(
            max_tokens=m,
            num_topk=topk,
            device=device,
            weight_plan=weight_plan,
            quant_mode="w4a8_mx",
            decode_config=MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=4,
                dynamic_tile_m=32,
                dynamic_route_mode="grouped",
                w4a16_route_mode=None,
                nvfp4_share_input=True,
            ),
            deterministic_output=False,
        )
    )
    scratch = {s.name: torch.zeros(s.shape, dtype=s.dtype, device=s.device) for s in plan.scratch_specs()}
    x = torch.randn(m, K, device=device, generator=gen).bfloat16()
    ids = torch.rand(m, E, device=device, generator=gen).topk(topk, -1).indices.int()
    weights = torch.rand(m, topk, device=device, generator=gen)
    out_mat = torch.zeros(m, K, dtype=torch.bfloat16, device=device)
    binding = plan.bind(
        scratch=scratch,
        a=x,
        experts=prepared,
        topk_weights=weights,
        topk_ids=ids,
        output=out_mat,
        input_scales_static=True,
    )
    moe_impl.b12x_moe_fp4(binding=binding)
    torch.cuda.synchronize()
    assert torch.isfinite(out_mat).all() and int(torch.count_nonzero(out_mat).item()) > 0
    ref_mat = moe_reference_w4a8_mx(
        x.float(),
        w1_fp4,
        w1_bs,
        None,
        ones,
        w2_fp4,
        w2_bs,
        None,
        ones,
        ids,
        weights,
        E,
        K,
        n,
        activation="silu",
        w13_layout="w13",
    )
    assert compare_to_reference(out_mat.float(), ref_mat).cos > 0.999
