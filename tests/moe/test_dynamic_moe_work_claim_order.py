"""Regression tests for race-free work-claim ordering in MoEDynamicKernelBackend.

Both CTA-leader work-claim loops in ``MoEDynamicKernelBackend`` publish claimed
work through shared-memory control words (``ctrl``) read by all warps after a
CTA rendezvous:

1. Phase-2 producer claim loop (``pair_head`` -> ``ctrl_base_addr + 28``)
2. Consumer task claim loop (``task_head`` -> ``ctrl_base_addr[0..7]``)

Without an unconditional ``cute.arch.sync_threads()`` before the leader's
publication on every iteration, a fast leader can overwrite ``ctrl`` before a
slow warp finishes reading the prior claim (WAR hazard).  Under scheduling skew
or sanitizer slowdown, slow warps either drop routed work or observe the exit
sentinel early and desynchronize subsequent ``bar.sync 0`` barriers across
warps.

Ordered work claims must be unconditional across every architecture (SM120 and
SM121), quantization recipe (NVFP4, W4A8 MX/NVFP4/trellis, W6A8), and
activation (SiLU, ReLU2, SiTU, SwiGLU-OAI) with no opt-out flag.
"""

from __future__ import annotations

import inspect
import pathlib
import re

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_ptr

from b12x.moe._shared.kernels import dynamic as dynamic_mod
from b12x.moe._shared.kernels import silu as silu_mod
from b12x.moe._shared.kernels.dynamic import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.reference import compare_to_reference
from b12x.moe.fused_moe import _impl as moe_impl
from b12x.moe.fused_moe._impl import (
    _ACTIVATION_KERNEL_SPECS,
    _DynamicMoELaunch,
    _DynamicMoEW4A8Launch,
)
from tests._reference.helpers import require_b12x


def test_ordered_work_claims_is_unconditional_across_sources():
    """No opt-out toggle remains, and both claim loops sync before leader writes."""
    for mod in (dynamic_mod, silu_mod, moe_impl):
        src = pathlib.Path(mod.__file__).read_text()
        assert "ordered_work_claims" not in src, (
            f"{mod.__name__} must not gate or expose an opt-out ordered_work_claims flag"
        )

    sig = inspect.signature(MoEDynamicKernelBackend.__init__)
    assert "ordered_work_claims" not in sig.parameters

    dyn_src = pathlib.Path(dynamic_mod.__file__).read_text()

    # Producer claim loop: sync_threads() must appear unconditionally between
    # `while produce_active > Int32(0):` and the leader's pair_head claim.
    prod_match = re.search(
        r"while produce_active > Int32\(0\):(.*?)if is_cta_leader > Int32\(0\):"
        r".*?_st_shared_i32\(ctrl_base_addr \+ Int32\(28\), batch_base\)",
        dyn_src,
        re.DOTALL,
    )
    assert prod_match is not None, "could not locate Phase-2 producer claim loop"
    assert "cute.arch.sync_threads()" in prod_match.group(1), (
        "Phase-2 producer claim loop must unconditionally call cute.arch.sync_threads() "
        "before the CTA leader writes batch_base to ctrl_base_addr + 28"
    )
    assert "if " not in prod_match.group(1), (
        "Phase-2 producer pre-claim sync_threads() must not be conditionally guarded"
    )

    # Consumer claim loop: sync_threads() must appear unconditionally before
    # the leader clears and writes ctrl[0..7].
    cons_match = re.search(
        r"materialized_slot \+= Int32\(gdim_z\)\n\s+else:(.*?)if is_cta_leader > Int32\(0\):"
        r"\n\s+_st_shared_i32\(ctrl_base_addr \+ Int32\(_CTRL_HAS_WORK \* 4\), Int32\(0\)\)",
        dyn_src,
        re.DOTALL,
    )
    assert cons_match is not None, "could not locate consumer work-claim loop"
    assert "cute.arch.sync_threads()" in cons_match.group(1), (
        "Consumer work-claim loop must unconditionally call cute.arch.sync_threads() "
        "before the CTA leader writes ctrl[0..7]"
    )
    assert "if " not in cons_match.group(1), (
        "Consumer pre-claim sync_threads() must not be conditionally guarded"
    )


@pytest.mark.parametrize("capability", ((12, 0), (12, 1)))
@pytest.mark.parametrize(
    ("quant_mode", "activation", "w4a8_repacked", "trellis_bits"),
    [
        ("nvfp4", "silu", False, 0),
        ("nvfp4", "relu2", False, 0),
        ("nvfp4", "situ", False, 0),
        ("nvfp4", "swigluoai_uninterleave", False, 0),
        ("w4a8_mx", "silu", False, 0),
        ("w4a8_mx", "silu", True, 0),
        ("w4a8_nvfp4", "silu", False, 0),
        ("w4a8_mx", "silu", True, 4),
    ],
)
def test_dynamic_kernel_dispatch_never_gates_ordered_claims_by_arch(
    monkeypatch, capability, quant_mode, activation, w4a8_repacked, trellis_bits
):
    spec = moe_impl._get_activation_kernel_spec(activation, quant_mode=quant_mode)
    orig_make = type(spec).make_dynamic_kernel
    captured = {}

    class _StopAfterMake(RuntimeError):
        pass

    def record_make(self, **kwargs):
        kernel = orig_make(self, **kwargs)
        captured["kwargs"] = kwargs
        captured["kernel"] = kernel
        raise _StopAfterMake()

    monkeypatch.setattr(moe_impl, "_current_compute_capability", lambda: capability)
    monkeypatch.setattr(moe_impl, "_DYNAMIC_KERNEL_CACHE", {})
    monkeypatch.setattr(type(spec), "make_dynamic_kernel", record_make)

    with pytest.raises(_StopAfterMake):
        moe_impl._get_dynamic_kernel(
            8,
            32,
            512,
            256,
            2,
            64,
            topk_ids_dtype=torch.int32,
            fast_math=True,
            activation=activation,
            quant_mode=quant_mode,
            deterministic_output=(quant_mode == "nvfp4"),
            w4a8_repacked=w4a8_repacked,
            trellis_bits=trellis_bits,
            mac_override=4,
        )

    assert "ordered_work_claims" not in captured["kwargs"]
    assert isinstance(captured["kernel"], MoEDynamicKernelBackend)


@pytest.mark.parametrize("arch", (120, 121))
@pytest.mark.parametrize(
    ("case_id", "recipe", "activation", "tile_m", "extra"),
    [
        ("nvfp4_silu_m128", "nvfp4", "silu", 128, {"deterministic_output": True}),
        ("nvfp4_relu2_m128", "nvfp4", "relu2", 128, {"deterministic_output": True}),
        ("nvfp4_situ_m32", "nvfp4", "situ", 32, {}),
        ("nvfp4_m16_direct", "nvfp4", "silu", 16, {"direct_routing": True, "deterministic_output": True}),
        ("w4a8_mx_m128", "w4a8_mx", "silu", 128, {}),
        ("w4a8_nvfp4_m32", "w4a8_nvfp4", "silu", 32, {}),
        ("w4a8_mx_rep_m32", "w4a8_mx", "silu", 32, {"w4a8_repacked": True, "share_input_across_experts": True}),
        ("w4a8_trellis_m16", "w4a8_trellis", "silu", 16, {"w4a8_repacked": True, "trellis_bits": 4}),
    ],
)
def test_dynamic_moe_ptx_ordered_claims_and_unaligned_barriers(
    tmp_path, monkeypatch, arch, case_id, recipe, activation, tile_m, extra
):
    del case_id
    monkeypatch.chdir(tmp_path)

    E, K, n, top_k = 8, 512, 512, 2
    is_w4a8 = recipe.startswith("w4a8")
    is_gated = activation in {"silu", "situ"}
    w1_n = 2 * n if is_gated else n
    kernel = MoEDynamicKernelBackend(
        16,
        (tile_m, 128),
        activation=activation,
        quant_recipe=recipe,
        **extra,
    )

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

    # Unconditional pre-claim bar.sync 0 increases CTA barrier count above
    # the pre-fix baseline (16 for direct, 20 for grouped -> 18 / 22).
    expected_min_bar0 = 18 if extra.get("direct_routing") else 22
    assert len(re.findall(r"\bbar\.sync\s+0;", ptx)) >= expected_min_bar0

    # Keep #294's unaligned split-PC named-barrier invariant intact for any count.
    split_ids = [2, 3] + ([7, 8, 9, 10] if kernel.w4a8_named_pipeline else [])
    for bar_id in split_ids:
        assert not re.search(rf"\bbar\.(?:sync|arrive)\s+{bar_id}\b", ptx)
        assert not re.search(rf"\bbarrier\.(?:sync|arrive)\.aligned\s+{bar_id}\b", ptx)


def test_dynamic_moe_work_claim_order_gpu_oracle_and_determinism():
    """Verify multi-claim producer/consumer loops across NVFP4 & W4A8 variants."""
    require_b12x()
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from tests.moe.test_dynamic_w4a8_trellis import _run_trellis_dynamic
    from tests.moe.test_w4a8_dynamic_kernel import _run_w4a8_dynamic

    device = torch.device("cuda", torch.cuda.current_device())

    # 1. Production NVFP4 SiLU & ReLU2 (multiple producer & consumer claims per CTA)
    for activation in ("silu", "relu2"):
        E, K, n, topk, m = 8, 1024, 256, 3, 64
        gen = torch.Generator(device=device).manual_seed(29610 if activation == "silu" else 29611)
        integers = lambda lo, hi, shape: torch.randint(lo, hi, shape, dtype=torch.uint8, device=device, generator=gen)
        w1_rows = 2 * n if activation == "silu" else n
        weight_plan = moe_impl.plan_b12x_fp4_moe_weights(
            quant_modes="nvfp4",
            source_format="modelopt_nvfp4",
            activation=activation,
            params_dtype=torch.bfloat16,
            num_experts=E,
            hidden_size=K,
            intermediate_size=n,
            w13_layout="w13",
        )
        ones = torch.ones(E, dtype=torch.float32, device=device)
        prepared = moe_impl.prepare_b12x_fp4_moe_weights(
            plan=weight_plan,
            w1_fp4=integers(0, 256, (E, w1_rows, K // 2)),
            w1_blockscale=integers(104, 120, (E, w1_rows, K // 16)).view(torch.float8_e4m3fn),
            w1_global_scale=ones,
            a1_gscale=torch.full((1,), 1.7, dtype=torch.float32, device=device),
            w2_fp4=integers(0, 256, (E, K, n // 2)),
            w2_blockscale=integers(104, 120, (E, K, n // 16)).view(torch.float8_e4m3fn),
            w2_global_scale=ones,
            a2_gscale=torch.ones(1, dtype=torch.float32, device=device),
            params_dtype=torch.bfloat16,
        )
        plan = moe_impl.plan_tp_moe_scratch(
            moe_impl.TPMoEScratchCaps(
                max_tokens=m,
                num_topk=topk,
                device=device,
                weight_plan=weight_plan,
                quant_mode="nvfp4",
                decode_config=MoeDecodeConfig(
                    backend="dynamic",
                    route_planner="internal",
                    max_active_clusters=4,
                    dynamic_tile_m=128,
                    dynamic_route_mode="grouped",
                    w4a16_route_mode=None,
                    nvfp4_share_input=True,
                ),
                deterministic_output=True,
            )
        )
        scratch = {s.name: torch.zeros(s.shape, dtype=s.dtype, device=s.device) for s in plan.scratch_specs()}
        x = torch.randn(m, K, device=device, generator=gen).bfloat16()
        ids = torch.rand(m, E, device=device, generator=gen).topk(topk, -1).indices.int()
        weights = torch.rand(m, topk, device=device, generator=gen)
        out1 = torch.zeros(m, K, dtype=torch.bfloat16, device=device)
        out2 = torch.zeros(m, K, dtype=torch.bfloat16, device=device)
        b1 = plan.bind(scratch=scratch, a=x, experts=prepared, topk_weights=weights, topk_ids=ids, output=out1, input_scales_static=True)
        b2 = plan.bind(scratch=scratch, a=x, experts=prepared, topk_weights=weights, topk_ids=ids, output=out2, input_scales_static=True)
        moe_impl.b12x_moe_fp4(binding=b1)
        moe_impl.b12x_moe_fp4(binding=b2)
        torch.cuda.synchronize()
        assert torch.isfinite(out1.float()).all() and out1.float().norm().item() > 0
        assert torch.equal(out1.view(torch.int16), out2.view(torch.int16))

    # 2. W4A8 MX M=128 & W4A8 NVFP4 M=32 with multi-batch producer claims
    for recipe, tile_m in (("w4a8_mx", 128), ("w4a8_nvfp4", 32)):
        out, ref = _run_w4a8_dynamic(
            recipe=recipe, activation="silu", E=4, m=64, K=512, n=128, top_k=2, seed=29612, tile_m=tile_m
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all() and int(torch.count_nonzero(out).item()) > 0
        assert compare_to_reference(out.float(), ref).cos > 0.999

    # 3. W4A8 trellis M=16 repacked (hardware named pipeline + ordered claims)
    out_tr, ref_tr = _run_trellis_dynamic(
        activation="silu", E=4, m=32, K=512, n=128, top_k=2, seed=29613, tile_m=16, split_materialized=False
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_tr).all() and int(torch.count_nonzero(out_tr).item()) > 0
    assert compare_to_reference(out_tr.float(), ref_tr).cos > 0.995
