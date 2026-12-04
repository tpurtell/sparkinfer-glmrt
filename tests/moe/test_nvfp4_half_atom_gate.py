"""SM121 forms of the dynamic NVFP4 kernel: fused FC1 on 64-mod-128 shards.

The gate half of an [up; gate] stack whose half width is 64 mod 128 starts half
way into a 128-row scale atom.  SM121 keeps the fused FC1 there and reads the
two checkpoint atoms a gate tile spans; every other device keeps the transposed
FC1.  Both forms are the same arithmetic, so their outputs agree bit for bit.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cutlass")

from b12x.moe.fused_moe._impl import _ACTIVATION_KERNEL_SPECS


def _make(**overrides):
    kwargs = dict(
        sf_vec_size=16,
        mma_tiler_mn=(16, 128),
        deterministic_output=True,
        fc1_gate_half_atom=True,
    )
    kwargs.update(overrides)
    return _ACTIVATION_KERNEL_SPECS["silu"].make_dynamic_kernel(**kwargs)


@pytest.mark.parametrize("tile_m", (16, 32))
@pytest.mark.parametrize("direct_routing", (False, True))
def test_half_atom_gate_keeps_fused_fc1(tile_m, direct_routing):
    kernel = _make(mma_tiler_mn=(tile_m, 128), direct_routing=direct_routing)
    assert kernel.fc1_gate_half_atom
    assert kernel.w4a4_fc1_fused and not kernel.swap_ab
    assert not kernel.separate_w13_halves


def test_half_atom_gate_is_off_by_default():
    kernel = _make(fc1_gate_half_atom=False)
    assert not kernel.fc1_gate_half_atom


@pytest.mark.parametrize(
    "override",
    (
        {"swap_ab": True},
        {"separate_w13_halves": True},
        {"mma_tiler_mn": (64, 128)},
        {"mma_tiler_mn": (16, 64)},
        {"quant_recipe": "w4a8_mx", "w4a8_repacked": True},
        {"materialize_intermediate": True},
        {"external_route_plan": True},
    ),
)
def test_half_atom_gate_rejects_other_fc1_forms(override):
    with pytest.raises(ValueError):
        _make(**override)


def test_sm121_scatter_and_claim_options_are_forwarded():
    kernel = _make(vector_output_update=True, ordered_work_claims=True)
    assert kernel.vector_output_update and kernel.ordered_work_claims
    kernel = _make()
    assert not kernel.vector_output_update and not kernel.ordered_work_claims


@pytest.mark.parametrize("tile_m", (16, 32))
def test_tile_n_64_override_falls_back_to_swapped_fc1(monkeypatch, tile_m):
    from b12x.moe.fused_moe import _impl as moe

    spec = _ACTIVATION_KERNEL_SPECS["silu"]
    orig_make = type(spec).make_dynamic_kernel
    captured = {}

    class _StopAfterMakeKernel(RuntimeError):
        pass

    def record_make_dynamic_kernel(self, **kwargs):
        kernel = orig_make(self, **kwargs)
        captured["kwargs"] = kwargs
        captured["kernel"] = kernel
        raise _StopAfterMakeKernel()

    monkeypatch.setenv("B12X_DYNAMIC_TILE_MN", f"{tile_m}x64")
    monkeypatch.setattr(moe, "_DYNAMIC_SWAP_AB_OVERRIDE", None)
    monkeypatch.setattr(moe, "_current_compute_capability", lambda: (12, 1))
    monkeypatch.setattr(moe, "_DYNAMIC_KERNEL_CACHE", {})
    monkeypatch.setattr(type(spec), "make_dynamic_kernel", record_make_dynamic_kernel)

    with pytest.raises(_StopAfterMakeKernel):
        moe._get_dynamic_kernel(
            384,
            16,
            5120,
            576,
            6,
            96,
            topk_ids_dtype=torch.int32,
            fast_math=True,
            activation="silu",
            quant_mode="nvfp4",
            deterministic_output=True,
            mac_override=48,
        )

    assert not captured["kwargs"].get("fc1_gate_half_atom", False)
    assert captured["kwargs"]["swap_ab"] is True
    assert not captured["kernel"].fc1_gate_half_atom
    assert captured["kernel"].swap_ab is True


@pytest.mark.parametrize(
    "override",
    ({"deterministic_output": False}, {"quant_recipe": "w4a8_mx", "w4a8_repacked": True}),
)
def test_vector_output_update_requires_deterministic_nvfp4(override):
    with pytest.raises(ValueError):
        _make(fc1_gate_half_atom=False, vector_output_update=True, **override)


def _capability():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    capability = tuple(torch.cuda.get_device_capability())
    if capability not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121 GPU required")
    return capability


def _run(intermediate, tokens, seed):
    from b12x.moe.fused_moe import _impl as moe
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig

    experts, hidden, topk = 8, 1024, 3
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(seed)

    def integers(low, high, shape):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device=device, generator=generator
        )

    weight_plan = moe.plan_b12x_fp4_moe_weights(
        quant_modes="nvfp4",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        w13_layout="w13",
    )
    ones = torch.ones(experts, dtype=torch.float32, device=device)
    prepared = moe.prepare_b12x_fp4_moe_weights(
        plan=weight_plan,
        w1_fp4=integers(0, 256, (experts, 2 * intermediate, hidden // 2)),
        w1_blockscale=integers(
            104, 120, (experts, 2 * intermediate, hidden // 16)
        ).view(torch.float8_e4m3fn),
        w1_global_scale=ones,
        a1_gscale=torch.full((1,), 1.7, dtype=torch.float32, device=device),
        w2_fp4=integers(0, 256, (experts, hidden, intermediate // 2)),
        w2_blockscale=integers(
            104, 120, (experts, hidden, intermediate // 16)
        ).view(torch.float8_e4m3fn),
        w2_global_scale=ones,
        a2_gscale=torch.ones(1, dtype=torch.float32, device=device),
        params_dtype=torch.bfloat16,
    )
    plan = moe.plan_tp_moe_scratch(
        moe.TPMoEScratchCaps(
            max_tokens=tokens,
            num_topk=topk,
            device=device,
            weight_plan=weight_plan,
            quant_mode="nvfp4",
            decode_config=MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=16,
                dynamic_route_mode="grouped",
                w4a16_route_mode=None,
                nvfp4_share_input=False,
            ),
            deterministic_output=True,
        )
    )
    scratch = {
        spec.name: torch.zeros(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in plan.scratch_specs()
    }
    x = torch.randn(
        tokens, hidden, device=device, generator=generator
    ).bfloat16()
    ids = torch.rand(tokens, experts, device=device, generator=generator)
    ids = ids.topk(topk, -1).indices.int()
    weights = torch.rand(tokens, topk, device=device, generator=generator)
    out = torch.zeros(tokens, hidden, dtype=torch.bfloat16, device=device)
    binding = plan.bind(
        scratch=scratch,
        a=x,
        experts=prepared,
        topk_weights=weights,
        topk_ids=ids,
        output=out,
        input_scales_static=True,
    )
    moe.b12x_moe_fp4(binding=binding)
    torch.cuda.synchronize()
    first = out.clone()
    out.zero_()
    moe.b12x_moe_fp4(binding=binding)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), first.view(torch.int16))
    assert torch.isfinite(out.float()).all() and out.float().norm() > 0
    return first


# 576: V4.1 TP4.  320 and 64: the first gate tile and the only gate tile are the
# half-live one.  384 has whole atoms and never takes either special form.
@pytest.mark.parametrize("intermediate", (64, 320, 576, 384))
@pytest.mark.parametrize("tokens", (1, 5, 37))
def test_half_atom_gate_matches_transposed_fc1(monkeypatch, intermediate, tokens):
    capability = _capability()
    from b12x.moe.fused_moe import _impl as moe

    def half_atom_kernels():
        # Cache key field 4 is the intermediate width.
        return [
            key
            for key in moe._DYNAMIC_KERNEL_CACHE
            if "fc1_gate_half_atom" in key and key[4] == intermediate
        ]

    monkeypatch.setattr(moe, "_DYNAMIC_SWAP_AB_OVERRIDE", None)
    native = _run(intermediate, tokens, 1204 + tokens)
    assert bool(half_atom_kernels()) == (
        capability == (12, 1) and intermediate % 128 == 64
    )

    monkeypatch.setattr(
        moe, "_DYNAMIC_SWAP_AB_OVERRIDE", "1" if intermediate % 128 else "0"
    )
    transposed = _run(intermediate, tokens, 1204 + tokens)
    assert torch.equal(native.view(torch.int16), transposed.view(torch.int16))
