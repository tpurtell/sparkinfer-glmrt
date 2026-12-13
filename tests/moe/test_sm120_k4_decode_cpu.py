"""CPU-only unit tests for SM120 K4 decode kernel validation & Review #2797 contracts."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch")
pytest.importorskip("cutlass")

from b12x.moe._shared.kernels.w4a16 import kernel as w4a16  # noqa: E402
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mixed_trellis_mod  # noqa: E402
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (  # noqa: E402
    MixedTrellisBuffers,
    compile_mixed_trellis3,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4_decode_sm120 import (  # noqa: E402
    W4A16MixedTrellisSM120K4Decode,
    sm120_k4_decode_override,
)


def _make_sm120_k4_subkernels(*, size_m: int = 1, hidden: int = 512, inter: int = 256, top_k: int = 8):
    common = dict(
        size_m=size_m,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=max(size_m * top_k, 8),
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_codebook="mul1",
        intermediate_rotation=True,
        full_rotation=True,
        workspace_sms=188,
        rotation_input_dtype="bf16",
        schedule_whole_tiles=True,
    )
    driver = w4a16.W4A16FusedMoeKernel(num_experts=16, trellis_bits=4, **common)
    tier0 = w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=4, **common)
    tier1 = w4a16.W4A16FusedMoeKernel(num_experts=8, trellis_bits=5, **common)
    return driver, tier0, tier1


@pytest.mark.parametrize(
    "ovr",
    [
        {"stages": 1},
        {"stages": 0},
        {"stages_t0": 1},
        {"stages_t1": 1},
        {"stages_fc1_t0": 1},
        {"stages_fc1_t1": 1},
        {"stages_fc2_t0": 1},
        {"stages_fc2_t1": 1},
        {"stages_fc2_t0": 0},
        {"fc1_chunk_max": 0},
        {"fc2_chunk_max": 0},
        {"ctas_per_sm": 0},
    ],
)
def test_sm120_k4_decode_rejects_invalid_stage_or_chunk_overrides(ovr):
    """Review #2797 Important #1: pipeline stage depths below 2 must fail closed."""
    driver, tier0, tier1 = _make_sm120_k4_subkernels(size_m=1)
    with sm120_k4_decode_override(ovr):
        with pytest.raises(ValueError):
            W4A16MixedTrellisSM120K4Decode(driver=driver, tier0=tier0, tier1=tier1)


def test_sm120_k4_decode_accepts_min_stages_2_and_asymmetric_chunk_mode():
    """Review #2797 Important #1 & #5: stages=2 and asymmetric FC1 N32 / FC2 N64 chunk mode configure cleanly."""
    driver, tier0, tier1 = _make_sm120_k4_subkernels(size_m=1)
    with sm120_k4_decode_override({"stages": 2}):
        k2 = W4A16MixedTrellisSM120K4Decode(driver=driver, tier0=tier0, tier1=tier1)
        assert (k2.stages_fc1_t0, k2.stages_fc1_t1, k2.stages_fc2_t0, k2.stages_fc2_t1) == (2, 2, 2, 2)
        assert k2.a_stages >= 2

    with sm120_k4_decode_override(
        {"fc1_tile_n": 32, "fc2_tile_n": 64, "fc1_chunk_max": 2, "fc2_chunk_max": 2}
    ):
        k_asym = W4A16MixedTrellisSM120K4Decode(driver=driver, tier0=tier0, tier1=tier1)
        assert k_asym.persistent_fc1_tile_n == 32
        assert k_asym.persistent_fc2_tile_n == 64
        assert k_asym.overlap_epilogue is False
        assert k_asym.stages_fc1_t0 >= 2 and k_asym.stages_fc2_t0 >= 2
        assert k_asym.stages_fc1_t1 >= 2 and k_asym.stages_fc2_t1 >= 2

    sig = inspect.signature(W4A16MixedTrellisSM120K4Decode._run_gemm_chunk_persistent)
    params = list(sig.parameters)
    assert params[1] == "tile_n", f"expected explicit tile_n param, got {params[:4]}"
    assert W4A16MixedTrellisSM120K4Decode.SM120_K4_DECODE_VERSION >= 12


def test_compile_mixed_trellis3_no_name_error(monkeypatch):
    """Review #2797 Important #2: compile_mixed_trellis3 must not raise NameError on unbound live_rows."""
    sentinel_compiled = object()
    sentinel_sum = SimpleNamespace(
        full_rotation_output_dtype="fp32",
        live_rows=False,
        compiled=object(),
    )
    monkeypatch.setattr(mixed_trellis_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mixed_trellis_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mixed_trellis_mod, "compile_w4a16_topk_sum", lambda **kw: sentinel_sum)
    monkeypatch.setattr(mixed_trellis_mod, "b12x_compile", lambda *args, **kw: sentinel_compiled)
    monkeypatch.setattr(
        mixed_trellis_mod,
        "_trellis256_execution_lut",
        lambda device, cb: torch.zeros((16,), dtype=torch.uint8),
    )
    monkeypatch.setattr(mixed_trellis_mod, "_CACHE3", {})

    res = compile_mixed_trellis3(
        size_m=8,
        hidden_size=512,
        intermediate_size=256,
        tier0_num_experts=4,
        tier1_num_experts=4,
        tier2_num_experts=4,
        top_k=4,
        max_m_blocks=8,
        sms=64,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=3,
        tier1_bits=4,
        tier2_bits=5,
        trellis_codebook="mcg",
    )
    assert res.compiled is sentinel_compiled
    assert res.topk_sum is sentinel_sum
    assert (res.tier0_bits, res.tier1_bits, res.tier2_bits) == (3, 4, 5)


def test_run_bound_mixed_trellis_validates_live_rows_ptr_on_direct_route():
    """Review #2797 Important #3: direct-route launch validates live_rows_ptr before dispatch."""
    dev = torch.device("cpu")
    m, h, inter, top_k = 2, 128, 128, 2
    called = []

    def fail_compiled(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("compiled kernel must not be invoked with invalid live_rows_ptr")

    def make_launch(live_rows: bool):
        return SimpleNamespace(
            compiled=fail_compiled,
            topk_sum=SimpleNamespace(full_rotation_output_dtype="bf16", live_rows=live_rows, compiled=fail_compiled),
            size_m=4,
            hidden_size=h,
            intermediate_size=inter,
            top_k=top_k,
            max_m_blocks=8,
            moe_block_size=8,
            direct_topk_routes=True,
            rotation_input_dtype="bf16",
            route_ids_dtype=torch.int32,
            input_format="bf16",
            row_addresses=False,
            live_rows=live_rows,
            fitq_ws_a8_fused_reduce=False,
            fitq_ws_a16_af_workspace_words=0,
            fc2_dtype="fp16",
        )

    x = torch.zeros((m, h), dtype=torch.bfloat16, device=dev)
    w = torch.zeros((m, top_k), dtype=torch.float32, device=dev)
    ids = torch.zeros((m, top_k), dtype=torch.int32, device=dev)
    buffers = MixedTrellisBuffers(
        rotation_gate=torch.zeros((m * top_k, h), dtype=torch.float16, device=dev),
        rotation_up=torch.zeros((m * top_k, h), dtype=torch.float16, device=dev),
        fc1=torch.zeros((m * top_k, 2 * inter), dtype=torch.float16, device=dev),
        activated=torch.zeros((m * top_k, inter), dtype=torch.float16, device=dev),
        fc2=torch.zeros((m * top_k, h), dtype=torch.float16, device=dev),
        output=torch.zeros((m, h), dtype=torch.bfloat16, device=dev),
        packed_route_indices=torch.zeros((16,), dtype=torch.int32, device=dev),
        block_expert_ids=torch.zeros((8,), dtype=torch.int32, device=dev),
        packed_route_count=torch.zeros((1,), dtype=torch.int32, device=dev),
        expert_offsets=torch.zeros((17,), dtype=torch.int32, device=dev),
        expert_counts=torch.zeros((16,), dtype=torch.int32, device=dev),
        fc1_scratch=torch.zeros((16,), dtype=torch.float32, device=dev),
        fc2_scratch=torch.zeros((16,), dtype=torch.float32, device=dev),
        workspace=torch.zeros((32,), dtype=torch.int32, device=dev),
    )

    # live_rows=False refuses any live_rows_ptr.
    binding_off = SimpleNamespace(launch=make_launch(False), device=dev, route_num_experts=16)
    with pytest.raises(ValueError, match="live_rows=False"):
        run_bound_mixed_trellis(x, w, ids, binding_off, buffers, live_rows_ptr=torch.tensor([1], dtype=torch.int32))

    # live_rows=True on direct route refuses wrong dtype, empty, non-contiguous, and wrong device.
    binding_on = SimpleNamespace(launch=make_launch(True), device=dev, route_num_experts=16)
    with pytest.raises(TypeError, match="torch.int32"):
        run_bound_mixed_trellis(x, w, ids, binding_on, buffers, live_rows_ptr=torch.tensor([1], dtype=torch.int64))
    with pytest.raises(TypeError, match="torch.Tensor"):
        run_bound_mixed_trellis(x, w, ids, binding_on, buffers, live_rows_ptr=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        run_bound_mixed_trellis(x, w, ids, binding_on, buffers, live_rows_ptr=torch.empty((0,), dtype=torch.int32))
    with pytest.raises(ValueError, match="contiguous"):
        run_bound_mixed_trellis(
            x, w, ids, binding_on, buffers, live_rows_ptr=torch.zeros((4,), dtype=torch.int32)[::2]
        )
    with pytest.raises(ValueError, match="must be on"):
        run_bound_mixed_trellis(
            x, w, ids, binding_on, buffers, live_rows_ptr=torch.empty((1,), dtype=torch.int32, device="meta")
        )
    assert not called


def test_topk_sum_compile_result_call_forwards_live_rows_ptr():
    """Review #2797 Important #4: W4A16TopKSumCompileResult.__call__ forwards live_rows_ptr or null sentinel."""
    calls: list[tuple] = []

    def spy_compiled(*args):
        calls.append(args)

    fc2 = torch.zeros((4, 128), dtype=torch.float16)
    out = torch.zeros((2, 128), dtype=torch.bfloat16)
    weights = torch.ones((2, 2), dtype=torch.float32)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    emap = torch.arange(4, dtype=torch.int32)
    svh = torch.ones((4, 128), dtype=torch.float16)

    # live_rows=False: exact 10 args, refuses live_rows_ptr.
    res_off = w4a16.W4A16TopKSumCompileResult(
        compiled=spy_compiled,
        m=2,
        topk=2,
        hidden_size=128,
        full_rotation=True,
        full_rotation_output_dtype="bf16",
        num_experts=4,
        route_num_experts=4,
        use_expert_map=True,
        live_rows=False,
    )
    res_off(fc2, out, weights, ids, emap, svh, 2, 0)
    assert len(calls) == 1 and len(calls[-1]) == 10
    with pytest.raises(ValueError, match="live_rows=False"):
        res_off(fc2, out, weights, ids, emap, svh, 2, 0, live_rows_ptr=torch.tensor([1], dtype=torch.int32))

    # live_rows=True: 11 args with null sentinel when omitted, tensor data_ptr when provided.
    res_on = w4a16.W4A16TopKSumCompileResult(
        compiled=spy_compiled,
        m=2,
        topk=2,
        hidden_size=128,
        full_rotation=True,
        full_rotation_output_dtype="bf16",
        num_experts=4,
        route_num_experts=4,
        use_expert_map=True,
        live_rows=True,
    )
    res_on(fc2, out, weights, ids, emap, svh, 2, 0)
    assert len(calls[-1]) == 11
    assert f"0x{0:016x}" in repr(calls[-1][-1])

    live_t = torch.tensor([1], dtype=torch.int32)
    res_on(fc2, out, weights, ids, emap, svh, 2, 0, live_rows_ptr=live_t)
    assert len(calls[-1]) == 11
    assert f"0x{live_t.data_ptr():016x}" in repr(calls[-1][-1])

    # Invalid live_rows_ptr rejected before calling compiled.
    prev_calls = len(calls)
    with pytest.raises(TypeError, match="torch.int32"):
        res_on(fc2, out, weights, ids, emap, svh, 2, 0, live_rows_ptr=torch.tensor([1], dtype=torch.int64))
    with pytest.raises(ValueError, match="non-empty"):
        res_on(fc2, out, weights, ids, emap, svh, 2, 0, live_rows_ptr=torch.empty((0,), dtype=torch.int32))
    with pytest.raises(ValueError, match="contiguous"):
        res_on(fc2, out, weights, ids, emap, svh, 2, 0, live_rows_ptr=torch.zeros((4,), dtype=torch.int32)[::2])
    with pytest.raises(ValueError, match="must be on"):
        res_on(
            fc2, out, weights, ids, emap, svh, 2, 0,
            live_rows_ptr=torch.empty((1,), dtype=torch.int32, device="meta"),
        )
    assert len(calls) == prev_calls
