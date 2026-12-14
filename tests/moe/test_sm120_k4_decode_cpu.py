"""CPU-only unit tests for SM120 K4 decode kernel validation, Review #2797 & Review #2808 contracts."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch")
pytest.importorskip("cutlass")

from b12x.moe._shared.kernels.w4a16 import kernel as w4a16  # noqa: E402
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mixed_trellis_mod  # noqa: E402
from b12x.moe._shared.kernels.w4a16 import (  # noqa: E402
    mixed_trellis_k4_decode_sm120 as sm120_k4_mod,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (  # noqa: E402
    MixedTrellisBuffers,
    W4A16MixedTrellisKernel,
    compile_mixed_trellis,
    compile_mixed_trellis3,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4 import (  # noqa: E402
    _CACHE_ACT_READY_BIT,
    _CACHE_LW_MASK,
    _CACHE_LW_SHIFT,
    _CACHE_ROT_READY_BIT,
    _CACHE_TAG_MASK,
    _CACHE_VALID_BIT,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_k4_decode_sm120 import (  # noqa: E402
    SM120_K4_DECODE_MAX_CACHE_BLOCKS,
    SM120_K4_DECODE_MAX_FC1_COMPLETIONS,
    SM120_K4_DECODE_MAX_INTERMEDIATE,
    SM120_K4_DECODE_MAX_LIVE_WIDTH,
    SM120_K4_DECODE_MAX_ROT_COMPLETIONS,
    SM120_K4_DECODE_MAX_ROT_SPLITS,
    W4A16MixedTrellisSM120K4Decode,
    _HALF_ACT_READY_BIT,
    _HALF_FC1_MASK,
    _HALF_ROT_MASK,
    _HALF_ROT_STEP,
    sm120_k4_decode_bitfield_violations,
    sm120_k4_decode_override,
    sm120_k4_decode_persistent_eligible,
)


def _make_sm120_k4_subkernels(
    *,
    size_m: int = 1,
    hidden: int = 512,
    inter: int = 256,
    top_k: int = 8,
    max_m_blocks: int | None = None,
):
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
        max_m_blocks=max(size_m * top_k, 8) if max_m_blocks is None else int(max_m_blocks),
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


def _mock_sm120_compile_env(monkeypatch) -> list[object]:
    """Mock SM120 CUDA device & compile hooks for CPU-only kernel-selection tests."""
    selected: list[object] = []

    def _fake_compile(kernel, *args, **kwargs):
        selected.append(kernel)
        return object()

    monkeypatch.setattr(mixed_trellis_mod, "_CACHE", {})
    monkeypatch.setattr(mixed_trellis_mod, "b12x_compile", _fake_compile)
    monkeypatch.setattr(mixed_trellis_mod, "compile_w4a16_topk_sum", lambda **kw: object())
    monkeypatch.setattr(mixed_trellis_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mixed_trellis_mod, "_trellis256_execution_lut", lambda dev, cb: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(
            multi_processor_count=188,
            shared_memory_per_block_optin=101376,
        ),
    )
    return selected


def test_sm120_k4_decode_bitfield_layout_and_constants():
    """Review #2808: verify exact non-overlapping bitfield geometry & overflow collisions."""
    # Thread-0 32-bit scheduler cache layout.
    assert SM120_K4_DECODE_MAX_CACHE_BLOCKS == _CACHE_TAG_MASK == 2047
    assert (_CACHE_TAG_MASK + 1) == _CACHE_VALID_BIT
    assert SM120_K4_DECODE_MAX_LIVE_WIDTH == (_CACHE_LW_MASK >> _CACHE_LW_SHIFT) == 8191
    assert SM120_K4_DECODE_MAX_INTERMEDIATE == 8064
    assert (_CACHE_LW_MASK & (_CACHE_ROT_READY_BIT | _CACHE_ACT_READY_BIT)) == 0
    # 8064 round-trips losslessly without touching ROT_READY; 8192 sets ROT_READY and decodes 0.
    packed_8064 = 8064 << _CACHE_LW_SHIFT
    assert (packed_8064 & _CACHE_ROT_READY_BIT) == 0
    assert ((packed_8064 & _CACHE_LW_MASK) >> _CACHE_LW_SHIFT) == 8064
    packed_8192 = 8192 << _CACHE_LW_SHIFT
    assert packed_8192 == _CACHE_ROT_READY_BIT
    assert ((packed_8192 & _CACHE_LW_MASK) >> _CACHE_LW_SHIFT) == 0

    # Per-block 16-bit ws_state half-word layout (bit 15 = 0 guard).
    assert SM120_K4_DECODE_MAX_FC1_COMPLETIONS == _HALF_FC1_MASK == 511
    assert (_HALF_FC1_MASK + 1) == _HALF_ACT_READY_BIT
    assert (_HALF_FC1_MASK | _HALF_ACT_READY_BIT) + 1 == _HALF_ROT_STEP
    assert SM120_K4_DECODE_MAX_ROT_COMPLETIONS == (_HALF_ROT_MASK // _HALF_ROT_STEP) == 31
    assert SM120_K4_DECODE_MAX_ROT_SPLITS == 16 <= SM120_K4_DECODE_MAX_ROT_COMPLETIONS
    assert (_HALF_FC1_MASK | _HALF_ACT_READY_BIT | _HALF_ROT_MASK) == 0x7FFF


@pytest.mark.parametrize("compact_weights", [False, True])
@pytest.mark.parametrize("intermediate_size,eligible", [(8064, True), (8192, False), (16384, False)])
def test_sm120_k4_decode_width_boundary_dispatch(
    monkeypatch, compact_weights: bool, intermediate_size: int, eligible: bool
):
    """Review #2808: I=8064 selects SM120 K4 persistent decode; I=8192/16384 fall back cleanly."""
    assert (
        sm120_k4_decode_persistent_eligible(
            size_m=16,
            hidden_size=2048,
            intermediate_size=intermediate_size,
            top_k=8,
            fc1_tile_k=64,
            max_m_blocks=128,
        )
        is eligible
    )
    selected = _mock_sm120_compile_env(monkeypatch)
    compile_mixed_trellis(
        size_m=16,
        hidden_size=2048,
        intermediate_size=intermediate_size,
        tier0_num_experts=8,
        tier1_num_experts=8,
        top_k=8,
        max_m_blocks=128,
        sms=188,
        workspace_sms=188,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="silu",
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        compact_weights=compact_weights,
    )
    assert len(selected) == 1
    assert isinstance(selected[0], W4A16MixedTrellisSM120K4Decode) is eligible
    assert isinstance(selected[0], W4A16MixedTrellisKernel)


@pytest.mark.parametrize("compact_weights", [False, True])
def test_sm120_k4_decode_width_boundary_constructor(compact_weights: bool):
    """Review #2808: direct SM120 K4 constructor accepts I=8064 and rejects I=8192 & I=16384."""
    d_ok, t0_ok, t1_ok = _make_sm120_k4_subkernels(size_m=1, hidden=512, inter=8064, top_k=8)
    k_ok = W4A16MixedTrellisSM120K4Decode(
        driver=d_ok, tier0=t0_ok, tier1=t1_ok, compact_weights=compact_weights
    )
    assert k_ok.intermediate_size == 8064
    assert k_ok.persistent_fc1_tile_n == 64

    # Even with fc1_tile_n=32 override at I=8064, fc1_n_tiles = 504 <= 511 fits both fields.
    with sm120_k4_decode_override({"fc1_tile_n": 32}):
        k_ok_n32 = W4A16MixedTrellisSM120K4Decode(
            driver=d_ok, tier0=t0_ok, tier1=t1_ok, compact_weights=compact_weights
        )
        assert k_ok_n32.persistent_fc1_tile_n == 32

    d_8192, t0_8192, t1_8192 = _make_sm120_k4_subkernels(size_m=1, hidden=512, inter=8192, top_k=8)
    with pytest.raises(ValueError, match="13-bit scheduler cache width limit 8191"):
        W4A16MixedTrellisSM120K4Decode(
            driver=d_8192, tier0=t0_8192, tier1=t1_8192, compact_weights=compact_weights
        )

    # I=16384 at N64 triggers BOTH 13-bit width overflow and 9-bit FC1 counter overflow (512 > 511).
    d_16k, t0_16k, t1_16k = _make_sm120_k4_subkernels(size_m=1, hidden=512, inter=16384, top_k=8)
    with pytest.raises(ValueError) as exc_info:
        W4A16MixedTrellisSM120K4Decode(
            driver=d_16k, tier0=t0_16k, tier1=t1_16k, compact_weights=compact_weights
        )
    msg = str(exc_info.value)
    assert "13-bit scheduler cache width limit 8191" in msg
    assert "FC1 completion count 512" in msg
    assert "9-bit ws_state counter limit 511" in msg


def test_sm120_k4_decode_completion_counter_boundaries(monkeypatch):
    """Review #2808: exact FC1 (511 vs 512) and ROT (16 vs 17) completion-counter guards."""
    # Exact 9-bit FC1 boundary: 511 accepted vs 512 rejected.
    assert (
        sm120_k4_decode_bitfield_violations(
            intermediate_size=8176, fc1_tile_n=32, rot_splits=8, max_m_blocks=64
        )
        == ()
    )
    v_n32_512 = sm120_k4_decode_bitfield_violations(
        intermediate_size=8192, fc1_tile_n=32, rot_splits=8, max_m_blocks=64
    )
    assert any("FC1 completion count 512" in e and "511" in e for e in v_n32_512)

    v_n64_511 = sm120_k4_decode_bitfield_violations(
        intermediate_size=16352, fc1_tile_n=64, rot_splits=8, max_m_blocks=64
    )
    assert all("FC1 completion count" not in e for e in v_n64_511)
    v_n64_512 = sm120_k4_decode_bitfield_violations(
        intermediate_size=16384, fc1_tile_n=64, rot_splits=8, max_m_blocks=64
    )
    assert any("FC1 completion count 512" in e and "511" in e for e in v_n64_512)

    # Independent FC1 counter enforcement in BOTH dispatch selection and explicit constructor:
    # I=8064 with N64 has 252 FC1 tiles (fits width limit 8191); tighten FC1 counter bound to 252 vs 251.
    d_8064, t0_8064, t1_8064 = _make_sm120_k4_subkernels(size_m=16, hidden=2048, inter=8064, top_k=8)
    for fc1_limit, expect_ok in ((252, True), (251, False)):
        monkeypatch.setattr(sm120_k4_mod, "SM120_K4_DECODE_MAX_FC1_COMPLETIONS", fc1_limit)
        selected = _mock_sm120_compile_env(monkeypatch)
        compile_mixed_trellis(
            size_m=16,
            hidden_size=2048,
            intermediate_size=8064,
            tier0_num_experts=8,
            tier1_num_experts=8,
            top_k=8,
            max_m_blocks=128,
            sms=188,
            workspace_sms=188,
            max_shared_mem=101376,
            force_tile_config=(64, 128, 64, 128),
            tier0_bits=4,
            tier1_bits=5,
            trellis_codebook="mul1",
            activation="silu",
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
        )
        assert len(selected) == 1
        assert isinstance(selected[0], W4A16MixedTrellisSM120K4Decode) is expect_ok
        if expect_ok:
            k_inst = W4A16MixedTrellisSM120K4Decode(driver=d_8064, tier0=t0_8064, tier1=t1_8064)
            assert k_inst.persistent_fc1_tile_n == 64
        else:
            with pytest.raises(ValueError, match="FC1 completion count 252.*limit 251"):
                W4A16MixedTrellisSM120K4Decode(driver=d_8064, tier0=t0_8064, tier1=t1_8064)

    # Restore exact 511 limit and test ROT completion counter (rot_splits) boundary 16 vs 17/0/32.
    monkeypatch.setattr(sm120_k4_mod, "SM120_K4_DECODE_MAX_FC1_COMPLETIONS", _HALF_FC1_MASK)
    d_rot, t0_rot, t1_rot = _make_sm120_k4_subkernels(size_m=1, hidden=2048, inter=512, top_k=8)
    with sm120_k4_decode_override({"rot_splits": 16}):
        k_rot16 = W4A16MixedTrellisSM120K4Decode(driver=d_rot, tier0=t0_rot, tier1=t1_rot)
        assert k_rot16.rot_splits == 16
    for bad_splits in (0, 17, 32):
        assert not sm120_k4_decode_persistent_eligible(
            size_m=1,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            fc1_tile_k=64,
            max_m_blocks=16,
            rot_splits=bad_splits,
        )
        with sm120_k4_decode_override({"rot_splits": bad_splits}):
            with pytest.raises(ValueError, match="rot_splits"):
                W4A16MixedTrellisSM120K4Decode(driver=d_rot, tier0=t0_rot, tier1=t1_rot)


@pytest.mark.parametrize("max_m_blocks,eligible", [(2047, True), (2048, False)])
def test_sm120_k4_decode_cache_tag_block_limit(monkeypatch, max_m_blocks: int, eligible: bool):
    """Review #2808: 11-bit scheduler cache tag accepts max_m_blocks=2047 and declines/rejects 2048."""
    assert (
        sm120_k4_decode_persistent_eligible(
            size_m=64,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            fc1_tile_k=64,
            max_m_blocks=max_m_blocks,
        )
        is eligible
    )
    selected = _mock_sm120_compile_env(monkeypatch)
    compile_mixed_trellis(
        size_m=64,
        hidden_size=2048,
        intermediate_size=512,
        tier0_num_experts=8,
        tier1_num_experts=8,
        top_k=8,
        max_m_blocks=max_m_blocks,
        sms=188,
        workspace_sms=188,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        activation="silu",
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
    )
    assert len(selected) == 1
    assert isinstance(selected[0], W4A16MixedTrellisSM120K4Decode) is eligible
    assert isinstance(selected[0], W4A16MixedTrellisKernel)

    d, t0, t1 = _make_sm120_k4_subkernels(
        size_m=64, hidden=2048, inter=512, top_k=8, max_m_blocks=max_m_blocks
    )
    if eligible:
        k = W4A16MixedTrellisSM120K4Decode(driver=d, tier0=t0, tier1=t1)
        assert k.driver.max_m_blocks == 2047
    else:
        with pytest.raises(ValueError, match="11-bit scheduler cache tag limit 2047"):
            W4A16MixedTrellisSM120K4Decode(driver=d, tier0=t0, tier1=t1)
