"""SM12x SyAv schedule and cache identity checks without a device or JIT."""

import inspect
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cutlass")

from b12x._lib.aot_target import target_for  # noqa: E402
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mixed  # noqa: E402
from b12x.moe._shared.kernels.w4a16 import mixed_trellis_syav_decode_sm120 as decode  # noqa: E402
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots  # noqa: E402
from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import k4_mul1_policy_override  # noqa: E402


@pytest.fixture
def plan(monkeypatch):
    """Stop at the real kernel's cache lookup, before compiling the reduction."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class Planned(Exception):
        pass

    def capture(kernel):
        raise Planned(kernel)

    def resolve(rows=4096, block=64, arch=120, compile_fn=mixed.compile_mixed_trellis, **kwargs):
        target = target_for(arch)
        slots = max_packed_route_slots(rows * 8, block, 256)
        if compile_fn is mixed.compile_mixed_trellis:
            kwargs["warp_specialized"] = block != 8
        with monkeypatch.context() as patch, pytest.raises(Planned) as exc:
            patch.setattr(torch.cuda, "get_device_properties", lambda device=None: target)
            patch.setattr(torch.cuda, "get_device_capability", lambda device=None: target.compute_capability)
            patch.setattr(mixed.W4A16MixedTrellisKernel, "__cache_key__", property(capture))
            compile_fn(
                size_m=rows, hidden_size=2048, intermediate_size=512, top_k=8,
                tier0_num_experts=255, tier1_num_experts=1, route_num_experts=256,
                max_m_blocks=(slots + block - 1) // block, sms=target.multi_processor_count,
                max_shared_mem=target.shared_memory_per_block_optin,
                force_tile_config=(64, 128, 64, 128) if block == 8 else (64, 256, 64, 256),
                tier0_bits=2020, tier1_bits=2030, trellis_codebook="fitq", moe_block_size=block,
                rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", **kwargs,
            )
        return exc.value.args[0]

    return resolve


@pytest.mark.parametrize("rows", [512, 1024, 4096])
def test_benchmark_a8_claims(plan, monkeypatch, rows):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import bench_fitq_syav_routed as bench

    static = plan(rows, compile_fn=bench._compile_arm, kernel="a8")
    default = plan(rows, activations="a8")
    dynamic = plan(rows, compile_fn=bench._compile_arm, kernel="a8-dyn")
    assert not static.ws_dynamic and default.ws_dynamic and dynamic.ws_dynamic
    assert static.__cache_key__ != dynamic.__cache_key__ == default.__cache_key__


def test_fq23_needs_no_zero_point(plan):
    default = plan()
    with k4_mul1_policy_override(ws={"syav_prod_zp": False}):
        consumer = plan()
    assert not default.ws_syav_prod_zp and not consumer.ws_syav_prod_zp
    assert default.__cache_key__ == consumer.__cache_key__
    assert plan().__cache_key__ == default.__cache_key__
    # SM121 uses its own zero-SMEM / consumer-ZP path and never enables SM120 prod_zp by default.
    assert not plan(arch=121).ws_syav_prod_zp
    assert not plan(rows=256, block=32, arch=121).ws_syav_prod_zp


def test_wide_fc1_alone_distinguishes_cache_keys(plan):
    def resolve(wide):
        with k4_mul1_policy_override(ws=dict(
            syav_gate_pad=False, stream_store_fc1=True, stream_store_fc2=True,
            syav_fc1_32x512=wide,
        )):
            kernel = plan()
        assert not kernel.ws_syav_gate_pad
        assert kernel.ws_stream_store_fc1 == kernel.ws_stream_store_fc2 == kernel.ws_stream_store
        assert kernel.ws_syav_fc1_32x512 is wide
        return kernel.__cache_key__

    assert resolve(False) != resolve(True)


def test_n32_fused_activation_owns_each_vector_once(plan, monkeypatch):
    default = plan(rows=8, block=8)
    with decode.sm120_syav_decode_override({"tile_n": 32}):
        kernel = plan(rows=8, block=8)
    assert default.persistent_warps == kernel.fc1_fallback_warps == 4
    assert kernel.persistent_warps == 2
    assert default.__cache_key__ != kernel.__cache_key__

    # Execute the JIT helper's Python loop for lane zero. Trace store addresses
    # only, leaving all arithmetic on the loaded values out of the test.
    monkeypatch.setattr(decode, "Int32", int)
    monkeypatch.setattr(decode, "Int64", int)
    monkeypatch.setattr(decode.cute.arch, "shuffle_sync", lambda route, row: row)
    monkeypatch.setattr(decode, "get_ptr_as_int64", lambda tensor, offset: offset)
    for name in ("_ld_global_cg_v2_u32", "ld_global_nc_v2_u32"):
        monkeypatch.setattr(decode, name, lambda address: (None, None))
    monkeypatch.setattr(kernel, "_activate_h128_quad", lambda *args: (None, None))
    stores = []
    monkeypatch.setattr(decode, "st_global_v2_u32", lambda address, *_: stores.append(address))
    run = inspect.unwrap(type(kernel)._run_fused_act_block)
    for warps in (kernel.persistent_warps, kernel.fc1_fallback_warps):
        stores.clear()
        for warp in range(warps):
            run(kernel, 0, 0, None, 0, None, 7, warp, 0, warps)
        assert sorted(stores) == list(range(0, 7 * kernel.intermediate_size * 2, 128 * 2))
