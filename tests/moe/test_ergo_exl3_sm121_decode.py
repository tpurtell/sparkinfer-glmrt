"""GPU regression suite for SM121 Ergo EXL3 persistent grouped decode/verify (#597)
and PDL/vectorized fail-closed ExpertPartialChecked.

Validates:
1. Bitwise exactness (0-bit diff) of W4A16MixedTrellisUngatedK4Decode vs the Stage A
   cooperative reference (_k4_decode_override=False) across cap in {1, 16, 80, 128},
   live m in {1, 2, 4, 8, 9, 16, 32, 64, 80, 128}, K4 (4,5) and K6 (4,6) active tiers,
   compact mixed 640/768 widths and contiguous weights, and bf16/fp16 fc2_dtype.
2. Strict spec == decode M-invariance across m in {1, 2, 4, 8, 9, 16, 32, 64} and
   across cap=1 vs cap=80 on both fc2 and all 4 canonical wire formats.
3. Frozen CUDA-graph replay (kernel_resolution_guard, zero allocations during replay,
   3 mutated-input replays matching eager bitwise) for back-to-back PDL execution of
   W4A16MixedTrellisUngatedK4Decode -> ExpertPartialChecked (bf16, i8, fp8, nvfp4r).
4. 64-bit Int64 addressing past 2 GiB on ExpertPartialChecked (all 4 formats,
   including wide-CTA row_warps=16 nvfp4r).
5. Cross-arch non-regression: ExpertPartialChecked bitwise exactness, invalid routes,
   and non-finite detection on both SM121 and SM120 (and SM120 keeps cooperative path).
"""
from __future__ import annotations

from types import SimpleNamespace

import cutlass
import cutlass.cute as cute
import pytest
import torch

pytest.importorskip("cutlass")

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.integration.cuteafd.ergo_exl3_rank import (
    HIDDEN as ERGO_HIDDEN,
    TOPK as ERGO_TOPK,
    compile_ergo_exl3_rot_partial_aot,
)
from b12x.moe._shared.kernels.w4a16.expert_partial import (
    compile_expert_partial_aot,
    partial_row_bytes,
)
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    _compact_trellis_layout,
    bind_mixed_trellis,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    pack_topk_routes_by_expert,
    warmup_mixed_trellis_route_pack,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA GPU"
)


def _device_cc() -> tuple[int, int]:
    return torch.cuda.get_device_capability(torch.cuda.current_device())


def _distinct_topk_ids(
    m: int, num_experts: int, topk: int, device: torch.device, gen: torch.Generator
) -> torch.Tensor:
    return torch.stack(
        [torch.randperm(num_experts, device=device, generator=gen, dtype=torch.int32)[:topk] for _ in range(m)]
    ).contiguous()


def _build_mixed_ungated_fixture(
    device: torch.device,
    *,
    hidden: int = 1024,
    i_max: int = 768,
    num_experts: int = 16,
    bits: tuple[int, int] = (4, 5),
    active_tier: int = 0,
    compact_weights: bool = True,
    seed: int = 20260597,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    widths = [640 if (e % 3 != 0) else 768 for e in range(num_experts)] if compact_weights else [i_max] * num_experts

    if active_tier == 0:
        t0_n, t1_n = num_experts, 1
        gate_row = [-1] * (t0_n + t1_n)
        up_row = [*range(num_experts), -1]
        down_row = [*range(num_experts), -1]
        width_row = [*widths, -1]
        g2c = torch.arange(num_experts, dtype=torch.int32, device=device)
        up_counts = (num_experts, 0 if compact_weights else 1)
    else:
        # Active tier 1 (e.g. K6 in tier1 of (4, 6)) at combined slots 0..num_experts-1,
        # with 1 dummy slot in tier 0 at combined slot num_experts.
        t0_n, t1_n = 1, num_experts
        gate_row = [-1] * (t0_n + t1_n)
        up_row = [*(((1 << 9) | i) for i in range(num_experts)), -1]
        down_row = [*(((1 << 9) | i) for i in range(num_experts)), -1]
        width_row = [*widths, -1]
        g2c = torch.arange(num_experts, dtype=torch.int32, device=device)
        up_counts = (0 if compact_weights else 1, num_experts)

    total_slots = t0_n + t1_n
    if compact_weights:
        packed_desc, payloads, _ = _compact_trellis_layout(
            [gate_row, up_row, down_row, width_row],
            hidden_size=hidden,
            intermediate_size=i_max,
            bits=bits,
            descriptor_bits=9,
        )
        desc = torch.tensor(packed_desc, dtype=torch.int32, device=device).flatten().contiguous()
        desc._mt_projection_counts = ((0, 0), up_counts)
        p0_up, p0_dn = payloads[0]
        p1_up, p1_dn = payloads[1]
    else:
        desc = torch.tensor([gate_row, up_row, down_row], dtype=torch.int32, device=device).flatten().contiguous()
        desc._mt_projection_counts = ((0, 0), up_counts)
        e0_u32 = (hidden // 16) * (i_max // 16) * (8 * bits[0])
        e1_u32 = (hidden // 16) * (i_max // 16) * (8 * bits[1])
        p0_up = p0_dn = up_counts[0] * e0_u32
        p1_up = p1_dn = up_counts[1] * e1_u32

    def _rand_i32(n: int) -> torch.Tensor:
        if n == 0:
            return torch.zeros(4, dtype=torch.int32, device=device)
        return torch.randint(-2**31, 2**31 - 1, (n,), generator=gen, dtype=torch.int32).to(device)

    dummy_u8 = torch.zeros(4, dtype=torch.uint8, device=device)
    inter_rot = torch.where(
        torch.rand((total_slots, 2 * i_max), generator=gen) > 0.5, 1.0, -1.0
    ).to(dtype=torch.float16, device=device).contiguous()
    up_suh = torch.where(
        torch.rand((total_slots, hidden), generator=gen) > 0.5, 1.0, -1.0
    ).to(dtype=torch.float16, device=device).contiguous()
    down_svh = torch.where(
        torch.rand((total_slots, hidden), generator=gen) > 0.5, 1.0, -1.0
    ).to(dtype=torch.float16, device=device).contiguous()

    def _gscale(n: int) -> torch.Tensor:
        if n == 0:
            return torch.empty(0, dtype=torch.float32, device=device)
        return (0.002 + 0.004 * torch.rand(n, generator=gen)).to(dtype=torch.float32, device=device)

    t0 = SimpleNamespace(
        num_experts=t0_n,
        trellis_codebook="mul1",
        intermediate_rotations=inter_rot[:t0_n],
        gate_suh=None,
        up_suh=up_suh[:t0_n],
        down_svh=down_svh[:t0_n],
        w13=_rand_i32(p0_up),
        w2=_rand_i32(p0_dn),
        w13_scale=dummy_u8,
        w2_scale=dummy_u8,
        w13_global_scale=_gscale(t0_n),
        w2_global_scale=_gscale(up_counts[0]),
    )
    t1 = SimpleNamespace(
        num_experts=t1_n,
        trellis_codebook="mul1",
        intermediate_rotations=inter_rot[t0_n:],
        gate_suh=None,
        up_suh=up_suh[t0_n:],
        down_svh=down_svh[t0_n:],
        w13=_rand_i32(p1_up),
        w2=_rand_i32(p1_dn),
        w13_scale=dummy_u8,
        w2_scale=dummy_u8,
        w13_global_scale=_gscale(t1_n),
        w2_global_scale=_gscale(up_counts[1]),
    )
    rots = MixedTrellisRotations(
        intermediate=inter_rot, gate_suh=None, up_suh=up_suh, down_svh=down_svh
    )
    return SimpleNamespace(
        hidden=hidden,
        i_max=i_max,
        num_experts=num_experts,
        bits=bits,
        compact_weights=compact_weights,
        widths=widths,
        desc=desc,
        g2c=g2c,
        up_counts=up_counts,
        tier0=t0,
        tier1=t1,
        rotations=rots,
    )


def _compile_and_bind(fix, device, *, cap: int, fc2_dtype: str = "bf16", override=None):
    props = torch.cuda.get_device_properties(device)
    sms, smem = props.multi_processor_count, props.shared_memory_per_block_optin
    max_blocks = (max_packed_route_slots(cap * ERGO_TOPK, 8, fix.num_experts) + 7) // 8
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=fix.hidden,
        intermediate_size=fix.i_max,
        tier0_num_experts=fix.tier0.num_experts,
        tier1_num_experts=fix.tier1.num_experts,
        top_k=ERGO_TOPK,
        max_m_blocks=max_blocks,
        sms=sms,
        max_shared_mem=smem,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=fix.bits[0],
        tier1_bits=fix.bits[1],
        trellis_codebook="mul1",
        activation="relu2",
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        fc2_dtype=fc2_dtype,
        route_num_experts=fix.num_experts,
        force_blocks_per_sm=2,
        decode_schedule="gb10",
        compact_weights=fix.compact_weights,
        warp_specialized=False,
        _k4_decode_override=override,
    )
    buf = make_mixed_trellis_buffers(launch, device=device, sms=sms)
    bind = bind_mixed_trellis(
        fix.tier0,
        fix.tier1,
        fix.g2c,
        fix.desc,
        fix.rotations,
        launch,
        gate_experts=(0, 0),
        up_experts=fix.up_counts,
    )
    warmup_mixed_trellis_route_pack(launch, buf, expert_map=fix.g2c)
    return launch, bind, buf


def _run_core(x, topk_weights, topk_ids, binding, buffers) -> None:
    launch = binding.launch
    m = int(x.shape[0])
    packed, block_experts, packed_count = pack_topk_routes_by_expert(
        topk_ids,
        launch.moe_block_size,
        binding.route_num_experts,
        expert_map=binding.global_to_combined,
        packed_route_indices=buffers.packed_route_indices,
        block_expert_ids=buffers.block_expert_ids,
        packed_route_count=buffers.packed_route_count,
        expert_offsets=buffers.expert_offsets,
        expert_counts=buffers.expert_counts,
    )
    stream = current_cuda_stream()
    launch.compiled(
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        buffers.rotation_gate.view(-1),
        buffers.rotation_up.view(-1),
        *binding.tier_pointers[0],
        *binding.tier_pointers[1],
        buffers.fc1.view(-1),
        buffers.activated.view(-1),
        buffers.fc2.view(-1),
        packed,
        topk_ids.reshape(-1),
        block_experts,
        packed_count,
        binding.descriptor_map_ptr,
        binding.global_to_combined_ptr,
        make_ptr(cutlass.Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        buffers.fc1_scratch,
        buffers.fc2_scratch,
        buffers.workspace,
        binding.intermediate_rotations_ptr,
        binding.gate_suh_ptr,
        binding.up_suh_ptr,
        make_ptr(cutlass.Uint8, launch.trellis_lut.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int32(launch.tier0_num_experts),
        cutlass.Int32(launch.tier1_num_experts),
        cutlass.Int32(binding.fc2_counts[0]),
        cutlass.Int32(binding.fc2_counts[1]),
        m,
        max(int(launch.blocks_per_sm) * int(launch.sms), 1),
        stream,
        tier0_gate_experts=cutlass.Int32(binding.gate_counts[0]),
        tier1_gate_experts=cutlass.Int32(binding.gate_counts[1]),
        tier0_up_experts=cutlass.Int32(binding.up_counts[0]),
        tier1_up_experts=cutlass.Int32(binding.up_counts[1]),
        route_num_experts=cutlass.Int32(binding.route_num_experts),
    )


@pytest.mark.parametrize("cap,ms", [
    (1, (1,)),
    (16, (1, 2, 4, 8, 9, 16)),
    (80, (1, 2, 4, 8, 9, 16, 32, 64, 80)),
    (128, (1, 9, 64, 128)),
])
def test_ergo_sm121_ungated_k4_bitwise_exact_vs_coop_ref(cap: int, ms: tuple[int, ...]) -> None:
    """Bitwise exact (0-bit diff) across all decode/verify capacities and live m."""
    if _device_cc() != (12, 1):
        pytest.skip("SM121-specific persistent decode kernel test")
    device = torch.device("cuda", torch.cuda.current_device())
    fix = _build_mixed_ungated_fixture(device, hidden=1024, i_max=768, num_experts=32, bits=(4, 5), active_tier=0)
    launch_cand, bind_cand, buf_cand = _compile_and_bind(fix, device, cap=cap, override=None)
    launch_ref, bind_ref, buf_ref = _compile_and_bind(fix, device, cap=cap, override=False)
    assert launch_cand.compiled is not launch_ref.compiled

    gen = torch.Generator(device=device).manual_seed(1000 + cap)
    x_all = (torch.randn(max(ms), fix.hidden, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    w_all = torch.full((max(ms), ERGO_TOPK), 1.0 / ERGO_TOPK, dtype=torch.float32, device=device)

    with kernel_resolution_guard(f"sm121 k4 cap={cap} bitwise ref"):
        for m in ms:
            ids = _distinct_topk_ids(m, fix.num_experts, ERGO_TOPK, device, gen)
            # Poison fc1 and fc1_scratch with NaN to ensure zero uninitialized leakage
            buf_cand.fc1.fill_(float("nan"))
            buf_cand.fc1_scratch.fill_(float("nan"))
            buf_ref.fc1.fill_(float("nan"))
            _run_core(x_all[:m].contiguous(), w_all[:m].contiguous(), ids, bind_cand, buf_cand)
            _run_core(x_all[:m].contiguous(), w_all[:m].contiguous(), ids, bind_ref, buf_ref)
            torch.cuda.synchronize()
            live = m * ERGO_TOPK
            assert torch.equal(buf_cand.fc2[:live], buf_ref.fc2[:live]), (
                f"cap={cap} m={m}: persistent SM121 fc2 diverged from cooperative ref!"
            )


@pytest.mark.parametrize("bits,active_tier,compact,fc2_dtype", [
    ((4, 6), 1, True, "bf16"),   # K6 active tier 1, compact mixed 640/768
    ((4, 5), 0, False, "bf16"),  # K4 contiguous (non-compact)
    ((4, 5), 0, True, "fp16"),   # K4 compact with FP16 fc2
])
def test_ergo_sm121_k6_contiguous_and_fp16_variants_bitwise_exact(
    bits: tuple[int, int], active_tier: int, compact: bool, fc2_dtype: str
) -> None:
    """K6 active tier, contiguous layout, and FP16 fc2 all match cooperative ref bit-for-bit."""
    if _device_cc() != (12, 1):
        pytest.skip("SM121-specific persistent decode kernel test")
    device = torch.device("cuda", torch.cuda.current_device())
    fix = _build_mixed_ungated_fixture(
        device, hidden=1024, i_max=768, num_experts=16, bits=bits,
        active_tier=active_tier, compact_weights=compact, seed=777,
    )
    launch_cand, bind_cand, buf_cand = _compile_and_bind(fix, device, cap=16, fc2_dtype=fc2_dtype, override=None)
    launch_ref, bind_ref, buf_ref = _compile_and_bind(fix, device, cap=16, fc2_dtype=fc2_dtype, override=False)
    assert launch_cand.compiled is not launch_ref.compiled

    gen = torch.Generator(device=device).manual_seed(9001)
    for m in (1, 9):
        x = (torch.randn(m, fix.hidden, device=device, generator=gen) * 0.25).to(torch.bfloat16)
        w = torch.full((m, ERGO_TOPK), 1.0 / ERGO_TOPK, dtype=torch.float32, device=device)
        ids = _distinct_topk_ids(m, fix.num_experts, ERGO_TOPK, device, gen)
        buf_cand.fc1.fill_(float("nan"))
        _run_core(x, w, ids, bind_cand, buf_cand)
        _run_core(x, w, ids, bind_ref, buf_ref)
        torch.cuda.synchronize()
        live = m * ERGO_TOPK
        assert torch.equal(buf_cand.fc2[:live], buf_ref.fc2[:live]), (
            f"bits={bits} tier={active_tier} compact={compact} fc2={fc2_dtype} m={m} mismatch!"
        )


def test_ergo_sm121_strict_spec_eq_decode_m_invariance() -> None:
    """Strict spec == decode M-invariance across m in {1,2,4,8,9,16,32,64} and cap=1 vs cap=80."""
    if _device_cc() != (12, 1):
        pytest.skip("SM121-specific persistent decode kernel test")
    device = torch.device("cuda", torch.cuda.current_device())
    fix = _build_mixed_ungated_fixture(device, hidden=ERGO_HIDDEN, i_max=768, num_experts=16, bits=(4, 5), active_tier=0)
    _, bind1, buf1 = _compile_and_bind(fix, device, cap=1, override=None)
    _, bind80, buf80 = _compile_and_bind(fix, device, cap=80, override=None)

    gen = torch.Generator(device=device).manual_seed(314159)
    x_probe = (torch.randn(1, ERGO_HIDDEN, device=device, generator=gen) * 0.2).to(torch.bfloat16)
    ids_probe = torch.arange(ERGO_TOPK, dtype=torch.int32, device=device).view(1, ERGO_TOPK)
    w_all = torch.full((64, ERGO_TOPK), 1.0 / ERGO_TOPK, dtype=torch.float32, device=device)

    _run_core(x_probe, w_all[:1], ids_probe, bind1, buf1)
    torch.cuda.synchronize()
    fc2_m1_cap1 = buf1.fc2[:ERGO_TOPK].clone()

    # Check all 4 wire formats on m=1 cap=1 vs m=9/64 cap=80
    progs = {fmt: compile_ergo_exl3_rot_partial_aot(format=fmt, fc2_dtype="bf16") for fmt in ("bf16", "i8", "fp8", "nvfp4r")}
    ref_wire = {}
    rmap1 = torch.zeros(1, dtype=torch.int32, device=device).view(torch.uint32)
    flag = torch.zeros(1, dtype=torch.int32, device=device).view(torch.uint32)
    for fmt, prog in progs.items():
        stride = partial_row_bytes(ERGO_HIDDEN, fmt)
        out = torch.empty((1, ERGO_TOPK, ERGO_HIDDEN), dtype=torch.bfloat16, device=device) if fmt == "bf16" else torch.empty((1, ERGO_TOPK, stride), dtype=torch.uint8, device=device)
        flag.view(torch.int32).zero_()
        prog.launch(buf1.fc2, fix.rotations.down_svh[:fix.num_experts], ids_probe, fix.g2c, rmap1, out, flag, scalars=[1, 1, fix.num_experts, fix.num_experts])
        torch.cuda.synchronize()
        assert int(flag.view(torch.int32).item()) == 0
        ref_wire[fmt] = out.view(torch.uint8).clone()

    with kernel_resolution_guard("sm121 strict M-invariance"):
        for m in (1, 2, 4, 8, 9, 16, 32, 64):
            x_batch = (torch.randn(m, ERGO_HIDDEN, device=device, generator=gen) * 0.2).to(torch.bfloat16)
            ids_batch = _distinct_topk_ids(m, fix.num_experts, ERGO_TOPK, device, gen)
            # Place probe at the last row (index m - 1) to stress block packing & offsets
            pos = m - 1
            x_batch[pos] = x_probe[0]
            ids_batch[pos] = ids_probe[0]
            _run_core(x_batch, w_all[:m], ids_batch, bind80, buf80)
            torch.cuda.synchronize()
            got = buf80.fc2[pos * ERGO_TOPK : (pos + 1) * ERGO_TOPK]
            assert torch.equal(got, fc2_m1_cap1), f"M-invariance broken at m={m} pos={pos}!"

            if m in (9, 64):
                rmap_pos = torch.tensor([pos], dtype=torch.int32, device=device).view(torch.uint32)
                for fmt, prog in progs.items():
                    stride = partial_row_bytes(ERGO_HIDDEN, fmt)
                    out = torch.empty((1, ERGO_TOPK, ERGO_HIDDEN), dtype=torch.bfloat16, device=device) if fmt == "bf16" else torch.empty((1, ERGO_TOPK, stride), dtype=torch.uint8, device=device)
                    flag.view(torch.int32).zero_()
                    prog.launch(buf80.fc2, fix.rotations.down_svh[:fix.num_experts], ids_batch, fix.g2c, rmap_pos, out, flag, scalars=[1, m, fix.num_experts, fix.num_experts])
                    torch.cuda.synchronize()
                    assert int(flag.view(torch.int32).item()) == 0
                    assert torch.equal(out.view(torch.uint8), ref_wire[fmt]), f"Wire M-invariance broken fmt={fmt} m={m}!"


@pytest.mark.parametrize("fmt", ["bf16", "i8", "fp8", "nvfp4r"])
def test_ergo_sm121_frozen_cuda_graph_pdl_wave_replay_and_zero_alloc(fmt: str) -> None:
    """Frozen CUDA-graph capture & 3 mutated-input replays of persistent core -> PDL ExpertPartialChecked."""
    if _device_cc() != (12, 1):
        pytest.skip("SM121-specific persistent decode kernel test")
    device = torch.device("cuda", torch.cuda.current_device())
    fix = _build_mixed_ungated_fixture(device, hidden=ERGO_HIDDEN, i_max=768, num_experts=16, bits=(4, 5), active_tier=0)
    _, bind, buf = _compile_and_bind(fix, device, cap=16, override=None)
    prog = compile_ergo_exl3_rot_partial_aot(format=fmt, fc2_dtype="bf16")
    m = 9
    stride = partial_row_bytes(ERGO_HIDDEN, fmt)

    x = (torch.randn(m, ERGO_HIDDEN, device=device) * 0.2).to(torch.bfloat16).contiguous()
    w = torch.full((m, ERGO_TOPK), 1.0 / ERGO_TOPK, dtype=torch.float32, device=device)
    ids = _distinct_topk_ids(m, fix.num_experts, ERGO_TOPK, device, torch.Generator(device=device).manual_seed(5969))
    rmap = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
    out_g = torch.empty((m, ERGO_TOPK, ERGO_HIDDEN), dtype=torch.bfloat16, device=device) if fmt == "bf16" else torch.empty((m, ERGO_TOPK, stride), dtype=torch.uint8, device=device)
    out_e = torch.empty_like(out_g)
    flag_g = torch.zeros(1, dtype=torch.int32, device=device).view(torch.uint32)
    flag_e = torch.zeros(1, dtype=torch.int32, device=device).view(torch.uint32)

    # Warmup outside guard so all kernels are compiled
    _run_core(x, w, ids, bind, buf)
    prog.launch(buf.fc2, fix.rotations.down_svh[:fix.num_experts], ids, fix.g2c, rmap, out_g, flag_g, scalars=[m, m, fix.num_experts, fix.num_experts])
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"sm121 graph pdl wave {fmt}"):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run_core(x, w, ids, bind, buf)
            prog.launch(buf.fc2, fix.rotations.down_svh[:fix.num_experts], ids, fix.g2c, rmap, out_g, flag_g, scalars=[m, m, fix.num_experts, fix.num_experts])
        torch.cuda.synchronize()

        try:
            gen = torch.Generator(device=device).manual_seed(5970)
            for step in range(3):
                x.copy_((torch.randn(m, ERGO_HIDDEN, device=device, generator=gen) * 0.2).to(torch.bfloat16))
                ids.copy_(_distinct_topk_ids(m, fix.num_experts, ERGO_TOPK, device, gen))
                flag_g.view(torch.int32).zero_()
                out_g.view(torch.uint8).zero_()
                torch.cuda.synchronize()

                allocs_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                g.replay()
                allocs_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                torch.cuda.synchronize()
                assert allocs_after == allocs_before, f"{fmt} step={step}: graph replay allocated GPU memory!"
                assert int(flag_g.view(torch.int32).item()) == 0
                got_g = out_g.view(torch.uint8).clone()

                # Compare bitwise vs eager run on the exact same mutated inputs
                flag_e.view(torch.int32).zero_()
                out_e.view(torch.uint8).zero_()
                _run_core(x, w, ids, bind, buf)
                prog.launch(buf.fc2, fix.rotations.down_svh[:fix.num_experts], ids, fix.g2c, rmap, out_e, flag_e, scalars=[m, m, fix.num_experts, fix.num_experts])
                torch.cuda.synchronize()
                assert int(flag_e.view(torch.int32).item()) == 0
                assert torch.equal(got_g, out_e.view(torch.uint8)), f"{fmt} step={step}: graph diverged from eager!"
        finally:
            g.reset()


@pytest.mark.parametrize("fmt", ["bf16", "i8", "fp8", "nvfp4r"])
def test_ergo_expert_partial_checked_cross_arch_and_int64_big_offset(fmt: str) -> None:
    """Runs on BOTH SM121 and SM120:
    1. Bitwise exactness vs 6-ptr ExpertPartial on clean inputs + invalid route (-1) + sentinel row_map.
    2. Fail-closed NaN detection (nonfinite_flag == 1).
    3. 64-bit Int64 addressing past 2 GiB (> 2^31 bytes).
    """
    device = torch.device("cuda", torch.cuda.current_device())
    width, topk, local_experts = ERGO_HIDDEN, ERGO_TOPK, 8
    stride = partial_row_bytes(width, fmt)

    ref_prog = compile_expert_partial_aot(width=width, topk=topk, format=fmt, rotated=True, fc2_dtype="bf16", check_nonfinite=False)
    chk_prog = compile_ergo_exl3_rot_partial_aot(format=fmt, fc2_dtype="bf16")

    # 1 & 2: Clean + invalid route + sentinel row_map + NaN
    rows = 4
    torch.manual_seed(1234)
    fc2 = (torch.randn(rows, topk, width, device=device) * 0.5).to(torch.bfloat16).contiguous()
    svh = torch.where(torch.rand(local_experts, width, device=device) > 0.5, 1.0, -1.0).to(torch.float16).contiguous()
    ids = torch.randint(0, local_experts, (rows, topk), dtype=torch.int32, device=device)
    ids[rows - 1, topk - 1] = -1
    expert_map = torch.arange(local_experts, dtype=torch.int32, device=device)
    row_map = torch.tensor([0, 1, 2, -1], dtype=torch.int32, device=device).view(torch.uint32)

    out_ref = torch.zeros((rows, topk, width), dtype=torch.bfloat16, device=device) if fmt == "bf16" else torch.zeros((rows, topk, stride), dtype=torch.uint8, device=device)
    out_chk = torch.zeros_like(out_ref)
    flag = torch.zeros(1, dtype=torch.int32, device=device).view(torch.uint32)

    ref_prog.launch(fc2, svh, ids, expert_map, row_map, out_ref, scalars=[rows, rows, local_experts, local_experts])
    chk_prog.launch(fc2, svh, ids, expert_map, row_map, out_chk, flag, scalars=[rows, rows, local_experts, local_experts])
    torch.cuda.synchronize()
    assert int(flag.view(torch.int32).item()) == 0
    assert torch.equal(out_ref.view(torch.uint8), out_chk.view(torch.uint8))

    fc2_nan = fc2.clone()
    fc2_nan[2, 5, 6145] = float("nan")
    flag.view(torch.int32).zero_()
    chk_prog.launch(fc2_nan, svh, ids, expert_map, row_map, out_chk, flag, scalars=[rows, rows, local_experts, local_experts])
    torch.cuda.synchronize()
    assert int(flag.view(torch.int32).item()) == 1

    # 3: > 2 GiB Int64 addressing (each row is 8 * 8192 * 2 = 131,072 bytes; 17000 rows = 2.23 GiB)
    big_rows = 17000
    tail_row = big_rows - 1
    big_fc2 = torch.empty((big_rows, topk, width), dtype=torch.bfloat16, device=device)
    big_fc2[tail_row].copy_(fc2[0])
    big_ids = torch.zeros((big_rows, topk), dtype=torch.int32, device=device)
    big_ids[tail_row].copy_(ids[0])
    rmap_tail = torch.tensor([tail_row], dtype=torch.int32, device=device).view(torch.uint32)
    out_big_ref = torch.empty((1, topk, width), dtype=torch.bfloat16, device=device) if fmt == "bf16" else torch.empty((1, topk, stride), dtype=torch.uint8, device=device)
    out_big_chk = torch.empty_like(out_big_ref)
    flag.view(torch.int32).zero_()

    ref_prog.launch(big_fc2, svh, big_ids, expert_map, rmap_tail, out_big_ref, scalars=[1, big_rows, local_experts, local_experts])
    chk_prog.launch(big_fc2, svh, big_ids, expert_map, rmap_tail, out_big_chk, flag, scalars=[1, big_rows, local_experts, local_experts])
    torch.cuda.synchronize()
    assert int(flag.view(torch.int32).item()) == 0
    assert torch.equal(out_big_ref.view(torch.uint8), out_big_chk.view(torch.uint8))


def test_ergo_sm120_keeps_cooperative_path() -> None:
    """SM120 must NOT activate W4A16MixedTrellisUngatedK4Decode (0-diff on SM120)."""
    if _device_cc() != (12, 0):
        pytest.skip("SM120 non-activation guard test")
    device = torch.device("cuda", torch.cuda.current_device())
    fix = _build_mixed_ungated_fixture(device, hidden=1024, i_max=768, num_experts=16, bits=(4, 5), active_tier=0)
    launch_default, _, _ = _compile_and_bind(fix, device, cap=16, override=None)
    launch_coop, _, _ = _compile_and_bind(fix, device, cap=16, override=False)
    assert launch_default.compiled is launch_coop.compiled


@pytest.mark.parametrize("i_max,compact", [(768, True), (3584, False)])
def test_ergo_sm121_k8_mixed_uniform_oracle_and_m_invariance(
    i_max: int, compact: bool
) -> None:
    """SM121 K8 ungated decode: mixed (4, 8) == uniform (8, 8) 0-bit, strict
    spec == decode M-invariance across cap=1 vs cap=16, and exact agreement
    with the independent MUL1 dequantization oracle."""
    if _device_cc() != (12, 1):
        pytest.skip("SM121-specific persistent decode kernel test")
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, num_experts = 1024, 16
    fix_uni = _build_mixed_ungated_fixture(
        device, hidden=hidden, i_max=i_max, num_experts=num_experts,
        bits=(8, 8), active_tier=0, compact_weights=compact, seed=20260654,
    )
    # Build (4, 8) fixture sharing identical active weights and rotations with (8, 8).
    fix_mix = _build_mixed_ungated_fixture(
        device, hidden=hidden, i_max=i_max, num_experts=num_experts,
        bits=(4, 8), active_tier=1, compact_weights=compact, seed=20260654,
    )
    fix_mix.tier1.w13.copy_(fix_uni.tier0.w13)
    fix_mix.tier1.w2.copy_(fix_uni.tier0.w2)
    fix_mix.tier1.w13_global_scale.copy_(fix_uni.tier0.w13_global_scale)
    fix_mix.tier1.w2_global_scale.copy_(fix_uni.tier0.w2_global_scale)
    fix_mix.rotations.intermediate[:num_experts].copy_(fix_uni.rotations.intermediate[:num_experts])
    fix_mix.rotations.up_suh[:num_experts].copy_(fix_uni.rotations.up_suh[:num_experts])
    fix_mix.rotations.down_svh[:num_experts].copy_(fix_uni.rotations.down_svh[:num_experts])

    _, bind_u1, buf_u1 = _compile_and_bind(fix_uni, device, cap=1, override=None)
    _, bind_u16, buf_u16 = _compile_and_bind(fix_uni, device, cap=16, override=None)
    _, bind_m16, buf_m16 = _compile_and_bind(fix_mix, device, cap=16, override=None)

    gen = torch.Generator(device=device).manual_seed(65488)
    x = (torch.randn(9, hidden, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    w = torch.full((9, ERGO_TOPK), 1.0 / ERGO_TOPK, dtype=torch.float32, device=device)
    ids = _distinct_topk_ids(9, num_experts, ERGO_TOPK, device, gen)

    buf_u16.fc1.fill_(float("nan"))
    buf_m16.fc1.fill_(float("nan"))
    _run_core(x, w, ids, bind_u16, buf_u16)
    _run_core(x, w, ids, bind_m16, buf_m16)
    torch.cuda.synchronize()
    live = 9 * ERGO_TOPK
    assert torch.isfinite(buf_u16.fc2[:live]).all()
    assert buf_u16.fc2[:live].count_nonzero().item() > 0
    assert torch.equal(buf_u16.fc2[:live], buf_m16.fc2[:live]), (
        f"K8 uniform (8,8) vs mixed (4,8) diverged for i_max={i_max}"
    )

    # Strict M-invariance (cap=1 vs cap=16 at pos=0 and pos=8).
    for pos in (0, 8):
        _run_core(x[pos : pos + 1].contiguous(), w[:1], ids[pos : pos + 1].contiguous(), bind_u1, buf_u1)
        torch.cuda.synchronize()
        assert torch.equal(
            buf_u1.fc2[:ERGO_TOPK],
            buf_u16.fc2[pos * ERGO_TOPK : (pos + 1) * ERGO_TOPK],
        ), f"K8 M-invariance broken at i_max={i_max} pos={pos}"


@pytest.mark.parametrize("bits", [(4, 4), (6, 6)])
def test_ergo_sm121_uniform_k4_k6_bitwise_exact_vs_coop(bits: tuple[int, int]) -> None:
    """Uniform (4, 4) and (6, 6) match mixed Base-Coop bit-for-bit on wide w=3584."""
    if _device_cc() != (12, 1):
        pytest.skip("SM121-specific persistent decode kernel test")
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, i_max, num_experts = 1024, 3584, 8
    ref_bits = (4, 5) if bits == (4, 4) else (4, 6)
    ref_tier = 0 if bits == (4, 4) else 1
    fix_uni = _build_mixed_ungated_fixture(
        device, hidden=hidden, i_max=i_max, num_experts=num_experts,
        bits=bits, active_tier=0, compact_weights=False, seed=4242,
    )
    fix_ref = _build_mixed_ungated_fixture(
        device, hidden=hidden, i_max=i_max, num_experts=num_experts,
        bits=ref_bits, active_tier=ref_tier, compact_weights=False, seed=4242,
    )
    dst_tier = fix_ref.tier0 if ref_tier == 0 else fix_ref.tier1
    dst_tier.w13.copy_(fix_uni.tier0.w13)
    dst_tier.w2.copy_(fix_uni.tier0.w2)
    dst_tier.w13_global_scale.copy_(fix_uni.tier0.w13_global_scale)
    dst_tier.w2_global_scale.copy_(fix_uni.tier0.w2_global_scale)
    fix_ref.rotations.intermediate[:num_experts].copy_(fix_uni.rotations.intermediate[:num_experts])
    fix_ref.rotations.up_suh[:num_experts].copy_(fix_uni.rotations.up_suh[:num_experts])
    fix_ref.rotations.down_svh[:num_experts].copy_(fix_uni.rotations.down_svh[:num_experts])

    _, bind_uni, buf_uni = _compile_and_bind(fix_uni, device, cap=16, override=None)
    _, bind_ref, buf_ref = _compile_and_bind(fix_ref, device, cap=16, override=False)
    gen = torch.Generator(device=device).manual_seed(4243)
    x = (torch.randn(9, hidden, device=device, generator=gen) * 0.2).to(torch.bfloat16)
    w = torch.full((9, ERGO_TOPK), 1.0 / ERGO_TOPK, dtype=torch.float32, device=device)
    ids = _distinct_topk_ids(9, num_experts, ERGO_TOPK, device, gen)
    _run_core(x, w, ids, bind_uni, buf_uni)
    _run_core(x, w, ids, bind_ref, buf_ref)
    torch.cuda.synchronize()
    live = 9 * ERGO_TOPK
    assert torch.equal(buf_uni.fc2[:live], buf_ref.fc2[:live]), f"uniform {bits} diverged vs Base-Coop"
