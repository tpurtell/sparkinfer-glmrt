"""GPU bitwise-exactness, graph-replay, and sanitizer tests for FITQ 2.0 N64-major routed experts (#1060).

Proves that ``tile_order="n64_major"`` matches ``tile_order="input_major"`` **bitwise**
(``torch.equal``) with zero extra resident weight memory across every routed FITQ 2.0
code on SM121/SM120 (``fq2``, ``fq2p5``, ``fq3``, ``fq3p5``, ``fq4``, ``fq4p5``, ``fq5``,
``fq6``), gated (``silu``) and ungated (``clamped_relu2``), FP16 and FP32 ``s_row``,
decode (cooperative, K4 persistent/non-persistent, SM120 decode), WS A16 (+ AF), and
WS A8 (+ shared FC1 rotation + row-addressed segments), plus frozen CUDA graph replay
with zero replay allocations.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR,
    FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_TILE_ORDER_N64_MAJOR,
    restage_fitq2_expert_n64_major,
)
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    fitq_row_scale_table,
    make_mixed_trellis_buffers,
    make_mixed_trellis_segment_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.trellis_codebooks import FITQ, trellis_tile_u32
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")


def _build_gated_pair(
    *,
    hidden: int,
    inter: int,
    experts: int,
    bits: tuple[int, int],
    tile: tuple[int, int, int, int],
    device: torch.device,
    seed: int,
    srow_bytes: int = 2,
    bcast_suh: bool = False,
    asymmetric: bool = False,
):
    """Build matched ``input_major`` and ``n64_major`` gated FITQ 2.0 tier fixtures from identical raw weights."""
    srow_dtype = torch.float32 if srow_bytes == 4 else torch.float16
    if asymmetric:
        # Distinct gate/up/down tier assignments (exercises projection-tight storage).
        assign_g = [0 if i < experts // 2 + 1 else 1 for i in range(experts)]
        assign_u = [0 if i < experts // 2 - 1 else 1 for i in range(experts)]
        assign_d = [i % 2 for i in range(experts)]
        g_counts = (sum(t == 0 for t in assign_g), sum(t == 1 for t in assign_g))
        u_counts = (sum(t == 0 for t in assign_u), sum(t == 1 for t in assign_u))
        d_counts = (sum(t == 0 for t in assign_d), sum(t == 1 for t in assign_d))
        slots = (max(g_counts[0], u_counts[0], d_counts[0]), max(g_counts[1], u_counts[1], d_counts[1]))
    else:
        c0 = experts // 2
        c1 = experts - c0
        assign_g = [i % 2 for i in range(experts)]
        assign_u = [(i + 1) % 2 for i in range(experts)]
        assign_d = [i % 2 for i in range(experts)]
        g_counts = u_counts = d_counts = slots = (c0, c1)

    mapping, desc = build_projection_tiered_maps(
        assign_g, assign_u, assign_d, tier_slots=slots, device=device
    )

    tiers_in = []
    tiers_n64 = []
    for t, b in enumerate(bits):
        gen = torch.Generator(device=device).manual_seed(seed + 100 * t)
        sc = lambda sh: (0.875 + 0.25 * torch.rand(sh, generator=gen, device=device)).to(torch.float16)
        sr = lambda sh: (0.25 + 1.5 * torch.rand(sh, generator=gen, device=device)).to(srow_dtype)
        gate_suh = sc((slots[t], hidden))
        up_suh = sc((slots[t], hidden))
        inter_rot = sc((slots[t], 3 * inter))
        down_svh = sc((slots[t], hidden))
        w13_srow = fitq_row_scale_table(
            [sr((inter,)) for _ in range(g_counts[t] + u_counts[t])],
            device=device,
            dtype=srow_dtype,
        )
        w2_srow = fitq_row_scale_table(
            [sr((hidden,)) for _ in range(d_counts[t])],
            device=device,
            dtype=srow_dtype,
        )
        common = dict(
            hidden_size=hidden,
            intermediate_size=inter,
            num_experts=slots[t],
            activation="silu",
            fc1_tile_n=tile[1],
            fc2_tile_n=tile[3],
            device=device,
            seed=seed + 10 * t,
            params_dtype=torch.float16,
            w13_layout="trellis_t256_proj",
            trellis_bits=b,
            codebook=FITQ,
            gate_suh=gate_suh,
            up_suh=up_suh,
            intermediate_rotations=inter_rot,
            down_svh=down_svh,
            tile_config=tile,
        )
        p_in = prepare_trellis256_moe_weights(**common, tile_order=FITQ2_TILE_ORDER_INPUT_MAJOR)
        p_n64 = prepare_trellis256_moe_weights(**common, tile_order=FITQ2_TILE_ORDER_N64_MAJOR)
        # Zero extra resident memory invariant!
        assert p_n64.w13.numel() == p_in.w13.numel()
        assert p_n64.w13.nbytes == p_in.w13.nbytes
        assert p_n64.w2.numel() == p_in.w2.numel()
        assert p_n64.w2.nbytes == p_in.w2.nbytes

        if asymmetric:
            # Slice projection-tight [gate_count + up_count] experts from [2, slots[t], ...].
            e_u32 = (hidden // 16) * (inter // 16) * trellis_tile_u32(b)
            plane_u32 = slots[t] * e_u32
            w13_in_tight = torch.cat(
                (p_in.w13[: g_counts[t] * e_u32], p_in.w13[plane_u32 : plane_u32 + u_counts[t] * e_u32])
            ).contiguous()
            w13_n64_tight = torch.cat(
                (p_n64.w13[: g_counts[t] * e_u32], p_n64.w13[plane_u32 : plane_u32 + u_counts[t] * e_u32])
            ).contiguous()
            w2_e_u32 = (inter // 16) * (hidden // 16) * trellis_tile_u32(b)
            w2_in_tight = p_in.w2[: d_counts[t] * w2_e_u32].contiguous()
            w2_n64_tight = p_n64.w2[: d_counts[t] * w2_e_u32].contiguous()
            p_in = replace(p_in, w13=w13_in_tight, w2=w2_in_tight, w13_global_scale=w13_srow, w2_global_scale=w2_srow)
            p_n64 = replace(p_n64, w13=w13_n64_tight, w2=w2_n64_tight, w13_global_scale=w13_srow, w2_global_scale=w2_srow)
        else:
            p_in = replace(p_in, w13_global_scale=w13_srow, w2_global_scale=w2_srow)
            p_n64 = replace(p_n64, w13_global_scale=w13_srow, w2_global_scale=w2_srow)
        tiers_in.append(p_in)
        tiers_n64.append(p_n64)

    g_suh = torch.cat([tiers_in[0].gate_suh, tiers_in[1].gate_suh]).contiguous()
    u_suh = torch.cat([tiers_in[0].up_suh, tiers_in[1].up_suh]).contiguous()
    if bcast_suh:
        g_suh = g_suh[:1].contiguous()
        u_suh = g_suh
    rots = MixedTrellisRotations(
        intermediate=torch.cat([tiers_in[0].intermediate_rotations, tiers_in[1].intermediate_rotations]).contiguous(),
        gate_suh=g_suh,
        up_suh=u_suh,
        down_svh=torch.cat([tiers_in[0].down_svh, tiers_in[1].down_svh]).contiguous(),
    )
    return tiers_in, tiers_n64, mapping, desc, rots, slots, g_counts, u_counts, d_counts


def _build_ungated_pair(
    *,
    hidden: int,
    inter: int,
    experts: int,
    bits: tuple[int, int],
    device: torch.device,
    seed: int,
    srow_bytes: int = 4,
    bcast_suh: bool = True,
):
    """Build matched ``input_major`` and ``n64_major`` ungated (``clamped_relu2``) FITQ 2.0 fixtures."""
    srow_dtype = torch.float32 if srow_bytes == 4 else torch.float16
    c0 = experts // 2
    c1 = experts - c0
    counts = (c0, c1)
    up_t = tuple(i % 2 for i in range(experts))
    dn_t = tuple((i + 1) % 2 for i in range(experts))
    mapping, desc = build_projection_tiered_maps(None, up_t, dn_t, tier_slots=counts, device=device)
    dummy = torch.zeros(4, dtype=torch.uint8, device=device)

    tiers_in = []
    tiers_n64 = []
    for t, b in enumerate(bits):
        gen = torch.Generator(device=device).manual_seed(seed + 100 * t)
        sr = lambda sh: (0.25 + 1.5 * torch.rand(sh, generator=gen, device=device)).to(srow_dtype)
        u32 = trellis_tile_u32(b)
        w13_4d = torch.randint(
            -2**31, 2**31 - 1, (counts[t], hidden // 16, inter // 16, u32),
            generator=gen, dtype=torch.int32, device=device,
        )
        w2_4d = torch.randint(
            -2**31, 2**31 - 1, (counts[t], inter // 16, hidden // 16, u32),
            generator=gen, dtype=torch.int32, device=device,
        )
        w13_n64 = restage_fitq2_expert_n64_major(w13_4d).reshape(-1)
        w2_n64 = restage_fitq2_expert_n64_major(w2_4d).reshape(-1)
        assert w13_n64.nbytes == w13_4d.nbytes and w2_n64.nbytes == w2_4d.nbytes
        w13_srow = fitq_row_scale_table([sr((inter,)) for _ in range(counts[t])], device=device, dtype=srow_dtype)
        w2_srow = fitq_row_scale_table([sr((hidden,)) for _ in range(counts[t])], device=device, dtype=srow_dtype)
        common_ns = dict(
            num_experts=counts[t], trellis_codebook=FITQ, trellis_bits=b,
            w13_scale=dummy, w2_scale=dummy,
            w13_global_scale=w13_srow, w2_global_scale=w2_srow,
        )
        tiers_in.append(SimpleNamespace(
            **common_ns, tile_order=FITQ2_TILE_ORDER_INPUT_MAJOR,
            w13=w13_4d.reshape(-1), w2=w2_4d.reshape(-1),
        ))
        tiers_n64.append(SimpleNamespace(
            **common_ns, tile_order=FITQ2_TILE_ORDER_N64_MAJOR,
            w13=w13_n64, w2=w2_n64,
        ))

    gen = torch.Generator(device=device).manual_seed(seed + 999)
    sgn = lambda sh: (torch.randint(0, 2, sh, generator=gen, device=device, dtype=torch.int32) * 2 - 1).to(torch.float16)
    rots = MixedTrellisRotations(
        intermediate=sgn((experts, 2 * inter)),
        gate_suh=None,
        up_suh=sgn((1 if bcast_suh else experts, hidden)),
        down_svh=sgn((experts, hidden)),
    )
    return tiers_in, tiers_n64, mapping, desc, rots, counts


def _compare_bitwise(
    *,
    hidden: int,
    inter: int,
    experts: int,
    top_k: int,
    bits: tuple[int, int],
    cap: int,
    lives: tuple[int, ...],
    block: int,
    tile: tuple[int, int, int, int],
    seed: int,
    srow_bytes: int = 2,
    activation: str = "silu",
    ws: bool = False,
    activations: str = "a16",
    ws_dynamic: bool = True,
    bcast_suh: bool = False,
    shared_rot: bool = False,
    direct_topk: bool = False,
    ws_row_addresses: bool = False,
    asymmetric: bool = False,
    graph_check: bool = False,
    sms_override: int | None = None,
    extra_compile_kw: dict | None = None,
):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    device_sms = int(props.multi_processor_count)
    sms = device_sms if sms_override is None else int(sms_override)
    smem = int(props.shared_memory_per_block_optin)
    is_ungated = activation == CLAMPED_RELU2

    if is_ungated:
        tiers_in, tiers_n64, mapping, desc, rots, counts = _build_ungated_pair(
            hidden=hidden, inter=inter, experts=experts, bits=bits,
            device=device, seed=seed, srow_bytes=srow_bytes, bcast_suh=bcast_suh,
        )
        bind_kw = dict(gate_experts=(0, 0), up_experts=counts)
    else:
        tiers_in, tiers_n64, mapping, desc, rots, counts, g_c, u_c, _d_c = _build_gated_pair(
            hidden=hidden, inter=inter, experts=experts, bits=bits, tile=tile,
            device=device, seed=seed, srow_bytes=srow_bytes, bcast_suh=bcast_suh,
            asymmetric=asymmetric,
        )
        bind_kw = dict(gate_experts=g_c, up_experts=u_c) if asymmetric else {}

    slots = max_packed_route_slots(cap * top_k, block, experts)
    kw = dict(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=counts[0],
        tier1_num_experts=counts[1],
        route_num_experts=experts,
        top_k=top_k,
        max_m_blocks=(slots + block - 1) // block,
        sms=sms,
        max_shared_mem=smem,
        force_tile_config=tile,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook=FITQ,
        moe_block_size=block,
        activation=activation,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        fitq_srow_bytes=srow_bytes,
        warp_specialized=ws,
        ws_dynamic_tiles=ws_dynamic if ws else False,
        activations=activations,
        broadcast_suh=bcast_suh,
        direct_topk_routes=direct_topk,
    )
    if shared_rot:
        kw["ws_shared_fc1_rotation"] = True
    if ws_row_addresses:
        kw["row_addresses"] = True
    if extra_compile_kw:
        kw.update(extra_compile_kw)

    launch_in = compile_mixed_trellis(**kw, tile_order=FITQ2_TILE_ORDER_INPUT_MAJOR)
    launch_n64 = compile_mixed_trellis(**kw, tile_order=FITQ2_TILE_ORDER_N64_MAJOR)
    assert launch_in.tile_order == FITQ2_TILE_ORDER_INPUT_MAJOR
    assert launch_n64.tile_order == FITQ2_TILE_ORDER_N64_MAJOR
    assert launch_in.fitq2_routed_layout == FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
    assert launch_n64.fitq2_routed_layout == FITQ2_ROUTED_LAYOUT_N64_MAJOR

    binding_in = bind_mixed_trellis(tiers_in[0], tiers_in[1], mapping, desc, rots, launch_in, **bind_kw)
    binding_n64 = bind_mixed_trellis(tiers_n64[0], tiers_n64[1], mapping, desc, rots, launch_n64, **bind_kw)
    bufs_in = make_mixed_trellis_buffers(launch_in, device=device, sms=device_sms)
    bufs_n64 = make_mixed_trellis_buffers(launch_n64, device=device, sms=device_sms)

    gen = torch.Generator(device="cpu").manual_seed(seed + 777 + cap)
    x = (torch.randn((cap, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    w = torch.softmax(torch.randn((cap, top_k), generator=gen), dim=-1).to(device)

    outs_in = {}
    outs_n64 = {}
    for r in lives:
        bufs_in.output.fill_(float("nan"))
        bufs_n64.output.fill_(float("nan"))
        out_in = run_bound_mixed_trellis(x[:r], w[:r], ids[:r], binding_in, bufs_in).clone()
        out_n64 = run_bound_mixed_trellis(x[:r], w[:r], ids[:r], binding_n64, bufs_n64).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_n64).all(), f"non-finite n64_major output for r={r}"
        assert out_n64.count_nonzero().item() > 0, f"all-zero n64_major output for r={r}"
        assert torch.equal(out_n64, out_in), (
            f"bitwise mismatch bits={bits} r={r} max_abs="
            f"{(out_n64.float() - out_in.float()).abs().max().item()}"
        )
        outs_in[r] = out_in
        outs_n64[r] = out_n64

    if graph_check:
        # Frozen kernel resolution across multiple live counts + CUDA graph replay with 0 allocations.
        with kernel_resolution_guard(f"n64_major_live_{bits}"):
            for r in lives:
                bufs_n64.output.fill_(float("nan"))
                out_r = run_bound_mixed_trellis(x[:r], w[:r], ids[:r], binding_n64, bufs_n64).clone()
                torch.cuda.synchronize(device)
                assert torch.equal(out_r, outs_in[r])

        r = lives[-1]
        g = torch.cuda.CUDAGraph()
        with kernel_resolution_guard(f"n64_major_graph_{bits}"), torch.cuda.graph(g):
            run_bound_mixed_trellis(x[:r], w[:r], ids[:r], binding_n64, bufs_n64)
        bufs_n64.output.fill_(float("nan"))
        before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
        g.replay()
        torch.cuda.synchronize(device)
        after = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
        assert after == before, f"n64_major graph replay allocated {after - before} bytes"
        assert torch.equal(bufs_n64.output[:r], outs_in[r])
        g.reset()


@pytest.mark.parametrize(
    "bits",
    [
        pytest.param((20050, 20075), id="fq0p5_fq0p75"),
        pytest.param((20100, 20125), id="fq1_fq1p25"),
        pytest.param((20150, 20175), id="fq1p5_fq1p75"),
        pytest.param((20175, 1046), id="fq1p75_fq6"),
        pytest.param((2020, 2030), id="fq2_fq3"),
        pytest.param((10325, 10235), id="fq2p5_fq3p5"),
        pytest.param((4, 1046), id="fq4_fq6"),
        pytest.param((10345, 1035), id="fq4p5_fq5"),
    ],
)
@pytest.mark.parametrize("srow_bytes", [2, 4], ids=["srow2", "srow4"])
def test_fitq2_n64_major_decode_all_codes_bitwise(bits, srow_bytes):
    """Bitwise equality across ALL 14 routed FITQ 2.0 codes (fq0p5..fq6) in decode (m=1, 4, 16, 64)."""
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=bits,
        cap=64, lives=(1, 4, 16, 64), block=8, tile=(64, 128, 64, 128),
        seed=1060_100 + bits[0] + srow_bytes, srow_bytes=srow_bytes,
    )


@pytest.mark.parametrize(
    "bits",
    [
        pytest.param((20050, 20075), id="fq0p5_fq0p75"),
        pytest.param((20100, 20125), id="fq1_fq1p25"),
        pytest.param((20150, 20175), id="fq1p5_fq1p75"),
        pytest.param((2020, 2030), id="fq2_fq3"),
        pytest.param((10325, 10235), id="fq2p5_fq3p5"),
        pytest.param((4, 1046), id="fq4_fq6"),
    ],
)
def test_fitq2_n64_major_routed_a8_decode_all_codes_bitwise(bits):
    """Bitwise equality for opt-in routed INT8 decode (W4A16MixedTrellisFitqA8Decode) across fq0p5..fq6."""
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=bits,
        cap=64, lives=(1, 8, 64), block=8, tile=(64, 128, 64, 128),
        seed=1060_180 + bits[0], srow_bytes=4,
        ws=False, activations="a8",
        extra_compile_kw=dict(a8_decode=True),
        graph_check=(bits in ((20150, 20175), (4, 1046))),
    )


def test_fitq2_n64_major_decode_k4_persistent_nonpersistent_and_direct_routes():
    """Exercises SM121 K4 persistent (m=1, 8, tile_n=64), non-persistent (m=16, 64, tile_n=64/128),
    cooperative tile_k=128 / tile_n=256, direct_topk_routes, L2 prefetch/evict, and asymmetric tiers."""
    # Persistent K4 decode on SM121 (H=2048, I=512, m=8) + graph replay.
    _compare_bitwise(
        hidden=2048, inter=512, experts=16, top_k=4, bits=(4, 1046),
        cap=8, lives=(1, 3, 8), block=8, tile=(64, 256, 64, 256),
        seed=1060_201, srow_bytes=4, graph_check=True,
    )
    # Non-persistent K4 decode on SM121 (m=64, tile_n=128 & 256) + asymmetric gate/up tier counts.
    _compare_bitwise(
        hidden=2048, inter=512, experts=16, top_k=4, bits=(4, 1046),
        cap=64, lives=(16, 64), block=8, tile=(64, 256, 64, 256),
        seed=1060_202, srow_bytes=2, asymmetric=True,
    )
    # Cooperative decode with tile_k=128, tile_n=128, direct_topk_routes=True, L2 evict-first.
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=(2030, 4),
        cap=1, lives=(1,), block=8, tile=(128, 128, 128, 128),
        seed=1060_203, srow_bytes=4, direct_topk=True,
        extra_compile_kw=dict(decode_schedule="l2=2"),
    )
    # Cooperative decode with L2 evict-first + L2 prefetch (_prefetch_tile_b_l2).
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=(2020, 2030),
        cap=8, lives=(1, 8), block=8, tile=(64, 128, 64, 128),
        seed=1060_204, srow_bytes=4,
        extra_compile_kw=dict(decode_schedule="l2=2,pf1=1,pf2=1,pdl=1"),
    )


@pytest.mark.parametrize(
    "bits",
    [
        pytest.param((20050, 20075), id="fq0p5_fq0p75"),
        pytest.param((20100, 20125), id="fq1_fq1p25"),
        pytest.param((20150, 20175), id="fq1p5_fq1p75"),
        pytest.param((20175, 1046), id="fq1p75_fq6"),
        pytest.param((2020, 2030), id="fq2_fq3"),
        pytest.param((10325, 10235), id="fq2p5_fq3p5"),
        pytest.param((4, 1046), id="fq4_fq6"),
        pytest.param((10345, 1035), id="fq4p5_fq5"),
    ],
)
def test_fitq2_n64_major_ws_a16_all_codes_bitwise(bits):
    """Bitwise equality across ALL 14 routed FITQ 2.0 codes (fq0p5..fq6) in WS A16 prefill (incl. SM121 AF)."""
    _compare_bitwise(
        hidden=1024, inter=512, experts=16, top_k=4, bits=bits,
        cap=128, lives=(17, 128), block=64, tile=(64, 256, 64, 256),
        seed=1060_300 + bits[0], srow_bytes=4, ws=True, activations="a16",
        graph_check=(bits in ((20150, 20175), (4, 1046))),
    )


def test_fitq2_n64_major_ws_a16_static_and_tile128():
    """WS A16 static claims (ws_dynamic=False) and tile_n=128 with non-64B-multiple fq2p5/fq3p5."""
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=(10325, 10235),
        cap=128, lives=(17, 128), block=64, tile=(64, 128, 64, 128),
        seed=1060_350, srow_bytes=2, ws=True, ws_dynamic=False, activations="a16",
    )


@pytest.mark.parametrize(
    "bits",
    [
        pytest.param((20050, 20075), id="fq0p5_fq0p75"),
        pytest.param((20100, 20125), id="fq1_fq1p25"),
        pytest.param((20150, 20175), id="fq1p5_fq1p75"),
        pytest.param((20175, 1046), id="fq1p75_fq6"),
        pytest.param((2020, 2030), id="fq2_fq3"),
        pytest.param((10325, 10235), id="fq2p5_fq3p5"),
        pytest.param((4, 1046), id="fq4_fq6"),
        pytest.param((10345, 1035), id="fq4p5_fq5"),
    ],
)
def test_fitq2_n64_major_ws_a8_all_codes_bitwise(bits):
    """Bitwise equality across ALL 14 routed FITQ 2.0 codes (fq0p5..fq6) in fused WS A8 prefill (+ graph replay)."""
    _compare_bitwise(
        hidden=1024, inter=512, experts=16, top_k=4, bits=bits,
        cap=256, lives=(17, 129, 256), block=64, tile=(64, 256, 64, 256),
        seed=1060_400 + bits[0], srow_bytes=4, ws=True, activations="a8",
        bcast_suh=True, shared_rot=True,
        graph_check=(bits in ((20150, 20175), (4, 1046), (10325, 10235))),
    )


def test_fitq2_n64_major_ws_a8_own_suh_and_segments():
    """Fused WS A8 with per-expert SUH (shared_rot=False) and row-addressed segments kernel."""
    _compare_bitwise(
        hidden=1024, inter=512, experts=16, top_k=4, bits=(4, 1046),
        cap=128, lives=(17, 128), block=64, tile=(64, 256, 64, 256),
        seed=1060_450, srow_bytes=4, ws=True, activations="a8",
        bcast_suh=False, shared_rot=False,
    )
    # Row-addressed segments kernel (FitqMixedTrellisWSA8SegmentsKernel): bitwise match input_major vs n64_major.
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    hidden, inter, experts, top_k, cap = 1024, 512, 16, 4, 128
    tile = (64, 256, 64, 256)
    tiers_in, tiers_n64, mapping, desc, rots, counts, *_ = _build_gated_pair(
        hidden=hidden, inter=inter, experts=experts, bits=(4, 1046), tile=tile,
        device=device, seed=1060_451, srow_bytes=4, bcast_suh=True,
    )
    slots = max_packed_route_slots(cap * top_k, 64, experts)
    kw = dict(
        size_m=cap, hidden_size=hidden, intermediate_size=inter,
        tier0_num_experts=counts[0], tier1_num_experts=counts[1], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + 63) // 64, sms=sms, max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile, tier0_bits=4, tier1_bits=1046, trellis_codebook=FITQ, moe_block_size=64,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", fitq_srow_bytes=4,
        warp_specialized=True, ws_dynamic_tiles=True, activations="a8",
        broadcast_suh=True, ws_shared_fc1_rotation=True, row_addresses=True,
    )
    launch_in = compile_mixed_trellis(**kw, tile_order=FITQ2_TILE_ORDER_INPUT_MAJOR)
    launch_n64 = compile_mixed_trellis(**kw, tile_order=FITQ2_TILE_ORDER_N64_MAJOR)
    bind_in = bind_mixed_trellis(tiers_in[0], tiers_in[1], mapping, desc, rots, launch_in)
    bind_n64 = bind_mixed_trellis(tiers_n64[0], tiers_n64[1], mapping, desc, rots, launch_n64)

    gen = torch.Generator(device="cpu").manual_seed(1060_451)
    x = (torch.randn((cap, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:top_k] for _ in range(cap)]).to(
        device=device, dtype=torch.int32
    )
    w = torch.softmax(torch.randn((cap, top_k), generator=gen), dim=-1).to(device)
    out_in = torch.full((cap, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    out_n64 = torch.full((cap, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    in_addrs = (x.data_ptr() + torch.arange(cap, device=device) * hidden * 2).to(torch.int64)
    buf_in = make_mixed_trellis_segment_buffers(launch_in, rows=cap, device=device, sms=sms)
    buf_n64 = make_mixed_trellis_segment_buffers(launch_n64, rows=cap, device=device, sms=sms)
    buf_in.output.copy_((out_in.data_ptr() + torch.arange(cap, device=device) * hidden * 2).to(torch.int64))
    buf_n64.output.copy_((out_n64.data_ptr() + torch.arange(cap, device=device) * hidden * 2).to(torch.int64))
    run_bound_mixed_trellis(in_addrs, w, ids, bind_in, buf_in)
    run_bound_mixed_trellis(in_addrs, w, ids, bind_n64, buf_n64)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_n64).all() and out_n64.count_nonzero().item() > 0
    assert torch.equal(out_n64, out_in)


@pytest.mark.parametrize("mode", ["dec", "a16", "a8"])
def test_fitq2_n64_major_ungated_clamped_relu2_bitwise(mode):
    """Ungated NemoChonk clamped_relu2 (fq2p5 + fq3p5, FP32 s_row) across decode, WS A16, WS A8."""
    ws = mode != "dec"
    act = "a8" if mode == "a8" else "a16"
    block = 64 if ws else 8
    cap = 128 if ws else 16
    lives = (17, 128) if ws else (1, 16)
    _compare_bitwise(
        hidden=768, inter=1024, experts=8, top_k=4, bits=(10325, 10235),
        cap=cap, lives=lives, block=block, tile=(64, 256, 64, 256),
        seed=1060_500 + hash(mode) % 97, srow_bytes=4,
        activation=CLAMPED_RELU2, ws=ws, activations=act,
        bcast_suh=(mode != "a16"), graph_check=(mode == "a8"),
    )


def test_fitq2_n64_major_gpu_bind_mismatch_fails_closed():
    """Binding an input_major tier to an n64_major launch (or vice versa) fails closed on GPU."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    tile = (64, 128, 64, 128)
    tiers_in, tiers_n64, mapping, desc, rots, counts, *_ = _build_gated_pair(
        hidden=512, inter=256, experts=8, bits=(4, 1046), tile=tile,
        device=device, seed=1060_600, srow_bytes=4,
    )
    slots = max_packed_route_slots(8 * 2, 8, 8)
    kw = dict(
        size_m=8, hidden_size=512, intermediate_size=256,
        tier0_num_experts=counts[0], tier1_num_experts=counts[1], route_num_experts=8, top_k=2,
        max_m_blocks=(slots + 7) // 8, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile,
        tier0_bits=4, tier1_bits=1046, trellis_codebook=FITQ, moe_block_size=8,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", fitq_srow_bytes=4,
    )
    launch_in = compile_mixed_trellis(**kw, tile_order=FITQ2_TILE_ORDER_INPUT_MAJOR)
    launch_n64 = compile_mixed_trellis(**kw, tile_order=FITQ2_TILE_ORDER_N64_MAJOR)
    with pytest.raises(ValueError, match="tile_order"):
        bind_mixed_trellis(tiers_in[0], tiers_n64[1], mapping, desc, rots, launch_n64)
    with pytest.raises(ValueError, match="tile_order"):
        bind_mixed_trellis(tiers_n64[0], tiers_in[1], mapping, desc, rots, launch_in)


def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 0)


def _record_kernel_inits(monkeypatch, cls):
    """Record instantiated objects of ``cls`` (subclasses included) for SM120 dispatch verification."""
    instances = []
    orig_init = cls.__init__

    def _wrapped(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        instances.append(self)

    monkeypatch.setattr(cls, "__init__", _wrapped)
    return instances


@pytest.mark.parametrize(
    ("mode", "bits", "expected_sm120_cls"),
    [
        pytest.param("dec", (2020, 2030), "W4A16MixedTrellisSM120FitqDecode", id="dec_fq2_fq3"),
        pytest.param("dec", (2030, 4), "W4A16MixedTrellisSM120FitqDecode", id="dec_fq3_fq4"),
        pytest.param("dec", (20175, 2030), "W4A16MixedTrellisSM120FitqLowDecode", id="dec_fq1p75_fq3"),
        pytest.param("dec", (4, 1046), "W4A16MixedTrellisSM120K4Decode", id="dec_fq4_fq6"),
        pytest.param("wsa16", (20175, 2030), "W4A16MixedTrellisWSKernel", id="wsa16_fq1p75_fq3"),
        pytest.param("wsa8", (2020, 2030), "FitqMixedTrellisSM120WSA8Kernel", id="wsa8_fq2_fq3"),
        pytest.param("wsa8", (20175, 2030), "FitqMixedTrellisSM120LowWSA8Kernel", id="wsa8_fq1p75_fq3"),
    ],
)
def test_fitq2_n64_major_non_pow2_production_shape_h5120_i1152(mode, bits, expected_sm120_cls, monkeypatch):
    """Production shape with non-power-of-two N64 group counts (H=5120 -> 80 groups, I=1152 -> 18 groups)
    across SM120 dedicated decode, low-bit decode, K4 decode, WS A16, and SM120 WS A8."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt_mod

    seen = _record_kernel_inits(monkeypatch, mt_mod.W4A16MixedTrellisKernel)
    ws = mode != "dec"
    act = "a8" if mode == "wsa8" else "a16"
    block = 64 if ws else 8
    cap = 128 if ws else 16
    lives = (17, 128) if ws else (1, 4, 16)
    tile = (64, 128, 64, 256) if ws else (64, 128, 64, 128)
    _compare_bitwise(
        hidden=5120, inter=1152, experts=8, top_k=4, bits=bits,
        cap=cap, lives=lives, block=block, tile=tile,
        seed=1060_700 + bits[0] + (1 if ws else 0) + (2 if act == "a8" else 0),
        srow_bytes=4, ws=ws, activations=act,
        bcast_suh=False, shared_rot=False,
        graph_check=(mode in ("dec", "wsa8") and bits in ((20175, 2030), (4, 1046))),
    )
    if _is_sm120() and seen:
        n64_names = [type(k).__name__ for k in seen if getattr(k, "fitq_n64_major", False)]
        assert expected_sm120_cls in n64_names, (mode, bits, expected_sm120_cls, n64_names)


@pytest.mark.parametrize(
    "bits",
    [
        pytest.param((20075, 2030), id="fq0p75_fq3"),
        pytest.param((20125, 4), id="fq1p25_fq4"),
        pytest.param((20175, 1046), id="fq1p75_fq6"),
    ],
)
@pytest.mark.parametrize("fallback", [False, True], ids=["persistent", "fallback_n128"])
def test_fitq2_n64_major_sm120_lowbit_decode_copy_plans(bits, fallback, monkeypatch):
    """Exercises SM120 ``W4A16MixedTrellisSM120FitqLowDecode`` for non-64B-multiple lowbit copy plans
    (fq0p75=96B, fq1p25=160B, fq1p75=224B) in BOTH persistent (N64/N32) and fallback N128 modes."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt_mod

    seen = _record_kernel_inits(monkeypatch, mt_mod.W4A16MixedTrellisKernel)
    # sms_override=4 forces max_m_blocks + 4 > 4 * sms -> multi-kernel N128 fallback (_b_slab_setup).
    cap = 32 if fallback else 1
    lives = (7, 32) if fallback else (1,)
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=bits,
        cap=cap, lives=lives, block=8, tile=(64, 128, 64, 128),
        seed=1060_750 + bits[0] + (50 if fallback else 0),
        srow_bytes=4, sms_override=(4 if fallback else None),
    )
    if _is_sm120() and seen:
        n64_names = [type(k).__name__ for k in seen if getattr(k, "fitq_n64_major", False)]
        assert "W4A16MixedTrellisSM120FitqLowDecode" in n64_names, (bits, fallback, n64_names)


@pytest.mark.parametrize(
    ("bits", "expected_sm120_cls"),
    [
        pytest.param((2020, 2030), "W4A16MixedTrellisSM120FitqDecode", id="q_fallback_fq2_fq3"),
        pytest.param((2030, 4), "W4A16MixedTrellisSM120FitqDecode", id="q_fallback_fq3_fq4"),
        pytest.param((4, 1046), "W4A16MixedTrellisSM120K4Decode", id="k4_fallback_fq4_fq6"),
    ],
)
def test_fitq2_n64_major_sm120_decode_fallback_n128_and_narrow_t4(bits, expected_sm120_cls, monkeypatch):
    """Exercises SM120 fallback N128 path (``_b_slab_setup`` / ``_hoist_b_slab_offsets`` with tile_n=128)
    and narrow_t4 persistent tile_n=32 path at m=1."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt_mod

    seen = _record_kernel_inits(monkeypatch, mt_mod.W4A16MixedTrellisKernel)
    # 1) Fallback N128 (sms=4 forces max_m_blocks + 4 > 4 * sms).
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=bits,
        cap=32, lives=(5, 32), block=8, tile=(64, 128, 64, 128),
        seed=1060_800 + bits[0], srow_bytes=4, sms_override=4,
    )
    # 2) Persistent m=1 (exercises narrow_t4 tile_n=32 for (2030, 4) and (4, 1046)).
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=bits,
        cap=1, lives=(1,), block=8, tile=(64, 128, 64, 128),
        seed=1060_810 + bits[0], srow_bytes=4,
    )
    if _is_sm120() and seen:
        n64_names = [type(k).__name__ for k in seen if getattr(k, "fitq_n64_major", False)]
        assert expected_sm120_cls in n64_names, (bits, expected_sm120_cls, n64_names)


@pytest.mark.parametrize(
    "bits",
    [
        pytest.param((20075, 2030), id="fq0p75_fq3"),
        pytest.param((20125, 4), id="fq1p25_fq4"),
        pytest.param((20175, 1046), id="fq1p75_fq6"),
    ],
)
def test_fitq2_n64_major_sm120_lowbit_ws_a8(bits, monkeypatch):
    """Exercises SM120 ``FitqMixedTrellisSM120LowWSA8Kernel`` (shared_rot=False) for fq0p75/fq1p25/fq1p75."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt_mod

    seen = _record_kernel_inits(monkeypatch, mt_mod.W4A16MixedTrellisKernel)
    _compare_bitwise(
        hidden=1024, inter=512, experts=16, top_k=4, bits=bits,
        cap=128, lives=(17, 128), block=64, tile=(64, 256, 64, 256),
        seed=1060_850 + bits[0], srow_bytes=4, ws=True, activations="a8",
        bcast_suh=False, shared_rot=False,
    )
    if _is_sm120() and seen:
        n64_names = [type(k).__name__ for k in seen if getattr(k, "fitq_n64_major", False)]
        assert "FitqMixedTrellisSM120LowWSA8Kernel" in n64_names, (bits, n64_names)


def test_fitq2_n64_major_sm120_ws_a8_coop_fc2_and_m128(monkeypatch):
    """Exercises SM120 ``CoopSM120A8Mixin`` (ws_coop_fc2) and ``CoopSM120M128A8Mixin`` (ws_m128_fc1 + ws_m128_fc2)."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt_mod

    # 1) SM120 Coop FC2 (size_m=1024, non-long_sm120 shape -> ws_coop_fc2=True, ws_m128=False).
    seen_coop = _record_kernel_inits(monkeypatch, mt_mod.W4A16MixedTrellisKernel)
    _compare_bitwise(
        hidden=512, inter=256, experts=16, top_k=4, bits=(2020, 2030),
        cap=1024, lives=(64, 1024), block=64, tile=(64, 128, 64, 128),
        seed=1060_900, srow_bytes=4, ws=True, activations="a8",
        bcast_suh=False, shared_rot=False,
    )
    if _is_sm120() and seen_coop:
        n64_coop = [k for k in seen_coop if getattr(k, "fitq_n64_major", False)]
        assert any(type(k).__name__ == "FitqMixedTrellisSM120WSA8Kernel" and k.ws_coop_fc2 for k in n64_coop), [
            (type(k).__name__, getattr(k, "ws_coop_fc2", None)) for k in n64_coop
        ]

    # 2) SM120 M128 FC1 + FC2 (long_sm120 shape H=2048, I=512, top_k=8, cap=1024, avg_routes=512 >= 256).
    for bits in ((4, 1046), (2020, 2030)):
        seen_m128 = _record_kernel_inits(monkeypatch, mt_mod.W4A16MixedTrellisKernel)
        _compare_bitwise(
            hidden=2048, inter=512, experts=16, top_k=8, bits=bits,
            cap=1024, lives=(64, 1024), block=64, tile=(64, 256, 64, 256),
            seed=1060_910 + bits[0], srow_bytes=4, ws=True, activations="a8",
            bcast_suh=False, shared_rot=False,
            graph_check=(bits == (4, 1046)),
        )
        if _is_sm120() and seen_m128:
            n64_m128 = [k for k in seen_m128 if getattr(k, "fitq_n64_major", False)]
            assert any(getattr(k, "ws_m128_fc1", False) and getattr(k, "ws_m128_fc2", False) for k in n64_m128), [
                (type(k).__name__, getattr(k, "ws_m128_fc1", None), getattr(k, "ws_m128_fc2", None))
                for k in n64_m128
            ]
