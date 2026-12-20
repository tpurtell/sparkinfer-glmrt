"""FITQ 2.0 routed experts in the cooperative and warp-specialized mixed Trellis kernels, bitwise.

The oracle decodes every expert projection on the CPU with the independent
FITQ 2.0 reference (``tests._reference.fitq2_trellis``: planar U32 ``[C][F]``,
row-major tiles, exact integer fragments ``2q - 2*centre`` / ``q - 120`` and
FP32 row factor ``fp32(s_row) * unit / 2`` / ``fp32(s_row) * unit``). Its GEMMs
accumulate those fragments in Option-C MMA order, multiply each FP32 column by
its row factor and round to FP16, then run the same intermediate and output
rotations as the MCG/MUL1 oracle.
"""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32
import numpy as np
import pytest
import torch

from b12x._lib.intrinsics import f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    fitq_row_scale_table,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from tests._reference import fitq2_lowbit as lowref
from tests._reference import fitq2_trellis as ref2
from tests.moe.test_mul1_routed_experts import (
    _pack_half2_u32,
    _run_exact_fc2_rot_f32,
    _run_exact_had128_f32,
    _run_exact_inter_rot_act_f16,
    _sm12x_available,
    assert_bitwise_equal,
)

CODES = {2020: "fitq_fq2", 2030: "fitq_fq3",
         10325: "fitq_q3k2p5", 10235: "fitq_q2k3p5", 10345: "fitq_q3k4p5", 1035: "fitq_q3k5",
         4: "fitq_t4", 1046: "fitq_q4k6"}
FITQ2_NAMES = {
    2020: "fq2", 10325: "fq2p5", 2030: "fq3", 10235: "fq3p5",
    4: "fq4", 10345: "fq4p5", 1035: "fq5", 1046: "fq6",
}
# Codes below 2 bits (#1052): markers 20000 + 100K (FORMAT_2_DEV.md section 2), decoded by tests/_reference/fitq2_lowbit.py.
LOW_MARKERS = {20050: "fq0p5", 20075: "fq0p75", 20100: "fq1", 20125: "fq1p25", 20150: "fq1p5", 20175: "fq1p75"}
CODES.update({key: f"fitq_{name}" for key, name in LOW_MARKERS.items()})
FITQ2_NAMES.update(LOW_MARKERS)
K6_KEYS = (1046,)
pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")


def _ref(code2: str):
    """The CPU oracle of a FITQ 2.0 code: fitq2_lowbit below 2 bits, fitq2_trellis otherwise."""
    return lowref if code2 in lowref.CODES else ref2


def fitq2_unit(bits: int) -> float:
    code2 = FITQ2_NAMES[bits]
    return float(_ref(code2).f32(_ref(code2).CODES[code2].unit_bits))


class FitqProjection:
    """One FITQ 2.0 projection (planar U32 [C][F], row-major tiles) plus its CPU decode."""

    def __init__(self, k: int, n: int, bits: int, seed: int, device: torch.device, magnitude: bool = False,
                 srow_dtype=torch.float16):
        rng = np.random.default_rng(seed)
        code2 = FITQ2_NAMES[bits]
        ref = _ref(code2)
        spec = ref.CODES[code2]
        # Every bit pattern is a legal native planar tile.
        raw = rng.integers(-32768, 32768, size=(k // 16, n // 16, 2 * spec.words), dtype=np.int16)
        self.trellis = torch.from_numpy(raw).to(device)
        signs = rng.choice([-1.0, 1.0], k)
        # FITQp stores input-channel scales in suh: signs times unit-RMS magnitudes.
        suh = signs * rng.uniform(0.05, 3.0, k) if magnitude else signs
        self.suh = torch.from_numpy(suh.astype(np.float16)).to(device)
        self.svh = torch.from_numpy(rng.choice([-1.0, 1.0], n).astype(np.float16)).to(device)
        self.srow = torch.from_numpy(rng.uniform(0.25, 4.0, n)).to(device=device, dtype=srow_dtype)
        q = ref.decode_codes(raw.tobytes(), code2).reshape(k // 16, n // 16, 256)
        # untile(q) is [N, K]; transpose to [K, N] in natural k-order.
        self.fragments = ref.bf16_fragment(ref.untile(q), code2).T.contiguous().to(torch.float16)
        self.scale = ref.engine_scale(self.srow.cpu(), code2).to(device)


_GEMM_CACHE: dict[tuple[int, int, int, int], object] = {}


def _exact_gemm_f32(a_f16: torch.Tensor, b_f16: torch.Tensor, *, tile_k: int = 64) -> torch.Tensor:
    """The MCG/MUL1 oracle's m16n8k16 chain GEMM, returning FP32 sums."""
    m, k = a_f16.shape
    _, n = b_f16.shape
    chains = tile_k // 32
    rows = ((max(m, 1) + 7) // 8) * 8
    a_work = torch.zeros((rows, k), dtype=torch.float16, device=a_f16.device)
    a_work[:m].copy_(a_f16)
    b_work = b_f16.contiguous()
    c_work = torch.empty((rows, n), dtype=torch.float32, device=a_f16.device)
    a_flat, b_flat, c_flat = a_work.reshape(-1), b_work.reshape(-1), c_work.reshape(-1)
    key = (k, n, chains, rows)
    if key not in _GEMM_CACHE:
        k_iters = k // tile_k

        @cute.kernel
        def _gemm(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor):
            lane, _, _ = cute.arch.thread_idx()
            m_blk, n_tile, _ = cute.arch.block_idx()
            r = Int32(2) * (lane % Int32(4))
            c = lane // Int32(4)
            m_row = m_blk * Int32(8) + c
            n_col0 = n_tile * Int32(16) + c
            n_col1 = n_col0 + Int32(8)
            acc = cute.make_rmem_tensor((chains, 4), Float32)
            for ch in cutlass.range_constexpr(chains):
                for j in cutlass.range_constexpr(4):
                    acc[ch, j] = Float32(0.0)
            for kt in range(k_iters):
                for ch in cutlass.range_constexpr(chains):
                    for sub in cutlass.range_constexpr(2):
                        k0 = Int32((kt * tile_k) + (ch * 32) + (sub * 16)) + r
                        k1, k2, k3 = k0 + Int32(1), k0 + Int32(8), k0 + Int32(9)
                        a0 = _pack_half2_u32(a_t, m_row * Int32(k) + k0, m_row * Int32(k) + k1)
                        a1 = _pack_half2_u32(a_t, m_row * Int32(k) + k2, m_row * Int32(k) + k3)
                        o0 = _pack_half2_u32(b_t, k0 * Int32(n) + n_col0, k1 * Int32(n) + n_col0)
                        o1 = _pack_half2_u32(b_t, k2 * Int32(n) + n_col0, k3 * Int32(n) + n_col0)
                        o2 = _pack_half2_u32(b_t, k0 * Int32(n) + n_col1, k1 * Int32(n) + n_col1)
                        o3 = _pack_half2_u32(b_t, k2 * Int32(n) + n_col1, k3 * Int32(n) + n_col1)
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[ch, 0], acc[ch, 1], acc[ch, 2], acc[ch, 3], o0, o2, o1, o3, a0, a1)
                        acc[ch, 0] = d0
                        acc[ch, 1] = d1
                        acc[ch, 2] = d2
                        acc[ch, 3] = d3
            if cutlass.const_expr(chains == 4):
                s = [acc[0, j] + ((acc[1, j] + acc[3, j]) + acc[2, j]) for j in range(4)]
            else:
                s = [acc[0, j] + acc[1, j] for j in range(4)]
            out_r0 = m_blk * Int32(8) + Int32(2) * (lane % Int32(4))
            out_r1 = out_r0 + Int32(1)
            c_t[out_r0 * Int32(n) + n_col0] = s[0]
            c_t[out_r1 * Int32(n) + n_col0] = s[1]
            c_t[out_r0 * Int32(n) + n_col1] = s[2]
            c_t[out_r1 * Int32(n) + n_col1] = s[3]

        @cute.jit
        def _launch(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor, stream):
            _gemm(a_t, b_t, c_t).launch(grid=(rows // 8, n // 16, 1), block=(32, 1, 1), stream=stream)

        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        _GEMM_CACHE[key] = cute.compile(
            _launch, from_dlpack(a_flat), from_dlpack(b_flat), from_dlpack(c_flat), stream)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    _GEMM_CACHE[key](from_dlpack(a_flat), from_dlpack(b_flat), from_dlpack(c_flat), stream)
    return c_work[:m]


def _a16_permute(x: torch.Tensor) -> torch.Tensor:
    k = x.shape[-1]
    perm = (torch.arange(k // 16, device=x.device)[:, None] * 16
            + torch.tensor(ref2.A16_K_PERM, device=x.device)).flatten()
    return x[..., perm]


def _fitq_gemm(a_f16: torch.Tensor, proj: FitqProjection, tile_k: int) -> torch.Tensor:
    """FP16(acc * row factor): the kernel's FITQ 2.0 Option-C A16 store before output Hadamard."""
    a_perm = _a16_permute(a_f16)
    b_perm = ref2.a16_permute(proj.fragments.T).T.contiguous().to(a_f16.device)
    acc = _exact_gemm_f32(a_perm, b_perm, tile_k=tile_k)
    return (acc * proj.scale[None, :]).to(torch.float16)


def reference_fitq_routed_moe(x, topk_ids, topk_weights, gate, up, down, rotations, *,
                              activation, swiglu_limit, output_dtype, tile_k):
    m, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = torch.zeros((m, top_k, hidden), dtype=torch.float32, device=x.device)
    ids = topk_ids.cpu().numpy()
    for expert in sorted({int(e) for e in ids.reshape(-1) if int(e) >= 0}):
        where = np.argwhere(ids == expert)
        token = torch.from_numpy(where[:, 0]).to(x.device, torch.long)
        slot = torch.from_numpy(where[:, 1]).to(x.device, torch.long)
        x_e = x.index_select(0, token).to(torch.float16).to(torch.float32)
        rot_g = _run_exact_had128_f32(
            (x_e * rotations.gate_suh[expert].float()).half().float()).half()
        rot_u = _run_exact_had128_f32(
            (x_e * rotations.up_suh[expert].float()).half().float()).half()
        act = _run_exact_inter_rot_act_f16(
            _fitq_gemm(rot_g, gate[expert], tile_k), _fitq_gemm(rot_u, up[expert], tile_k),
            rotations.intermediate[expert], activation=activation, swiglu_limit=swiglu_limit)
        fc2 = _fitq_gemm(act, down[expert], tile_k)
        routes[token, slot] = _run_exact_fc2_rot_f32(fc2, rotations.down_svh[expert])
    acc = torch.zeros((m, hidden), dtype=torch.float32, device=x.device)
    for s in range(top_k):
        acc = torch.addcmul(acc, routes[:, s], topk_weights[:, s : s + 1].float())
    return acc.to(output_dtype)


GATE_TIERS, UP_TIERS, DOWN_TIERS = (0, 1, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0)


# Every expert in tier 0: a uniform checkpoint, its adjacent tier 1 empty (one unreferenced slot).
UNIFORM_TIERS = ((0, 0, 0, 0),) * 3


def _fixture(hidden, intermediate, tile_config, activation, device, seed, bits=(4, 1046), srow_dtype=torch.float16):
    """Four experts over two tiers, two slots each (see :func:`_tiered_fixture`)."""
    return _tiered_fixture(hidden, intermediate, tile_config, activation, device, seed, bits, srow_dtype=srow_dtype)[:7]


def _tiered_fixture(hidden, intermediate, tile_config, activation, device, seed, bits=(4, 1046), assign=None,
                    magnitude=False, srow_dtype=torch.float16):
    """Four experts over two tiers; gate, up and down of one
    expert may sit in different tiers. ``assign`` = (gate, up, down) tier ids per expert; a tier no
    projection uses holds one unreferenced slot (one dummy W13 plane and one dummy W2 expert).
    Returns the tiers, maps, rotations, projections and the per-tier ``(slots, gate, up)`` counts."""
    gate_tiers, up_tiers, down_tiers = assign or (GATE_TIERS, UP_TIERS, DOWN_TIERS)
    experts = len(gate_tiers)
    gate = [FitqProjection(hidden, intermediate, bits[gate_tiers[e]], seed + 7 * e, device, magnitude, srow_dtype)
            for e in range(experts)]
    up = [FitqProjection(hidden, intermediate, bits[up_tiers[e]], seed + 7 * e + 1, device, magnitude, srow_dtype)
          for e in range(experts)]
    down = [FitqProjection(intermediate, hidden, bits[down_tiers[e]], seed + 7 * e + 2, device, magnitude, srow_dtype)
            for e in range(experts)]
    rotations = MixedTrellisRotations(
        intermediate=torch.cat((torch.stack([p.svh for p in gate]), torch.stack([p.svh for p in up]),
                                torch.stack([p.suh for p in down])), dim=1).contiguous(),
        gate_suh=torch.stack([p.suh for p in gate]).contiguous(),
        up_suh=torch.stack([p.suh for p in up]).contiguous(),
        down_svh=torch.stack([p.svh for p in down]).contiguous(),
    )
    tiers, counts = [], []
    for tier, tier_bits in enumerate(bits):
        g = [gate[e] for e in range(experts) if gate_tiers[e] == tier]
        u = [up[e] for e in range(experts) if up_tiers[e] == tier]
        d = [down[e] for e in range(experts) if down_tiers[e] == tier]
        assert len(g) == len(u), "the projection-major W13 pairs one gate with one up plane per slot"
        dummy = [FitqProjection(hidden, intermediate, tier_bits, seed + 997 * (tier + 1), device)]
        slots = max(len(g), 1)
        w13 = torch.stack((torch.stack([p.trellis for p in g or dummy]),
                           torch.stack([p.trellis for p in u or dummy]))).contiguous()
        w2 = torch.stack([p.trellis for p in d] or [FitqProjection(
            intermediate, hidden, tier_bits, seed + 991 * (tier + 1), device).trellis]).contiguous()
        # Preparation only wraps the native tiles.
        prepared = prepare_trellis256_moe_weights(
            w13, w2, hidden_size=hidden, intermediate_size=intermediate, num_experts=slots,
            activation=activation, fc1_tile_n=tile_config[1], fc2_tile_n=tile_config[3],
            params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=tier_bits,
            codebook="fitq", gate_suh=rotations.gate_suh[:slots].contiguous(),
            up_suh=rotations.up_suh[:slots].contiguous(),
            intermediate_rotations=rotations.intermediate[:slots].contiguous(),
            down_svh=rotations.down_svh[:slots].contiguous(), tile_config=tile_config)
        if not g:  # an empty tier binds one dummy plane and no FC1 row scales
            prepared = replace(prepared, w13=prepared.w13[: prepared.w13.numel() // 2])
        tiers.append(replace(
            prepared,
            w13_global_scale=fitq_row_scale_table([p.srow for p in g] + [p.srow for p in u], device=device, dtype=srow_dtype),
            w2_global_scale=fitq_row_scale_table([p.srow for p in d] or [down[0].srow], device=device)))
        counts.append((slots, len(g), len(u)))
    mapping, descriptor = build_projection_tiered_maps(
        gate_tiers, up_tiers, down_tiers, tier_slots=tuple(c[0] for c in counts), device=device)
    # Rotation tables cover the combined namespace (sum of tier slots); an empty tier's
    # unreferenced slot pads it past the routed experts.
    pad = sum(c[0] for c in counts) - experts
    if pad:
        rotations = MixedTrellisRotations(**{
            name: torch.cat((table, table[-1:].expand(pad, -1))).contiguous()
            for name, table in vars(rotations).items()})
    return tiers, mapping, descriptor, rotations, gate, up, down, counts


@pytest.mark.parametrize(
    ("capacity", "block_m", "direct", "ws", "shape"),
    [
        (8, 8, False, None, (256, 256, (64, 128, 64, 128))),     # decode, M8 store
        (16, 8, True, None, (256, 256, (64, 128, 64, 128))),     # direct decode routes
        (80, 8, False, None, (512, 512, (64, 256, 64, 256))),    # 256-wide N tiles
        (256, 8, False, None, (256, 256, (64, 128, 64, 128))),   # prefill, M8 blocks
        (256, 16, False, None, (256, 256, (64, 128, 64, 128))),  # prefill, large-M store
        (512, 64, False, None, (512, 256, (64, 256, 64, 256))),  # prefill, 64-row blocks
        (256, 64, False, "static", (256, 256, (64, 128, 64, 128))),   # WS prefill
        (512, 64, False, "dynamic", (512, 512, (64, 256, 64, 256))),  # WS, dynamic claims
        (256, 32, False, "static", (512, 256, (64, 128, 64, 128))),   # WS, 32-row blocks
    ],
)
@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_mixed_trellis_bitwise_matches_oracle(capacity, block_m, direct, ws, shape, k6):
    _check_bitwise_against_oracle(capacity, block_m, direct, ws, shape, (4, k6))


_COOP_CASES = [
    (8, 8, False, (256, 256, (64, 128, 64, 128))),      # decode, M8 store
    (16, 8, True, (256, 256, (64, 128, 64, 128))),      # direct decode routes
    (16, 8, False, (2048, 512, (128, 128, 128, 128))),  # qwen4moe m16 decode, K128 (4 chains)
    (80, 8, False, (512, 512, (64, 256, 64, 256))),     # 256-wide N tiles, the decode cap
    (8, 8, False, (2048, 512, (64, 256, 64, 256))),     # qwen4moe decode widths
    (256, 16, False, (256, 256, (64, 128, 64, 128))),   # prefill, large-M store
    (256, 64, False, (256, 256, (64, 128, 64, 128))),   # prefill, 64-row blocks
    (256, 64, False, (2048, 512, (64, 256, 64, 256))),  # qwen4moe prefill tiles
]


@pytest.mark.parametrize("assign", ["mixed", "k2_only"])
@pytest.mark.parametrize(("capacity", "block_m", "direct", "shape"), _COOP_CASES)
def test_fitq_q_mixed_trellis_bitwise_matches_oracle(capacity, block_m, direct, shape, assign):
    """The Q2 / Q3 codes at 2 and 3 bits in the cooperative kernel."""
    _check_bitwise_against_oracle(capacity, block_m, direct, None, shape, (2020, 2030),
                                  seed_salt=751, assign=UNIFORM_TIERS if assign == "k2_only" else None)


@pytest.mark.parametrize("bits", [(4, 1046), (2020, 2030)])
@pytest.mark.parametrize(("capacity", "block_m", "direct", "shape"), [_COOP_CASES[0], _COOP_CASES[5]])
def test_fitq_magnitude_suh_mixed_trellis_bitwise_matches_oracle(capacity, block_m, direct, shape, bits):
    """suh holds input-channel scales (FITQp), not only signs: the cooperative kernel applies the stored FP16
    magnitudes exactly as the oracle does, for the split and Q codes."""
    _check_bitwise_against_oracle(capacity, block_m, direct, None, shape, bits, k4_decode=False, seed_salt=797,
                                  magnitude=True)


def _header_only_tier(binding, empty):
    """Exercise the native launch ABI without the fixture's dummy projection payload.

    The Python preparation API reserves a slot. Give the kernel only the aligned
    scale header and no mapped FC1 or FC2 rows, as in an empty resident tier.
    """
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _mixed_trellis_tier_pointers

    assert binding.gate_counts[empty] == binding.up_counts[empty] == 0
    tier = binding.tiers[empty]
    q = binding.launch.fitq_q_codes[empty] is not None
    if q:
        # fitq_q_bound_row_scales allocated the header even for zero rows.
        rows = tier.w13_global_scale
        assert not rows.numel() and rows.storage_offset() * rows.element_size() == 16
        header = rows.as_strided((rows.storage_offset(),), (1,), storage_offset=0)
    else:
        # No unit load on t4. Only a valid aligned base is required.
        header = tier.w2_global_scale[:8].clone()
        rows = header[:0]
    header_tier = replace(tier, w13=header.view(torch.int32), w2=header.view(torch.int32),
                          w13_global_scale=rows, w2_global_scale=rows)
    pointers = list(binding.tier_pointers)
    pointers[empty] = _mixed_trellis_tier_pointers(header_tier, q_headers=True)
    tiers = list(binding.tiers)
    tiers[empty] = header_tier
    fc2_counts = list(binding.fc2_counts)
    fc2_counts[empty] = 0
    return replace(binding, tiers=tuple(tiers), tier_pointers=tuple(pointers), fc2_counts=tuple(fc2_counts))


def _check_bitwise_against_oracle(capacity, block_m, direct, ws, shape, bits, *, k4_decode=None, seed_salt=0,
                                  assign=None, magnitude=False, units=None, header_only=False,
                                  srow_dtype=torch.float16, swiglu_limit=None):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down, counts = _tiered_fixture(
        hidden, intermediate, tile_config, "silu", device, seed=463_000 + capacity + block_m + seed_salt, bits=bits,
        assign=assign, magnitude=magnitude, srow_dtype=srow_dtype)
    slots = capacity * top_k if direct else max_packed_route_slots(capacity * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=slots if direct else (slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=direct, warp_specialized=ws is not None,
        ws_dynamic_tiles=ws == "dynamic", _k4_decode_override=k4_decode,
        fitq_srow_bytes=tiers[0].w13_global_scale.element_size(),
        swiglu_limit=swiglu_limit)
    assert launch.trellis_codebook == "fitq"
    assert bool(launch.warp_specialized) == (ws is not None)
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                 fitq_units=units)
    if header_only:
        assert assign is not None and len({t for projection in assign for t in projection}) == 1
        binding = _header_only_tier(binding, 1 - assign[0][0])
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    rng = torch.Generator(device="cpu").manual_seed(463 + capacity)
    amp = 0.25 if swiglu_limit is not None else 0.05
    x = (torch.randn((capacity, hidden), generator=rng) * amp).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)])
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    ids = ids.to(device=device, dtype=torch.int32)
    for rows in sorted({1, min(3, capacity), min(capacity // 2 + 1, capacity), capacity}):
        buffers.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize(device)
        expected = reference_fitq_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation="silu", swiglu_limit=swiglu_limit, output_dtype=torch.bfloat16, tile_k=tile_config[0])
        assert_bitwise_equal(actual, expected, f"fitq {bits} m{capacity} b{block_m} rows{rows}")


def test_fitq_row_scale_table_is_the_raw_srow_planes():
    device = torch.device("cuda", torch.cuda.current_device())
    srow = torch.tensor([0.25, 1.0, 3.5, 2.0**-14], dtype=torch.float16)
    table = fitq_row_scale_table([srow, srow[:2]], device=device)
    assert table.dtype == torch.float16 and table.device == device
    assert torch.equal(table.cpu(), torch.cat([srow, srow[:2]]))
    assert fitq_row_scale_table([], device=device).numel() == 0
    with pytest.raises(ValueError, match="FP16"):
        fitq_row_scale_table([srow, srow.float()], device=device)


_BASE = dict(size_m=64, hidden_size=512, intermediate_size=256, tier0_num_experts=2,
             tier1_num_experts=2, top_k=2, max_m_blocks=4, sms=48, max_shared_mem=101376,
             force_tile_config=(64, 128, 64, 128), tier0_bits=4, tier1_bits=1046,
             trellis_codebook="fitq", moe_block_size=64)


@pytest.mark.parametrize("option", [
    {"compact_weights": True},
    {"paired_boundary": "last"},
    {"warp_specialized": False, "activations": "a8"},
    {"warp_specialized": False, "row_addresses": True},
    {"warp_specialized": True, "row_addresses": True, "activations": "a8", "a8_schedule": "retrofit"},
    {"warp_specialized": True, "input_format": "e4m3_k32"},
])
def test_fitq_refuses_unsupported_mixed_variants(option):
    with pytest.raises(ValueError, match="fitq|warp-specialized|fused FITQ"):
        compile_mixed_trellis(**{**_BASE, **option})


def test_fitq_routed_experts_reject_retired_t6_marker():
    with pytest.raises(ValueError, match="FITQ 2.0"):
        compile_mixed_trellis(**{**_BASE, "tier0_bits": 5, "tier1_bits": 6})


@pytest.mark.parametrize(
    ("ws_dynamic", "shape"),
    [
        (False, (256, 256, (64, 128, 64, 128))),
        (True, (512, 512, (64, 256, 64, 256))),
    ],
)
@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_mixed_trellis_ws_a8_accuracy_and_graph_replay(ws_dynamic, shape, k6):
    """Opt-in FITQ WS A8 (mixed t4 + q4k6 tiers) matches Exact A16 within A8 noise floor and graph-replays."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    capacity, block_m, experts, top_k = 256, 64, 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=447_800 + hidden + int(ws_dynamic), bits=(4, k6)
    )
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=ws_dynamic,
    )
    launch_a16 = compile_mixed_trellis(**common, activations="a16")
    launch_a8 = compile_mixed_trellis(**common, activations="a8")
    binding_a16 = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch_a16, gate_experts=(2, 2), up_experts=(2, 2)
    )
    binding_a8 = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, descriptor, rotations, launch_a8, gate_experts=(2, 2), up_experts=(2, 2)
    )
    buf_a16 = make_mixed_trellis_buffers(launch_a16, device=device, sms=int(props.multi_processor_count))
    buf_a8 = make_mixed_trellis_buffers(launch_a8, device=device, sms=int(props.multi_processor_count))

    rng = torch.Generator(device="cpu").manual_seed(4479 + hidden)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)

    for rows in (17, 130, capacity):
        buf_a16.output.fill_(float("nan"))
        buf_a8.output.fill_(float("nan"))
        ref_out = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding_a16, buf_a16).clone()
        got_out = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding_a8, buf_a8).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(got_out).all()
        ref_f = ref_out.float().cpu()
        got_f = got_out.float().cpu()
        rel_l2 = float(torch.linalg.norm(got_f - ref_f) / torch.linalg.norm(ref_f))
        cos = float(torch.nn.functional.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0))
        scale_t = float(ref_f.std().clamp_min(1e-6))
        p = torch.softmax(ref_f / scale_t, dim=-1)
        q = torch.softmax(got_f / scale_t, dim=-1)
        kl = float((p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))).sum(dim=-1).mean())
        assert rel_l2 < 2.5e-2, f"ws_a8 dyn={ws_dynamic} rows={rows}: rel_l2={rel_l2}"
        assert cos > 0.9995, f"ws_a8 dyn={ws_dynamic} rows={rows}: cos={cos}"
        assert kl < 5e-3, f"ws_a8 dyn={ws_dynamic} rows={rows}: kl={kl}"

    # Zero-allocation CUDA graph capture and replay
    expected_full = got_out.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_bound_mixed_trellis(x, weights, ids, binding_a8, buf_a8)
    buf_a8.output.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_a8.output[:capacity], expected_full)


def test_fitq_a8_schedule_validation():
    with pytest.raises(ValueError, match="unsupported FITQ A8 schedule"):
        compile_mixed_trellis(**{**_BASE, "warp_specialized": True, "activations": "a8", "a8_schedule": "bogus"})
    with pytest.raises(ValueError, match="a8_schedule requires warp-specialized FITQ A8"):
        compile_mixed_trellis(**{**_BASE, "warp_specialized": True, "activations": "a16", "a8_schedule": "retrofit"})
    with pytest.raises(ValueError, match="a8_schedule requires warp-specialized FITQ A8"):
        compile_mixed_trellis(**{**_BASE, "trellis_codebook": "mul1", "warp_specialized": True, "activations": "a8", "a8_schedule": "retrofit"})
    with pytest.raises(ValueError, match="unsupported ws_accum_bits"):
        compile_mixed_trellis(**{**_BASE, "warp_specialized": True, "activations": "a8", "ws_accum_bits": 16})
    with pytest.raises(ValueError, match="ws_accum_bits is unsupported with a8_schedule='retrofit'"):
        compile_mixed_trellis(**{**_BASE, "warp_specialized": True, "activations": "a8", "a8_schedule": "retrofit", "ws_accum_bits": 64})


@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_ws_a8_direct_reduce_stress_and_determinism(k6):
    """Verify FITQ WS A8 direct fixed-point reduction for BF16 output with per-expert SUH/SVH
    under tiny inputs (5e-5), shuffled topk_ids bitwise determinism, all-invalid routes (-1),
    retrofit control parity, and workspace savings."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = 512, 512, (64, 256, 64, 256)
    capacity, block_m, experts, top_k = 128, 64, 4, 2
    tiers, mapping, descriptor, rotations, _g, _u, _d = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=490_701, bits=(4, k6)
    )
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=True,
    )
    launch_a16 = compile_mixed_trellis(**common, activations="a16")
    launch_a8 = compile_mixed_trellis(**common, activations="a8")
    launch_retro = compile_mixed_trellis(**common, activations="a8", a8_schedule="retrofit")
    assert launch_a8.fitq_ws_a8_fused_reduce
    assert not launch_retro.fitq_ws_a8_fused_reduce

    b_a16 = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch_a16, gate_experts=(2, 2), up_experts=(2, 2))
    b_a8 = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch_a8, gate_experts=(2, 2), up_experts=(2, 2))
    b_retro = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch_retro, gate_experts=(2, 2), up_experts=(2, 2))
    buf_a16 = make_mixed_trellis_buffers(launch_a16, device=device, sms=int(props.multi_processor_count))
    buf_a8 = make_mixed_trellis_buffers(launch_a8, device=device, sms=int(props.multi_processor_count))
    buf_retro = make_mixed_trellis_buffers(launch_retro, device=device, sms=int(props.multi_processor_count))

    # Deduplicated workspace bytes: direct-reduce A8 must not exceed A16 workspace.
    def _buf_bytes(buf):
        seen, total = set(), 0
        for nm in buf.__dataclass_fields__:
            t = getattr(buf, nm)
            if isinstance(t, torch.Tensor) and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
        return total

    assert _buf_bytes(buf_a8) <= _buf_bytes(buf_a16)

    rng = torch.Generator(device="cpu").manual_seed(490_702)
    x_base = torch.randn((capacity, hidden), generator=rng)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)

    for scale in (0.05, 5e-5):
        x = (x_base * scale).to(device=device, dtype=torch.bfloat16)
        buf_a16.output.fill_(float("nan"))
        buf_a8.output.fill_(float("nan"))
        buf_retro.output.fill_(float("nan"))
        ref_out = run_bound_mixed_trellis(x, weights, ids, b_a16, buf_a16).clone()
        got_out = run_bound_mixed_trellis(x, weights, ids, b_a8, buf_a8).clone()
        retro_out = run_bound_mixed_trellis(x, weights, ids, b_retro, buf_retro).clone()
        torch.cuda.synchronize(device)
        for nm, cand in (("r3", got_out), ("retrofit", retro_out)):
            assert torch.isfinite(cand).all()
            rf, cf = ref_out.double().cpu(), cand.double().cpu()
            rel_l2 = float(torch.linalg.norm(cf - rf) / torch.linalg.norm(rf))
            cos = float(torch.nn.functional.cosine_similarity(cf.flatten(), rf.flatten(), dim=0))
            assert rel_l2 < 0.015, f"{nm} scale={scale}: rel_l2={rel_l2}"
            assert cos > 0.99985, f"{nm} scale={scale}: cos={cos}"
        # Shuffled topk column order must be bitwise identical due to associative fixed-point reduction!
        perm = torch.tensor([1, 0], device=device)
        buf_a8.output.fill_(float("nan"))
        got_shuf = run_bound_mixed_trellis(
            x, weights[:, perm].contiguous(), ids[:, perm].contiguous(), b_a8, buf_a8
        ).clone()
        torch.cuda.synchronize(device)
        assert torch.equal(got_out, got_shuf), f"shuffled topk nondeterministic at scale={scale}"

    # All-invalid routes (-1) must produce exact zeros.
    ids_inv = torch.full_like(ids, -1)
    buf_a8.output.fill_(float("nan"))
    got_zero = run_bound_mixed_trellis(
        (x_base * 0.05).to(device=device, dtype=torch.bfloat16), weights, ids_inv, b_a8, buf_a8
    ).clone()
    torch.cuda.synchronize(device)
    assert torch.equal(got_zero, torch.zeros_like(got_zero))


@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_ws_a8_broadcast_svh_and_fp32_output(k6):
    """Verify broadcast_svh=True + FP32 output (and broadcast_suh=True) against A16 oracle."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = 512, 512, (64, 256, 64, 256)
    capacity, block_m, experts, top_k = 128, 64, 4, 2
    tiers, mapping, descriptor, rotations, _g, _u, _d = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=490_711, bits=(4, k6)
    )
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    rng = torch.Generator(device="cpu").manual_seed(490_712)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    )
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    perm = torch.tensor([1, 0], device=device)

    for bcast_suh, bcast_svh in ((False, True), (True, True)):
        rot = MixedTrellisRotations(
            intermediate=rotations.intermediate,
            gate_suh=rotations.gate_suh[:1].contiguous() if bcast_suh else rotations.gate_suh,
            up_suh=rotations.up_suh[:1].contiguous() if bcast_suh else rotations.up_suh,
            down_svh=rotations.down_svh[:1].contiguous() if bcast_svh else rotations.down_svh,
        )
        common = dict(
            size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
            tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
            max_m_blocks=(slots + block_m - 1) // block_m,
            sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile_config, tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq",
            moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="fp32",
            broadcast_suh=bcast_suh, broadcast_svh=bcast_svh,
            direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=True,
        )
        # Compare vs cooperative A16 when broadcast_suh=True (old WS requires per-expert SUH).
        a16_kw = {**common, "activations": "a16"}
        if bcast_suh:
            a16_kw["warp_specialized"] = False
            a16_kw["ws_dynamic_tiles"] = False
        launch_a16 = compile_mixed_trellis(**a16_kw)
        launch_a8 = compile_mixed_trellis(**common, activations="a8")
        assert launch_a8.fitq_ws_a8_fused_reduce

        b_a16 = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rot, launch_a16, gate_experts=(2, 2), up_experts=(2, 2))
        b_a8 = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rot, launch_a8, gate_experts=(2, 2), up_experts=(2, 2))
        buf_a16 = make_mixed_trellis_buffers(launch_a16, device=device, sms=int(props.multi_processor_count))
        buf_a8 = make_mixed_trellis_buffers(launch_a8, device=device, sms=int(props.multi_processor_count))

        buf_a16.output.fill_(float("nan"))
        buf_a8.output.fill_(float("nan"))
        ref_out = run_bound_mixed_trellis(x, weights, ids, b_a16, buf_a16).clone()
        got_out = run_bound_mixed_trellis(x, weights, ids, b_a8, buf_a8).clone()
        torch.cuda.synchronize(device)
        assert got_out.dtype == torch.float32
        assert torch.isfinite(got_out).all()
        rf, cf = ref_out.double().cpu(), got_out.double().cpu()
        rel_l2 = float(torch.linalg.norm(cf - rf) / torch.linalg.norm(rf))
        cos = float(torch.nn.functional.cosine_similarity(cf.flatten(), rf.flatten(), dim=0))
        assert rel_l2 < 0.015, f"bcast=({bcast_suh},{bcast_svh}): rel_l2={rel_l2}"
        assert cos > 0.99985, f"bcast=({bcast_suh},{bcast_svh}): cos={cos}"

        buf_a8.output.fill_(float("nan"))
        got_shuf = run_bound_mixed_trellis(
            x, weights[:, perm].contiguous(), ids[:, perm].contiguous(), b_a8, buf_a8
        ).clone()
        torch.cuda.synchronize(device)
        assert torch.equal(got_out, got_shuf)


@pytest.mark.parametrize(("ws_dynamic", "capacity"), [(False, 256), (True, 192)])
@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_ws_a8_shared_rotation_bitwise_matches_in_tile_producer(ws_dynamic, capacity, k6):
    """#622: one shared SUH -> one INT8 row per token, bit-identical to the SM121 in-tile producer."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = 512, 512, (64, 256, 64, 256)
    block_m, experts, top_k = 64, 4, 2
    tiers, mapping, descriptor, rotations, _g, _u, _d = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=622_000 + capacity, bits=(4, k6)
    )
    suh = rotations.gate_suh[:1].contiguous()
    per_expert = MixedTrellisRotations(
        intermediate=rotations.intermediate, gate_suh=suh.expand(experts, hidden).contiguous(),
        up_suh=suh.expand(experts, hidden).contiguous(), down_svh=rotations.down_svh)
    shared = MixedTrellisRotations(
        intermediate=rotations.intermediate, gate_suh=suh, up_suh=suh, down_svh=rotations.down_svh)
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=ws_dynamic,
        activations="a8", a8_schedule="fused",
    )
    launch_tile = compile_mixed_trellis(**common, ws_prerotate=False)
    launch_shared = compile_mixed_trellis(**common, broadcast_suh=True, ws_shared_fc1_rotation=True)
    assert not launch_tile.fitq_ws_a8_prerotate and not launch_tile.fitq_ws_a8_shared_rotation
    assert launch_shared.fitq_ws_a8_prerotate and launch_shared.fitq_ws_a8_shared_rotation
    b_tile = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, per_expert, launch_tile,
                                gate_experts=(2, 2), up_experts=(2, 2))
    b_shared = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, shared, launch_shared,
                                  gate_experts=(2, 2), up_experts=(2, 2))
    buf_tile = make_mixed_trellis_buffers(launch_tile, device=device, sms=int(props.multi_processor_count))
    buf_shared = make_mixed_trellis_buffers(launch_shared, device=device, sms=int(props.multi_processor_count))
    # One INT8 row and one (a_sc, row_sum) row per token.
    assert buf_shared.rotation_gate.numel() * 2 == capacity * hidden
    assert buf_shared.fc1.numel() * 2 == capacity * (hidden // 16)

    rng = torch.Generator(device="cpu").manual_seed(622 + capacity)
    x = torch.randn((capacity, hidden), generator=rng)
    x[3] *= 1e-4  # exercise the tiny-block lift
    x[5] = 0.0
    x = (x * 0.5).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    for rows in (1, 37, capacity):
        buf_tile.output.fill_(float("nan"))
        buf_shared.output.fill_(float("nan"))
        want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], b_tile, buf_tile).clone()
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], b_shared, buf_shared).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(got).all()
        assert torch.equal(got, want), f"shared rotation dyn={ws_dynamic} rows={rows} differs"

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_bound_mixed_trellis(x, weights, ids, b_shared, buf_shared)
    buf_shared.output.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_shared.output[:capacity], want)

    # Equal coefficients in distinct allocations and shapes ([1, H] gate, [H] up) are accepted.
    flat = MixedTrellisRotations(intermediate=rotations.intermediate, gate_suh=suh,
                                 up_suh=suh.reshape(-1).clone(), down_svh=rotations.down_svh)
    b_flat = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, flat, launch_shared,
                                gate_experts=(2, 2), up_experts=(2, 2))
    buf_shared.output.fill_(float("nan"))
    got = run_bound_mixed_trellis(x, weights, ids, b_flat, buf_shared).clone()
    torch.cuda.synchronize(device)
    assert torch.equal(got, want)

    # Refusals: per-expert SUH tables, differing gate/up SUH, no broadcast SUH.
    with pytest.raises(ValueError, match="SUH"):
        bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, per_expert, launch_shared,
                           gate_experts=(2, 2), up_experts=(2, 2))
    split = MixedTrellisRotations(intermediate=rotations.intermediate, gate_suh=suh,
                                  up_suh=(-suh).contiguous(), down_svh=rotations.down_svh)
    with pytest.raises(ValueError, match="identical gate and up SUH"):
        bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, split, launch_shared,
                           gate_experts=(2, 2), up_experts=(2, 2))
    with pytest.raises(ValueError, match="broadcast_suh"):
        compile_mixed_trellis(**common, ws_shared_fc1_rotation=True)


@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_ws_a8_static_eligibility_and_retrofit_fallback(k6):
    """Ineligible static geometries retain retrofit under default a8_schedule=None and raise under explicit 'fused'."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    base = dict(
        size_m=64, tier0_num_experts=2, tier1_num_experts=2, route_num_experts=4, top_k=2,
        max_m_blocks=16, sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq", moe_block_size=64,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=True,
        activations="a8",
    )

    # 1. Explicit N=192 FC1 tile (I=384, H=6144): default retains retrofit (fc1_tile_n=192); explicit 'fused' fails.
    cfg_192 = {**base, "hidden_size": 6144, "intermediate_size": 384, "force_tile_config": (64, 192, 64, 256)}
    launch_192 = compile_mixed_trellis(**cfg_192)
    assert not launch_192.fitq_ws_a8_fused_reduce
    assert launch_192.fc1_tile_n == 192
    with pytest.raises(ValueError, match="192"):
        compile_mixed_trellis(**cfg_192, a8_schedule="fused")

    # 2. FC2 N-tiles > 64 (H=16640 = 65 * 256): default retains retrofit; explicit 'fused' fails.
    cfg_gt64 = {**base, "hidden_size": 16640, "intermediate_size": 256, "force_tile_config": (64, 256, 64, 256)}
    launch_gt64 = compile_mixed_trellis(**cfg_gt64)
    assert not launch_gt64.fitq_ws_a8_fused_reduce
    with pytest.raises(ValueError, match="64"):
        compile_mixed_trellis(**cfg_gt64, a8_schedule="fused")

    # 3. Explicit ws_input_stages: default retains retrofit; explicit 'fused' fails.
    cfg_stg = {**base, "hidden_size": 512, "intermediate_size": 512, "force_tile_config": (64, 256, 64, 256), "ws_input_stages": 2}
    launch_stg = compile_mixed_trellis(**cfg_stg)
    assert not launch_stg.fitq_ws_a8_fused_reduce
    with pytest.raises(ValueError, match="ws_input_stages"):
        compile_mixed_trellis(**cfg_stg, a8_schedule="fused")


def test_fitq_ws_a8_scratch_contract_and_weight_certification_guards():
    """Fail-closed GPU binding and runtime guards for scratch ABI and weight finiteness."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = 512, 512, (64, 256, 64, 256)
    capacity, block_m, experts, top_k = 64, 64, 4, 2
    tiers, mapping, descriptor, rotations, _g, _u, _d = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=490_721
    )
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=1046, trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=True, activations="a8",
    )
    assert launch.fitq_ws_a8_fused_reduce

    # Non-finite w2_global_scale or down_svh rejected at bind_mixed_trellis.
    bad_srow = tiers[0].w2_global_scale.clone()
    bad_srow[0] = float("nan")
    bad_tier0 = replace(tiers[0], w2_global_scale=bad_srow)
    with pytest.raises(ValueError, match="finite"):
        bind_mixed_trellis(bad_tier0, tiers[1], mapping, descriptor, rotations, launch, gate_experts=(2, 2), up_experts=(2, 2))
    bad_svh = rotations.down_svh.clone()
    bad_svh[0, 0] = float("inf")
    bad_rot = replace(rotations, down_svh=bad_svh)
    with pytest.raises(ValueError, match="finite"):
        bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, bad_rot, launch, gate_experts=(2, 2), up_experts=(2, 2))

    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch, gate_experts=(2, 2), up_experts=(2, 2))
    assert binding.fitq_ws_a8_certified
    assert binding.w2_fitq_scale_bound is not None and binding.w2_fitq_scale_bound > 0.0
    assert binding.fitq_ws_a8_accum_shift is not None

    x = torch.zeros((capacity, hidden), dtype=torch.bfloat16, device=device)
    wts = torch.full((capacity, top_k), 0.5, dtype=torch.float32, device=device)
    ids = torch.zeros((capacity, top_k), dtype=torch.int32, device=device)

    # Legacy buffer bundle without ws_a8_contract rejected.
    buf = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    buf_no_contract = replace(buf, ws_a8_contract=None)
    with pytest.raises(ValueError, match="ws_a8_contract"):
        run_bound_mixed_trellis(x, wts, ids, binding, buf_no_contract)

    # Wrong ABI version, uninitialized, non-exclusive rejected.
    for field_name, bad_val in (("abi_version", 1), ("zero_initialized", False), ("exclusive_owner", False)):
        b_bad = replace(buf, ws_a8_contract=replace(buf.ws_a8_contract, **{field_name: bad_val}))
        with pytest.raises(ValueError):
            run_bound_mixed_trellis(x, wts, ids, binding, b_bad)

    # Short workspace, wrong dtype, unaligned workspace, workspace/output overlap rejected.
    b_short = replace(buf, workspace=torch.zeros((16,), dtype=torch.int32, device=device))
    with pytest.raises(ValueError, match="workspace"):
        run_bound_mixed_trellis(x, wts, ids, binding, b_short)
    b_dtype = replace(buf, workspace=torch.zeros_like(buf.workspace, dtype=torch.float32))
    with pytest.raises(ValueError, match="workspace"):
        run_bound_mixed_trellis(x, wts, ids, binding, b_dtype)
    b_unaligned = replace(buf, workspace=torch.zeros((buf.workspace.numel() + 4,), dtype=torch.int32, device=device)[1:buf.workspace.numel() + 1])
    with pytest.raises(ValueError, match="workspace"):
        run_bound_mixed_trellis(x, wts, ids, binding, b_unaligned)
    b_alias = replace(buf, output=buf.workspace[: (capacity * hidden) // 2].view(torch.bfloat16).view(capacity, hidden))
    with pytest.raises(ValueError, match="overlap output"):
        run_bound_mixed_trellis(x, wts, ids, binding, b_alias)

    # Uncertified binding rejected.
    b_uncert = replace(binding, fitq_ws_a8_certified=False)
    with pytest.raises(ValueError, match="certified"):
        run_bound_mixed_trellis(x, wts, ids, b_uncert, buf)


@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_ws_a8_certified_zero_overflow_adversarial_and_s64(k6):
    """Adversarial zero-overflow certification tests on GPU:
    - Coherent worst-case constructive signs (zero int32 wrap vs A16 oracle),
    - Wide srow (0.1..4.0), uniform srow=1000.0, max FP16 srow=65504.0,
    - Extreme q_shift < -126 two-factor normal power-of-2 split & restore,
    - Subnormal a_sc * |wt| > 0 (e_bits==0 lifted to 1, NOT dropped to zero),
    - Per-expert 1000x dynamic range outlier on s32 (overflow-free) and s64 (full parity + graph replay)."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = 512, 512, (64, 256, 64, 256)
    capacity, block_m, experts, top_k = 64, 64, 4, 4
    tiers, mapping, descriptor, rotations, _g, _u, _d = _fixture(
        hidden, intermediate, tile_config, "silu", device, seed=490_731, bits=(4, k6)
    )
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="fp32",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=True,
    )
    launch_a16 = compile_mixed_trellis(**common, activations="a16")
    launch_s32 = compile_mixed_trellis(**common, activations="a8", ws_accum_bits=32)
    launch_s64 = compile_mixed_trellis(**common, activations="a8", ws_accum_bits=64)
    buf_a16 = make_mixed_trellis_buffers(launch_a16, device=device, sms=int(props.multi_processor_count))
    buf_s32 = make_mixed_trellis_buffers(launch_s32, device=device, sms=int(props.multi_processor_count))
    buf_s64 = make_mixed_trellis_buffers(launch_s64, device=device, sms=int(props.multi_processor_count))

    rng = torch.Generator(device="cpu").manual_seed(490_732)
    x_rand = torch.randn((capacity, hidden), generator=rng)
    ids_all = torch.arange(experts, device=device, dtype=torch.int32).unsqueeze(0).expand(capacity, top_k).contiguous()
    wts_pos = torch.full((capacity, top_k), 0.25, dtype=torch.float32, device=device)

    def _run_pair(t0, t1, rot, x_in, wts_in, ids_in, launch_cand, buf_cand):
        b_ref = bind_mixed_trellis(t0, t1, mapping, descriptor, rot, launch_a16, gate_experts=(2, 2), up_experts=(2, 2))
        b_cand = bind_mixed_trellis(t0, t1, mapping, descriptor, rot, launch_cand, gate_experts=(2, 2), up_experts=(2, 2))
        buf_a16.output.fill_(float("nan"))
        buf_cand.output.fill_(float("nan"))
        ref_o = run_bound_mixed_trellis(x_in, wts_in, ids_in, b_ref, buf_a16).clone()
        got_o = run_bound_mixed_trellis(x_in, wts_in, ids_in, b_cand, buf_cand).clone()
        torch.cuda.synchronize(device)
        return ref_o, got_o, b_cand

    # 1. Wide srow (0.1..4.0) & uniform srow=1000.0 & max FP16 srow=65504.0 (zero int32 wrap, exact accuracy).
    #    For uniform srow >= 1000, A16's FP16 fc2 intermediate would overflow 65504, so use FC2 linearity:
    #    reference = A16(srow=1.0) * srow_scale (exact in FP64).
    t0_u = replace(tiers[0], w2_global_scale=torch.ones_like(tiers[0].w2_global_scale))
    t1_u = replace(tiers[1], w2_global_scale=torch.ones_like(tiers[1].w2_global_scale))
    b_ref_u = bind_mixed_trellis(t0_u, t1_u, mapping, descriptor, rotations, launch_a16, gate_experts=(2, 2), up_experts=(2, 2))
    x_std = (x_rand * 0.05).to(device=device, dtype=torch.bfloat16)
    buf_a16.output.fill_(float("nan"))
    ref_unit = run_bound_mixed_trellis(x_std, wts_pos, ids_all, b_ref_u, buf_a16).clone().double().cpu()
    torch.cuda.synchronize(device)
    assert torch.isfinite(ref_unit).all()

    for label, srow_scale in (
        ("wide_0.1_4.0", None),
        ("uniform_1000", 1000.0),
        ("max_fp16_65504", 65504.0),
    ):
        if srow_scale is None:
            s0 = torch.linspace(0.1, 4.0, tiers[0].w2_global_scale.numel(), device=device, dtype=torch.float16)
            s1 = torch.linspace(0.1, 4.0, tiers[1].w2_global_scale.numel(), device=device, dtype=torch.float16)
            t0 = replace(tiers[0], w2_global_scale=s0)
            t1 = replace(tiers[1], w2_global_scale=s1)
            ref_o, got_o, b_s32 = _run_pair(t0, t1, rotations, x_std, wts_pos, ids_all, launch_s32, buf_s32)
            rf = ref_o.double().cpu()
        else:
            s0 = torch.full_like(tiers[0].w2_global_scale, srow_scale)
            s1 = torch.full_like(tiers[1].w2_global_scale, srow_scale)
            t0 = replace(tiers[0], w2_global_scale=s0)
            t1 = replace(tiers[1], w2_global_scale=s1)
            b_s32 = bind_mixed_trellis(t0, t1, mapping, descriptor, rotations, launch_s32, gate_experts=(2, 2), up_experts=(2, 2))
            buf_s32.output.fill_(float("nan"))
            got_o = run_bound_mixed_trellis(x_std, wts_pos, ids_all, b_s32, buf_s32).clone()
            torch.cuda.synchronize(device)
            rf = ref_unit * float(srow_scale)
        assert torch.isfinite(got_o).all(), f"{label}: non-finite output"
        cf = got_o.double().cpu()
        rel_l2 = float(torch.linalg.norm(cf - rf) / torch.linalg.norm(rf))
        cos = float(torch.nn.functional.cosine_similarity(cf.flatten(), rf.flatten(), dim=0))
        assert rel_l2 < 0.016, f"{label}: rel_l2={rel_l2}, shift={b_s32.fitq_ws_a8_accum_shift}"
        assert cos > 0.99985, f"{label}: cos={cos}"

    # 2. Coherent worst-case constructive signs across K, H128, and all top_k=4 routes (with srow=512, svh=+16).
    rot_coh_u = MixedTrellisRotations(
        intermediate=torch.ones_like(rotations.intermediate),
        gate_suh=torch.ones_like(rotations.gate_suh),
        up_suh=torch.ones_like(rotations.up_suh),
        down_svh=torch.ones_like(rotations.down_svh),
    )
    rot_coh = replace(rot_coh_u, down_svh=torch.full_like(rotations.down_svh, 16.0))
    t0_coh = replace(tiers[0], w2_global_scale=torch.full_like(tiers[0].w2_global_scale, 512.0))
    t1_coh = replace(tiers[1], w2_global_scale=torch.full_like(tiers[1].w2_global_scale, 512.0))
    x_coh = torch.full((capacity, hidden), 0.125, dtype=torch.bfloat16, device=device)
    wts_coh = torch.full((capacity, top_k), 1.0, dtype=torch.float32, device=device)
    b_coh_ref = bind_mixed_trellis(t0_u, t1_u, mapping, descriptor, rot_coh_u, launch_a16, gate_experts=(2, 2), up_experts=(2, 2))
    b_coh_s32 = bind_mixed_trellis(t0_coh, t1_coh, mapping, descriptor, rot_coh, launch_s32, gate_experts=(2, 2), up_experts=(2, 2))
    buf_a16.output.fill_(float("nan"))
    buf_s32.output.fill_(float("nan"))
    ref_coh_u = run_bound_mixed_trellis(x_coh, wts_coh, ids_all, b_coh_ref, buf_a16).clone().double().cpu()
    got_coh = run_bound_mixed_trellis(x_coh, wts_coh, ids_all, b_coh_s32, buf_s32).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(got_coh).all() and torch.isfinite(ref_coh_u).all()
    rf, cf = ref_coh_u * (512.0 * 16.0), got_coh.double().cpu()
    rel_coh = float(torch.linalg.norm(cf - rf) / max(float(torch.linalg.norm(rf)), 1e-30))
    cos_coh = float(torch.nn.functional.cosine_similarity(cf.flatten(), rf.flatten(), dim=0))
    assert rel_coh < 0.02 and cos_coh > 0.9995, f"coherent: rel_l2={rel_coh}, cos={cos_coh}"

    # 3. Extreme q_shift < -126 lossless two-factor power-of-2 split & restore:
    #    srow=65504, svh=65504 -> B_w2 = 65504^2 -> accum_shift <= -20.
    #    Paired exact-opposite routes (+2^110, -2^110) on the same expert drive e_max >= 235 ->
    #    q_shift <= -128 < -126! Under the old -120 clamp, both routes would overflow int32 and fail
    #    to cancel; with our lossless two-factor split, +v and -v stay strictly within int32 and
    #    cancel bit-exactly to 0.0!
    s0_sp = torch.full_like(tiers[0].w2_global_scale, 65504.0)
    s1_sp = torch.full_like(tiers[1].w2_global_scale, 65504.0)
    rot_sp = replace(rotations, down_svh=torch.full_like(rotations.down_svh, 65504.0))
    t0_sp = replace(tiers[0], w2_global_scale=s0_sp)
    t1_sp = replace(tiers[1], w2_global_scale=s1_sp)
    ids_sp = torch.tensor([[0, 0, 1, 1]], device=device, dtype=torch.int32).expand(capacity, top_k).contiguous()
    wts_sp = torch.tensor(
        [[float(2.0**110), -float(2.0**110), float(2.0**110), -float(2.0**110)]],
        device=device, dtype=torch.float32,
    ).expand(capacity, top_k).contiguous()
    x_sp = (x_rand * 0.5).to(device=device, dtype=torch.bfloat16)
    b_sp = bind_mixed_trellis(t0_sp, t1_sp, mapping, descriptor, rot_sp, launch_s32, gate_experts=(2, 2), up_experts=(2, 2))
    assert b_sp.fitq_ws_a8_accum_shift is not None and b_sp.fitq_ws_a8_accum_shift <= -20
    buf_s32.output.fill_(float("nan"))
    got_sp = run_bound_mixed_trellis(x_sp, wts_sp, ids_sp, b_sp, buf_s32).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(got_sp).all(), "q_shift < -126 split produced non-finite output"
    assert torch.equal(got_sp, torch.zeros_like(got_sp)), (
        f"q_shift < -126 exact opposite-sign cancellation failed (max_abs={got_sp.abs().max().item()})"
    )

    # 4. Subnormal a_sc * |wt| > 0 (e_bits==0 lifted to 1) with large srow=65504, svh=65504:
    #    x ~ 0.01 -> a_sc ~ 2^-19, wt = 2^-112 -> a_sc * |wt| ~ 2^-131 (strictly FP32 subnormal, e_bits==0!),
    #    while srow*svh = 65504^2 lifts true output to ~ 2^-90 (normal FP32).
    s0_sub = torch.full_like(tiers[0].w2_global_scale, 65504.0)
    s1_sub = torch.full_like(tiers[1].w2_global_scale, 65504.0)
    rot_sub_u = replace(rotations, down_svh=torch.ones_like(rotations.down_svh))
    rot_sub = replace(rotations, down_svh=torch.full_like(rotations.down_svh, 65504.0))
    t0_sub = replace(tiers[0], w2_global_scale=s0_sub)
    t1_sub = replace(tiers[1], w2_global_scale=s1_sub)
    x_sub = (x_rand * 0.01).to(device=device, dtype=torch.bfloat16)
    wts_sub = torch.full((capacity, top_k), float(2.0**-112), dtype=torch.float32, device=device)
    b_sub_ref = bind_mixed_trellis(t0_u, t1_u, mapping, descriptor, rot_sub_u, launch_a16, gate_experts=(2, 2), up_experts=(2, 2))
    b_sub_s32 = bind_mixed_trellis(t0_sub, t1_sub, mapping, descriptor, rot_sub, launch_s32, gate_experts=(2, 2), up_experts=(2, 2))
    buf_a16.output.fill_(float("nan"))
    buf_s32.output.fill_(float("nan"))
    ref_sub_u = run_bound_mixed_trellis(x_sub, torch.ones_like(wts_sub), ids_all, b_sub_ref, buf_a16).clone().double().cpu()
    got_sub = run_bound_mixed_trellis(x_sub, wts_sub, ids_all, b_sub_s32, buf_s32).clone()
    torch.cuda.synchronize(device)
    assert torch.isfinite(got_sub).all() and torch.isfinite(ref_sub_u).all()
    assert got_sub.abs().max().item() > 0.0, "subnormal a_sc*|wt| was dropped to zero!"
    rf_sub = ref_sub_u * (65504.0 * 65504.0 * float(2.0**-112))
    cf_sub = got_sub.double().cpu()
    sub_norm_scale = float(rf_sub.abs().max())
    rf_n, cf_n = rf_sub / sub_norm_scale, cf_sub / sub_norm_scale
    rel_sub = float(torch.linalg.norm(cf_n - rf_n) / torch.linalg.norm(rf_n))
    cos_sub = float(torch.nn.functional.cosine_similarity(cf_n.flatten(), rf_n.flatten(), dim=0))
    assert rel_sub < 0.03 and cos_sub > 0.999, f"subnormal lift rel_l2={rel_sub}, cos={cos_sub}"

    # 5. Extreme per-expert 1000x dynamic range outlier + accum_bits=64 full parity, shuffled-topk & graph replay.
    s0_out = torch.ones_like(tiers[0].w2_global_scale).view(2, hidden)
    s0_out[0] = 1000.0  # outlier expert
    s1_out = torch.ones_like(tiers[1].w2_global_scale)
    t0_out = replace(tiers[0], w2_global_scale=s0_out.reshape(-1).contiguous())
    t1_out = replace(tiers[1], w2_global_scale=s1_out)
    x_out = (x_rand * 0.005).to(device=device, dtype=torch.bfloat16)
    ids_small_exp = torch.tensor([[1, 2, -1, -1]], device=device, dtype=torch.int32).expand(capacity, top_k).contiguous()
    # s32: strictly overflow-free & finite.
    _ref32, got32_out, _ = _run_pair(t0_out, t1_out, rotations, x_out, wts_pos, ids_all, launch_s32, buf_s32)
    assert torch.isfinite(got32_out).all()
    # s64: full parity on BOTH all experts and 1000x-smaller experts + shuffled-topk bitwise equal + graph replay!
    ref64_all, got64_all, b_s64 = _run_pair(t0_out, t1_out, rotations, x_out, wts_pos, ids_all, launch_s64, buf_s64)
    ref64_sm, got64_sm, _ = _run_pair(t0_out, t1_out, rotations, x_out, wts_pos, ids_small_exp, launch_s64, buf_s64)
    for tag, rf_t, cf_t in (("s64_all", ref64_all, got64_all), ("s64_small_exp", ref64_sm, got64_sm)):
        assert torch.isfinite(cf_t).all()
        rf_d, cf_d = rf_t.double().cpu(), cf_t.double().cpu()
        rel = float(torch.linalg.norm(cf_d - rf_d) / torch.linalg.norm(rf_d))
        cos = float(torch.nn.functional.cosine_similarity(cf_d.flatten(), rf_d.flatten(), dim=0))
        assert rel < 0.015 and cos > 0.99985, f"{tag}: rel_l2={rel}, cos={cos}"
    perm4 = torch.tensor([3, 1, 2, 0], device=device)
    buf_s64.output.fill_(float("nan"))
    got64_shuf = run_bound_mixed_trellis(
        x_out, wts_pos[:, perm4].contiguous(), ids_all[:, perm4].contiguous(), b_s64, buf_s64
    ).clone()
    torch.cuda.synchronize(device)
    assert torch.equal(got64_all, got64_shuf), "s64 shuffled topk nondeterministic"
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_bound_mixed_trellis(x_out, wts_pos, ids_all, b_s64, buf_s64)
    buf_s64.output.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(buf_s64.output[:capacity], got64_all)


@pytest.mark.parametrize("bits", [(4, 1046)])
@pytest.mark.parametrize("budget_nt", [None, 1])
def test_fitq_ws_a16_arrive_finalize_partial_routes(monkeypatch, budget_nt, bits):
    """SM121 WS A16 arrive-finalize FC2 (t4/q4k6 kernels): tokens with
    every, some or no valid route (``-1`` ids), one or several column slices,
    repeated calls (arrival counters are rebuilt per call) and CUDA-graph replay
    stay bitwise to the oracle."""
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a16_af

    kernel_cls = fitq_ws_a16_af.W4A16MixedTrellisFitqWSAFKernel
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    cc = (int(props.major), int(props.minor))
    sms = int(props.multi_processor_count)
    hidden, intermediate, tile = 1024, 512, (64, 256, 64, 256)
    experts, top_k, cap, blk = 4, 4, 256, 64
    modes = []
    orig_init = kernel_cls.__init__

    def _track(self, *a, **kw):
        if budget_nt is not None:
            routes = int(kw["driver"].size_m) * top_k
            self.AF_L2_BUDGET = routes * (intermediate + budget_nt * tile[3]) * 2
        orig_init(self, *a, **kw)
        modes.append((bool(self.ws_fc2_in_kernel_finalize), int(self.ws_fc2_n_slices)))

    monkeypatch.setattr(kernel_cls, "__init__", _track)
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, intermediate, tile, "silu", device, seed=647_001, bits=bits)
    slots = max_packed_route_slots(cap * top_k, blk, experts)
    launch = compile_mixed_trellis(
        size_m=cap, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + blk - 1) // blk, sms=sms,
        max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=blk,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        warp_specialized=True, ws_dynamic_tiles=True)
    if cc == (12, 1):
        n_slices = hidden // tile[3] if budget_nt == 1 else 1
        assert modes and modes[-1] == (True, n_slices), modes
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(2, 2), up_experts=(2, 2))
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
    rng = torch.Generator(device="cpu").manual_seed(647)
    x = (torch.randn((cap, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(cap)])
    # Token t keeps (t + top_k) % (top_k + 1) of its routes: all, none, one, ...
    for t in range(cap):
        drop = torch.randperm(top_k, generator=rng)[: top_k - (t + top_k) % (top_k + 1)]
        ids[t, drop] = -1
    ids = ids.to(device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((cap, top_k), generator=rng), dim=-1).to(device)
    for rows in (1, 5, 130, cap):
        buffers.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize(device)
        expected = reference_fitq_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=tile[0])
        assert_bitwise_equal(actual, expected, f"ws a16 arrive {bits} rows={rows} budget={budget_nt}")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_bound_mixed_trellis(x, weights, ids, binding, buffers)
    for _ in range(2):
        buffers.output.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize(device)
        assert_bitwise_equal(buffers.output, expected, f"ws a16 arrive {bits} graph budget={budget_nt}")
    # An FP16 row buffer 16 bytes off a 128-byte line (a valid 16-byte-aligned
    # view): the finalize keeps its L2 lines instead of discarding them.
    fc2_store = torch.empty(buffers.fc2.numel() + 8, dtype=buffers.fc2.dtype, device=device)
    buffers.fc2 = fc2_store[8:].view(buffers.fc2.shape)
    assert buffers.fc2.data_ptr() % 16 == 0 and buffers.fc2.data_ptr() % 128 != 0
    for rows in (130, cap):
        buffers.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize(device)
        expected = reference_fitq_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=tile[0])
        assert_bitwise_equal(
            actual, expected, f"ws a16 arrive {bits} fc2+16B rows={rows} budget={budget_nt}")


@pytest.mark.parametrize("mode,reply", [("a16", "bf16"), ("shared", "bf16"), ("tile", "fp32"),
                                        ("route", "bf16"), ("broadcast", "bf16")])
@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_segments_boundary_and_replay(mode, reply, k6):
    """A merged launch must reproduce two independent members, including high pool offsets."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import make_mixed_trellis_segment_buffers

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, tile, capacity = 256, (64, 128, 64, 128), 256
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, hidden, tile, "silu", device, seed=623_000, bits=(4, k6))
    broadcast = mode in ("shared", "broadcast")
    if broadcast:
        g = rotations.gate_suh[:1]
        rotations = replace(rotations, gate_suh=g, up_suh=g if mode == "shared" else rotations.up_suh[:1])
    args = dict(_BASE, tier1_bits=k6, size_m=capacity, hidden_size=hidden, max_m_blocks=16, sms=props.multi_processor_count,
                max_shared_mem=props.shared_memory_per_block_optin, full_rotation_output_dtype=reply,
                rotation_input_dtype="bf16", warp_specialized=True, ws_dynamic_tiles=True,
                activations="a16" if mode == "a16" else "a8", ws_prerotate=mode in ("route", "shared", "broadcast"),
                broadcast_suh=broadcast, ws_shared_fc1_rotation=mode == "shared")
    plain, merged = [compile_mixed_trellis(**args, row_addresses=seg) for seg in (False, True)]
    assert plain.compiled is not merged.compiled
    bound, segmented = [
        bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch, gate_experts=(2, 2), up_experts=(2, 2))
        for launch in (plain, merged)]
    flat = make_mixed_trellis_buffers(plain, device=device, sms=args["sms"])
    dtype = torch.bfloat16 if reply == "bf16" else torch.float32
    # Place the second input and first reply more than 2 GiB from their peers.
    span = (1 << 31) + 4096
    pool = torch.empty(span + (capacity + 2) * hidden * 8, dtype=torch.uint8, device=device)
    rng = torch.Generator(device=device).manual_seed(623)
    for m, split in ((79, 15), (capacity, 127)):
        buf = make_mixed_trellis_segment_buffers(merged, rows=m, device=device, sms=args["sms"])
        sources, replies = [], []
        for start, count in ((0, split), (span, m - split)):
            src = pool[start:start + count * hidden * 2].view(torch.bfloat16).view(count, hidden)
            sources.append(src)
        for start, count in ((span, split), (0, m - split)):
            offset = start + capacity * hidden * 2
            replies.append(pool[offset:offset + (count + 2) * hidden * dtype.itemsize].view(dtype).view(-1, hidden))
        def addresses(members):
            return torch.cat([t.data_ptr() + torch.arange(len(t), device=device) * t.stride(0) * t.element_size()
                              for t in members])
        tables = addresses(sources)
        buf.output.copy_(addresses([t[1:-1] for t in replies]))
        ids = torch.rand((m, 4), generator=rng, device=device).topk(2).indices.int()
        wts = torch.randn((m, 2), generator=rng, device=device).softmax(-1)
        for src in sources:
            src.normal_(std=0.05, generator=rng)
        run_bound_mixed_trellis(tables, wts, ids, segmented, buf)
        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("FITQ segment capture"), torch.cuda.graph(graph):
            run_bound_mixed_trellis(tables, wts, ids, segmented, buf)
        for reverse in (False, True):
            for src, dst in zip(sources, replies):
                src.normal_(std=0.05, generator=rng)
                dst.fill_(17)
            if reverse:
                tables.copy_(tables.flip(0))
                buf.output.copy_(buf.output.flip(0))
                ids.copy_(ids.flip(0))
            x = torch.cat(sources)
            if reverse:
                x = x.flip(0)
            parts = (slice(None, m - split), slice(m - split, None)) if reverse else (
                slice(None, split), slice(split, None))
            expected = torch.cat([run_bound_mixed_trellis(x[s], wts[s], ids[s], bound, flat).clone()
                                  for s in parts])
            if mode == "a16":
                oracle = reference_fitq_routed_moe(x, ids, wts, gate, up, down, rotations, activation="silu",
                                                    swiglu_limit=None, output_dtype=dtype, tile_k=tile[0])
                assert_bitwise_equal(expected, oracle)
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            with kernel_resolution_guard("FITQ segment replay"):
                graph.replay()
                torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            actual = torch.cat([t[1:-1] for t in replies])
            assert_bitwise_equal(actual.flip(0) if reverse else actual, expected, mode)
            for t in replies:
                assert (t[[0, -1]] == 17).all()
        ids.fill_(-1)
        graph.replay()
        for t in replies:
            assert not torch.count_nonzero(t[1:-1])
        torch.cuda.synchronize()
        graph.reset()
@pytest.mark.parametrize("bits", [(4, 1046), (2020, 2030)])
def test_fitq_sm120_large_prefill_tail_and_replay(bits):
    """Exercise the large-capacity policies with partial and full 64-row blocks.

    Put the four generated experts at the end of a 512-expert pool for
    split trellises. The final two K6 up projections start beyond 2 GiB.
    """
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("SM120 prefill policy")
    props = torch.cuda.get_device_properties(device)
    hidden, inter, topk, capacity = 2048, 1536, 4, 4096
    tile = (64, 256, 64, 256)
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, inter, tile, "silu", device, seed=79810, bits=bits)
    reference_rotations = rotations
    prefix = 508 if bits[0] == 4 else 0
    slots = (2, prefix + 2)
    if prefix:
        def tail(tensor, planes):
            src = tensor.view(planes, 2, -1)
            out = tensor.new_empty((planes, slots[1], src.shape[2]))
            out[:, -2:].copy_(src)
            return out.flatten()

        high = tiers[1]
        w13 = tail(high.w13, 2)
        assert w13.view(2, slots[1], -1)[1, -2].data_ptr() - w13.data_ptr() > 2**31
        tiers[1] = replace(
            high, num_experts=slots[1], w13=w13, w2=tail(high.w2, 1),
            w13_global_scale=high.w13_global_scale.view(2, 2, -1).repeat(1, slots[1] // 2, 1).flatten(),
            w2_global_scale=high.w2_global_scale.repeat(slots[1] // 2))
        rotations = MixedTrellisRotations(**{
            name: getattr(rotations, name).repeat(sum(slots) // 4, 1)
            for name in ("intermediate", "gate_suh", "up_suh", "down_svh")
        })
        mapping, descriptor = build_projection_tiered_maps(
            *[(1,) * prefix + row for row in (GATE_TIERS, UP_TIERS, DOWN_TIERS)],
            tier_slots=slots, device=device)

    gen = torch.Generator().manual_seed(79811)
    rows = 131
    x = (torch.randn(rows, hidden, generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(4, generator=gen) for _ in range(rows)]).to(device, torch.int32)
    routed_ids = ids + prefix
    weights = torch.softmax(torch.randn(rows, topk, generator=gen), dim=-1).to(device)
    packed = max_packed_route_slots(capacity * topk, 64, sum(slots))
    expected = reference_fitq_routed_moe(
        x, ids, weights, gate, up, down, reference_rotations,
        activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64)
    for activations in ("a16", "a8"):
        launch = compile_mixed_trellis(
            size_m=capacity, hidden_size=hidden, intermediate_size=inter, top_k=topk,
            tier0_num_experts=slots[0], tier1_num_experts=slots[1], route_num_experts=sum(slots),
            max_m_blocks=(packed + 63) // 64, sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin, force_tile_config=tile,
            tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=64,
            rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
            warp_specialized=True, activations=activations)
        binding = bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch)
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)

        def run(m):
            return run_bound_mixed_trellis(x[:m], weights[:m], routed_ids[:m], binding, buffers)

        for m in (17, rows):
            run(m)
        with kernel_resolution_guard("large FITQ prefill"):
            for m in (17, rows):
                actual = run(m)
                if activations == "a16":
                    assert_bitwise_equal(actual, expected[:m], f"large FITQ {bits} rows={m}")
                else:
                    ref = expected[:m].float()
                    assert (actual.float() - ref).norm() / ref.norm() < 0.025
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run(rows)
            unmutated = actual.clone()
            x.neg_()
            mutated = run(rows).clone()
            assert not torch.equal(mutated, unmutated)
            buffers.output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            assert torch.equal(buffers.output[:rows], mutated)
            x.neg_()


@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_sm120_k4_a8_shared_suh_dynamic_claims_are_bitwise_static(k6):
    """Shared-SUH K4 A8 claims tiles dynamically at long capacities with the static bits.

    The FC2 reduction is exact fixed point, so neither the claim order nor
    the capacity changes the result: compare the explicit static and dynamic
    kernels at 512 rows, and the long-capacity default against both.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("SM120 prefill policy")
    props = torch.cuda.get_device_properties(device)
    hidden, inter, topk, experts = 2048, 1536, 4, 4
    tile = (64, 256, 64, 256)
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, inter, tile, "silu", device, seed=697_101, bits=(4, k6))
    suh = rotations.gate_suh[:1].contiguous()
    rotations = replace(rotations, gate_suh=suh, up_suh=suh)
    reference_rotations = replace(rotations, gate_suh=suh.expand(experts, -1), up_suh=suh.expand(experts, -1))
    gen = torch.Generator().manual_seed(697_102)
    rows = 512
    x = (torch.randn(rows, hidden, generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=gen) for _ in range(rows)]).to(device, torch.int32)
    weights = torch.softmax(torch.randn(rows, topk, generator=gen), dim=-1).to(device)

    def build(capacity, **extra):
        packed = max_packed_route_slots(capacity * topk, 64, experts)
        launch = compile_mixed_trellis(
            size_m=capacity, hidden_size=hidden, intermediate_size=inter, top_k=topk,
            tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts,
            max_m_blocks=(packed + 63) // 64, sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin, force_tile_config=tile,
            tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq", moe_block_size=64,
            rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", broadcast_suh=True,
            warp_specialized=True, activations="a8", **extra)
        binding = bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch,
                                     gate_experts=(2, 2), up_experts=(2, 2))
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=props.multi_processor_count)
        return lambda m: run_bound_mixed_trellis(x[:m], weights[:m], ids[:m], binding, buffers).clone()

    static = build(rows, ws_dynamic_tiles=False)
    arms = {"dynamic": build(rows, ws_dynamic_tiles=True), "long default": build(4096)}
    for m in (17, 131, rows):
        want = static(m)
        expected = reference_fitq_routed_moe(
            x[:m], ids[:m], weights[:m], gate, up, down, reference_rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64).float()
        assert (want.float() - expected).norm() / expected.norm() < 0.025
        for name, run in arms.items():
            assert_bitwise_equal(run(m), want, f"shared-SUH K4 A8 {name} rows={m}")
            assert_bitwise_equal(run(m), want, f"shared-SUH K4 A8 {name} repeat rows={m}")


@pytest.mark.parametrize("bits", [(4, 1046), (2020, 2030)])
@pytest.mark.parametrize("broadcast_suh", [False, True])
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_fitq_sm120_m128_a8_odd_even_pairing_and_bitwise_base(bits, broadcast_suh, srow_dtype):
    """SM120 M=128 shared weight decode is bitwise identical to Base M=64 across 1..5-block runs,
    partial tails, empty experts, heterogeneous tiers, live row counts, and frozen CUDA graphs."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe._shared.kernels.w4a16.fitq_sm120_a8_m128 import sm120_m128_a8_override

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("SM120 M=128 A8 prefill")
    props = torch.cuda.get_device_properties(device)
    hidden, inter, topk, experts, capacity = 2048, 1536, 4, 16, 1024
    tile = (64, 256, 64, 256)

    # Build 16 experts (8 tier0 + 8 tier1) by repeating the 4-expert heterogeneous fixture.
    # avg_routes = 1024 * 4 // 16 = 256 -> engages BOTH ws_m128_fc1 and ws_m128_fc2 by default!
    tiers_4, _m4, _d4, rot_4, g4, u4, d4 = _fixture(
        hidden, inter, tile, "silu", device, seed=697_200 + bits[0], bits=bits, srow_dtype=srow_dtype
    )
    tiers = []
    for t in tiers_4:
        w13 = t.w13.view(2, 2, -1).repeat(1, 4, 1).flatten().contiguous()
        w2 = t.w2.view(1, 2, -1).repeat(1, 4, 1).flatten().contiguous()
        w13_s = t.w13_global_scale.view(2, 2, -1).repeat(1, 4, 1).flatten().contiguous()
        w2_s = t.w2_global_scale.repeat(4).contiguous()
        tiers.append(replace(t, num_experts=8, w13=w13, w2=w2, w13_global_scale=w13_s, w2_global_scale=w2_s))
    rotations = MixedTrellisRotations(**{
        nm: getattr(rot_4, nm).repeat(4, 1).contiguous()
        for nm in ("intermediate", "gate_suh", "up_suh", "down_svh")
    })
    gate = list(g4) * 4
    up = list(u4) * 4
    down = list(d4) * 4
    mapping, descriptor = build_projection_tiered_maps(
        GATE_TIERS * 4, UP_TIERS * 4, DOWN_TIERS * 4, tier_slots=(8, 8), device=device
    )
    ref_rotations = rotations
    if broadcast_suh:
        suh = rotations.gate_suh[:1].contiguous()
        rotations = replace(rotations, gate_suh=suh, up_suh=suh)
        ref_rotations = replace(
            ref_rotations, gate_suh=suh.expand(experts, -1), up_suh=suh.expand(experts, -1)
        )

    # Construct exact per-expert route counts exercising:
    #   e0: 51 (1 partial singleton), e1: 64 (1 exact singleton),
    #   e2: 128 (2 full = 1 pair), e3: 179 (3 blks = 1 pair + 1 partial odd tail),
    #   e4: 256 (4 full = 2 pairs), e5: 301 (5 blks = 2 pairs + 1 partial odd tail),
    #   e6: 0 (empty expert), e7..e15: evenly split remainder (~346 each <= capacity).
    gen = torch.Generator(device="cpu").manual_seed(697_210 + bits[1])
    x = (torch.randn(capacity, hidden, generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    targets = [51, 64, 128, 179, 256, 301, 0]
    leftover = capacity * topk - sum(targets)
    n_rem = experts - len(targets)
    base_q, extra = divmod(leftover, n_rem)
    targets.extend(base_q + (1 if i < extra else 0) for i in range(n_rem))
    rem = list(targets)
    ids_rows = []
    for _tok in range(capacity):
        avail = sorted((e for e in range(experts) if rem[e] > 0), key=lambda e: -rem[e])
        pick = avail[:topk]
        for e in pick:
            rem[e] -= 1
        ids_rows.append(pick)
    assert all(r == 0 for r in rem)
    ids = torch.tensor(ids_rows, dtype=torch.int32, device=device)
    weights = torch.softmax(torch.randn(capacity, topk, generator=gen), dim=-1).to(device)

    packed = max_packed_route_slots(capacity * topk, 64, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=inter, top_k=topk,
        tier0_num_experts=8, tier1_num_experts=8, route_num_experts=experts,
        max_m_blocks=(packed + 63) // 64, sms=props.multi_processor_count,
        max_shared_mem=props.shared_memory_per_block_optin, force_tile_config=tile,
        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=64,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        broadcast_suh=broadcast_suh, warp_specialized=True, activations="a8", fitq_srow_bytes=srow_dtype.itemsize,
    )
    launch_m128 = compile_mixed_trellis(**common)
    with sm120_m128_a8_override({"m128_fc1": False, "m128_fc2": False}):
        launch_base = compile_mixed_trellis(**common)
    b_m128 = bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch_m128)
    b_base = bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch_base)
    buf_m128 = make_mixed_trellis_buffers(launch_m128, device=device, sms=props.multi_processor_count)
    buf_base = make_mixed_trellis_buffers(launch_base, device=device, sms=props.multi_processor_count)

    for m in (17, 131, 317, capacity):
        buf_base.output.fill_(float("nan"))
        buf_m128.output.fill_(float("nan"))
        want = run_bound_mixed_trellis(x[:m], weights[:m], ids[:m], b_base, buf_base).clone()
        got = run_bound_mixed_trellis(x[:m], weights[:m], ids[:m], b_m128, buf_m128).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(got).all() and torch.count_nonzero(got) > 0
        assert_bitwise_equal(got, want, f"M=128 bits={bits} bcast={broadcast_suh} rows={m}")
        if m in (17, 131):
            expected = reference_fitq_routed_moe(
                x[:m], ids[:m], weights[:m], gate, up, down, ref_rotations,
                activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64,
            ).float()
            assert (got.float() - expected).norm() / expected.norm() < 0.025

    # Frozen CUDA graph replay with mutated inputs & zero replay allocations.
    with kernel_resolution_guard(f"M=128 graph bits={bits} bcast={broadcast_suh}"):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_bound_mixed_trellis(x, weights, ids, b_m128, buf_m128)
        x.neg_()
        mutated_want = run_bound_mixed_trellis(x, weights, ids, b_base, buf_base).clone()
        buf_m128.output.fill_(float("nan"))
        before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
        assert_bitwise_equal(buf_m128.output[:capacity], mutated_want, "M=128 mutated graph replay")


@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_sm120_m128_a8_bigpool_int64_addressing(k6):
    """M=128 FC1 and FC2 use 64-bit Int64 addressing for expert pools extending past 2 GiB."""
    from b12x.moe._shared.kernels.w4a16.fitq_sm120_a8_m128 import sm120_m128_a8_override

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("SM120 M=128 A8 bigpool")
    props = torch.cuda.get_device_properties(device)
    hidden, inter, topk, capacity = 2048, 1536, 4, 4096
    tile = (64, 256, 64, 256)
    tiers, _m, _d, rotations, gate, up, down = _fixture(
        hidden, inter, tile, "silu", device, seed=697_301, bits=(4, k6)
    )
    prefix = 508
    slots = (2, prefix + 2)

    def tail(tensor, planes):
        src = tensor.view(planes, 2, -1)
        out = tensor.new_empty((planes, slots[1], src.shape[2]))
        out[:, -2:].copy_(src)
        return out.flatten()

    high = tiers[1]
    w13 = tail(high.w13, 2)
    assert w13.view(2, slots[1], -1)[1, -2].data_ptr() - w13.data_ptr() > 2**31
    tiers[1] = replace(
        high, num_experts=slots[1], w13=w13, w2=tail(high.w2, 1),
        w13_global_scale=high.w13_global_scale.view(2, 2, -1).repeat(1, slots[1] // 2, 1).flatten(),
        w2_global_scale=high.w2_global_scale.repeat(slots[1] // 2),
    )
    rot_big = MixedTrellisRotations(**{
        nm: getattr(rotations, nm).repeat(sum(slots) // 4, 1)
        for nm in ("intermediate", "gate_suh", "up_suh", "down_svh")
    })
    mapping, descriptor = build_projection_tiered_maps(
        *[(1,) * prefix + row for row in (GATE_TIERS, UP_TIERS, DOWN_TIERS)],
        tier_slots=slots, device=device,
    )
    gen = torch.Generator().manual_seed(697_302)
    rows = 320  # 320 * 4 / 4 = 320 routes/expert -> 5 blocks/expert (2 pairs + 1 odd tail!)
    x = (torch.randn(rows, hidden, generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(4, generator=gen) for _ in range(rows)]).to(device, torch.int32)
    routed_ids = ids + prefix
    weights = torch.softmax(torch.randn(rows, topk, generator=gen), dim=-1).to(device)
    packed = max_packed_route_slots(capacity * topk, 64, sum(slots))
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=inter, top_k=topk,
        tier0_num_experts=slots[0], tier1_num_experts=slots[1], route_num_experts=sum(slots),
        max_m_blocks=(packed + 63) // 64, sms=props.multi_processor_count,
        max_shared_mem=props.shared_memory_per_block_optin, force_tile_config=tile,
        tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq", moe_block_size=64,
        rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        warp_specialized=True, activations="a8",
    )
    with sm120_m128_a8_override({"m128_fc1": True, "m128_fc2": True}):
        launch_m128 = compile_mixed_trellis(**common)
    with sm120_m128_a8_override({"m128_fc1": False, "m128_fc2": False}):
        launch_base = compile_mixed_trellis(**common)
    b_m128 = bind_mixed_trellis(*tiers, mapping, descriptor, rot_big, launch_m128)
    b_base = bind_mixed_trellis(*tiers, mapping, descriptor, rot_big, launch_base)
    buf_m128 = make_mixed_trellis_buffers(launch_m128, device=device, sms=props.multi_processor_count)
    buf_base = make_mixed_trellis_buffers(launch_base, device=device, sms=props.multi_processor_count)
    for m in (17, 131, rows):
        want = run_bound_mixed_trellis(x[:m], weights[:m], routed_ids[:m], b_base, buf_base).clone()
        got = run_bound_mixed_trellis(x[:m], weights[:m], routed_ids[:m], b_m128, buf_m128).clone()
        torch.cuda.synchronize(device)
        assert_bitwise_equal(got, want, f"M=128 >2GiB bigpool rows={m}")
        if m == 131:
            expected = reference_fitq_routed_moe(
                x[:m], ids[:m], weights[:m], gate, up, down, rotations,
                activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64,
            ).float()
            assert (got.float() - expected).norm() / expected.norm() < 0.025

@pytest.mark.parametrize("marker", [10325, 10235, 10345, 1035, 4, 2030])
@pytest.mark.parametrize("capacity,block,ws", [(16, 8, None), (256, 64, "dynamic")])
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_flat_a16_native_routes(marker, capacity, block, ws, srow_dtype):
    units = None if marker == 4 else (fitq2_unit(marker),) * 2
    _check_bitwise_against_oracle(
        capacity, block, False, ws, (512, 256, (64, 256, 64, 256)),
        (marker, marker), assign=UNIFORM_TIERS, units=units, srow_dtype=srow_dtype,
    )


@pytest.mark.parametrize("bits", [(4, 1046), (2030, 4)])
@pytest.mark.parametrize("capacity,block,ws", [(16, 8, None), (256, 64, "dynamic")])
def test_fitq2_glm_flash_swiglu_limit_10(bits, capacity, block, ws):
    """GLM Flash swiglu_limit=10.0 on decode and WS A16 with FP32 s_row."""
    units = None if 1046 in bits else tuple(None if key == 4 else fitq2_unit(key) for key in bits)
    _check_bitwise_against_oracle(
        capacity, block, False, ws, (512, 256, (64, 256, 64, 256)), bits,
        units=units, srow_dtype=torch.float32, swiglu_limit=10.0,
    )


@pytest.mark.parametrize("marker", [10325, 10235, 10345, 1035])
def test_flat_a16_native_golden_fragments(marker):
    """Exact packed FP16 Option-C fragments for fractional/k5 codes against fitq2_trellis."""
    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_codes_to_half2x4,
        fitq2_load_lane_codes_shared,
    )

    code = CODES[marker]
    code2 = FITQ2_NAMES[marker]
    width = ref2.CODES[code2].words
    rng = np.random.default_rng(922 + marker)
    tiles = [rng.integers(0, 2**32, size=width, dtype=np.uint64).astype("<u4") for _ in range(14)]
    tiles += [np.zeros(width, "<u4"), np.full(width, 0xFFFFFFFF, "<u4")]
    words_np = np.stack(tiles)
    q = ref2.decode_codes(words_np.tobytes(), code2)
    steps = q.reshape(16, 64, 4)[:, ref2.LANE_STEPS, :]
    expected = ref2.bf16_fragment(steps, code2).to(torch.float16).reshape(16, 32, 8)
    words = torch.from_numpy(words_np.astype(np.int64).astype(np.int32).reshape(-1)).cuda()
    out = torch.empty(16 * 128, dtype=torch.int32, device="cuda")

    @cute.kernel
    def decode(weights: cute.Tensor, output: cute.Tensor):
        lane = cute.arch.thread_idx()[0]
        tile = cute.arch.block_idx()[0]
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout(width), byte_alignment=16)
        for i in range(lane, width, 32):
            buf[i] = weights[tile * Int32(width) + i]
        cute.arch.sync_threads()
        r0, r1 = fitq2_load_lane_codes_shared(shared_ptr_to_u32(buf.iterator), lane, code)
        pairs = fitq2_codes_to_half2x4(r0, r1, code)
        for j in cutlass.range_constexpr(4):
            output[tile * Int32(128) + lane * Int32(4) + Int32(j)] = Int32(pairs[j])

    @cute.jit
    def launch(weights: cute.Tensor, output: cute.Tensor, stream):
        decode(weights, output).launch(grid=(16, 1, 1), block=(32, 1, 1), stream=stream)

    launch(from_dlpack(words), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    assert torch.equal(out.view(torch.float16).cpu().reshape(16, 32, 8), expected)


# Ordered by physical width, independent of the production pair registry.
_A16_WIDTHS = (2020, 10325, 2030, 10235, 4, 10345, 1035)
_A16_PAIRS = [pair for gap in (1, 2) for pair in zip(_A16_WIDTHS, _A16_WIDTHS[gap:])]


@pytest.mark.parametrize("bits,assign,srow_dtype", [
    *((pair, None, torch.float16) for pair in _A16_PAIRS),
    *(((2030, 4), assign, dtype)
      for assign in (UNIFORM_TIERS, ((1,) * 4,) * 3, (GATE_TIERS, GATE_TIERS, DOWN_TIERS))
      for dtype in (torch.float16, torch.float32)),
])
@pytest.mark.parametrize("capacity,block,ws", [(16, 8, None), (256, 64, "dynamic")])
def test_paired_a16_native_routes(bits, assign, srow_dtype, capacity, block, ws):
    units = tuple(None if key == 4 else fitq2_unit(key) for key in bits)
    _check_bitwise_against_oracle(
        capacity, block, False, ws, (512, 256, (64, 256, 64, 256)), bits, assign=assign, units=units,
        header_only=assign in (UNIFORM_TIERS, ((1,) * 4,) * 3), srow_dtype=srow_dtype,
    )


@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_fitq2_fq23_ws_a16_scales(srow_dtype):
    """The native fq2/fq3 WS path uses both scale widths at production geometry."""
    _check_bitwise_against_oracle(
        1024, 64, False, "dynamic", (2048, 512, (64, 256, 64, 256)), (2020, 2030),
        srow_dtype=srow_dtype,
    )


@pytest.mark.parametrize("bits", [*_A16_PAIRS, (4, 1046)])
@pytest.mark.parametrize("capacity,block,ws", [(16, 8, None), (256, 64, "dynamic")])
def test_fitq2_fp32_paired_routes(bits, capacity, block, ws):
    units = None if 1046 in bits else tuple(
        None if key == 4 else fitq2_unit(key) for key in bits)
    _check_bitwise_against_oracle(
        capacity, block, False, ws, (512, 256, (64, 256, 64, 256)), bits,
        units=units, srow_dtype=torch.float32,
    )


def test_paired_a16_m1_order():
    """Every live decode length uses m1's K64 fold, also across the prefill boundary."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, experts, top_k = 512, 256, 4, 2
    bits = (2030, 4)
    tile = (64, 256, 64, 256)
    tiers, mapping, descriptor, rotations, gate, up, down, counts = _tiered_fixture(
        hidden, intermediate, tile, "silu", device, seed=923_034, bits=bits, magnitude=True,
    )
    rng = torch.Generator(device="cpu").manual_seed(923)
    x = (torch.randn((128, hidden), generator=rng) * 0.0125).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(128)]).to(
        device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((128, top_k), generator=rng), dim=-1).to(device)
    expected = reference_fitq_routed_moe(
        x, ids, weights, gate, up, down, rotations,
        activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64,
    )
    assert expected.isfinite().all() and expected.any()
    for cap in (1, 16, 80, 128, 256):
        block = 8 if cap <= 128 else 64
        slots = max_packed_route_slots(cap * top_k, block, experts)
        launch = compile_mixed_trellis(
            size_m=cap, hidden_size=hidden, intermediate_size=intermediate,
            tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0],
            route_num_experts=experts, top_k=top_k, max_m_blocks=(slots + block - 1) // block,
            sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
            moe_block_size=block, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
            warp_specialized=cap > 128, ws_dynamic_tiles=cap > 128,
        )
        binding = bind_mixed_trellis(
            *tiers, mapping, descriptor, rotations, launch,
            fitq_units=(fitq2_unit(2030), None),
        )
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
        if cap == 1:
            singles = torch.cat([
                run_bound_mixed_trellis(a, w, i, binding, buffers).clone()
                for a, w, i in zip(x.split(1), weights.split(1), ids.split(1), strict=True)
            ])
            assert_bitwise_equal(singles, expected, "paired A16 m1")
        else:
            for live in range(1, min(cap, 128) + 1):
                buffers.output.fill_(float("nan"))
                actual = run_bound_mixed_trellis(x[:live], weights[:live], ids[:live], binding, buffers)
                assert_bitwise_equal(actual, singles[:live], f"paired A16 m{cap} live={live}")


@pytest.mark.parametrize("marker", [2020, 10325, 2030, 10235, 4, 10345, 1035, 1046])
def test_flat_a8_native_imma(marker):
    """The actual SM120 consumer, one K128 block with unit activation scales.

    The SM12x IMMA instruction and SMEM protocol can run on either chip.
    Check all coordinates, including both output halves and both N tiles,
    against the independent CPU decoder and an integer matrix multiply.
    """
    from cutlass import Uint32
    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_stage_routed_words
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_sm120 import FitqMixedTrellisSM120WSA8Kernel
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_init, _mbar_arrive, _fence_mbar_init

    code = CODES[marker]
    words = ref2.CODES[FITQ2_NAMES[marker]].words
    proj = FitqProjection(128, 32, marker, 923, torch.device("cpu"))
    x = torch.randint(-127, 128, (64, 128), generator=torch.Generator().manual_seed(923), dtype=torch.int8)
    expected = x.long() @ proj.fragments.long()
    # FITQ 2.0 Option C uses natural k-order: swizzle each row's 16-byte chunks by row number.
    packed = x.reshape(64, 8, 16)
    rows = torch.arange(64)[:, None]
    payload = packed[rows, (rows ^ torch.arange(8)) % 8].view(torch.int32).flatten()
    meta = torch.stack([torch.ones(64).view(torch.int32), x.sum(1).int()], dim=1)
    w_staged = fitq2_stage_routed_words(proj.trellis.view(torch.int32), code).contiguous().flatten()
    staged = torch.cat([payload, meta.flatten(), w_staged]).cuda()
    out = torch.empty(64 * 32, dtype=torch.float32, device="cuda")
    n = staged.numel()

    class Probe(FitqMixedTrellisSM120WSA8Kernel):
        def __init__(self):
            self.ws_codes = (code, code)
            self.ws_q = marker not in (4, 1046)
            self.ws_flat_t4 = marker == 4
            self.ws_bits = (marker, marker)
            self.ws_native = marker not in (2020, 2030, 4, 1046)
            self.ws_wide = marker == 1035
            self.ws_tile_words = (words, words)
            self.ws_n16 = 2
            self.ws_a_stages, self.ws_bc_stages = 1, 2
            self.ws_a_off, self.ws_a_payload_bytes = 0, 64 * 128
            self.ws_a_slot = self.ws_bc_off = 64 * 136
            self.ws_bc_slot = 8 * words * 4
            self.ws_bar_a_full, self.ws_bar_a_empty = n * 4, n * 4 + 8
            self.ws_bar_bc_full, self.ws_bar_bc_empty = n * 4 + 16, n * 4 + 32

        @cute.kernel
        def dot(self, src: cute.Tensor, dst: cute.Tensor):
            lane = cute.arch.thread_idx()[0]
            smem = cutlass.utils.SmemAllocator()
            buf = smem.allocate_tensor(Int32, cute.make_layout(n + 12), byte_alignment=16)
            base = shared_ptr_to_u32(buf.iterator)
            for i in range(lane, n, 32):
                buf[i] = src[i]
            if lane == Int32(0):
                for j in cutlass.range_constexpr(6):
                    _mbar_init(base + Int32(4 * n + 8 * j), Int32(32))
                _fence_mbar_init()
            cute.arch.sync_threads()
            _mbar_arrive(base + Int32(self.ws_bar_a_full))
            _mbar_arrive(base + Int32(self.ws_bar_bc_full))
            _mbar_arrive(base + Int32(self.ws_bar_bc_full + 8))
            acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(64)]
            iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(64)]
            for i in cutlass.range_constexpr(64):
                acc[i][0] = Float32(0.0)
            self._ws_kloop_q_a8(0, 4, 128, acc, iacc, base, lane, Int32(0), Int32(0))
            for i in cutlass.range_constexpr(64):
                row = Int32(i // 16 * 16 + (i // 2 % 2) * 8) + (lane >> Int32(2))
                col = Int32(i // 8 % 2 * 16 + (i % 2) * 2 + (i // 4 % 2)) + (lane & Int32(3)) * Int32(4)
                dst[row * Int32(32) + col] = acc[i][0]

        @cute.jit
        def __call__(self, src: cute.Tensor, dst: cute.Tensor, stream):
            self.dot(src, dst).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    Probe()(from_dlpack(staged), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.testing.assert_close(out.cpu().reshape(64, 32), expected.float(), atol=0, rtol=0)


def test_flat_a8_prerotation_matches_pair_and_exact_sums():
    """Changing the quad assignment must leave every activation byte and scale unchanged."""
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import FitqMixedTrellisWSA8Kernel

    rows, hidden = 129, 2048

    class Rotation(FitqMixedTrellisWSA8Kernel):
        def __init__(self, flat):
            # Skips the driver build, so set every field the kernel reads:
            # gated gate/up planes, as in the (rows, 2, hidden) buffers below.
            self.driver = SimpleNamespace(activation_is_gated=True)
            self.hidden_size = hidden
            self.row_addresses = self.ws_needs_row_sum = False
            self.ws_flat_rotation = flat

        @cute.jit
        def __call__(self, x, data, meta, gate, up, stream):
            self.ws_token_prerotate_a8_kernel(x, data, meta, gate, up, Int32(rows)).launch(
                grid=(5, 1, 1), block=(256, 1, 1), stream=stream)

    rng = torch.Generator().manual_seed(923)
    x = torch.randn(rows, hidden, generator=rng).bfloat16().cuda()
    gate, up = [torch.randn(hidden, generator=rng).half().cuda() for _ in range(2)]

    def run(flat):
        data = torch.empty((rows, 2, hidden), dtype=torch.int8, device="cuda")
        meta = torch.empty((rows, 2, hidden // 128, 2), dtype=torch.int32, device="cuda")
        Rotation(flat)(*(from_dlpack(t.flatten()) for t in (x, data, meta, gate, up)),
                       cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return data, meta

    orig, pair = run(False)
    actual, flat = run(True)
    assert torch.equal(orig, actual)
    assert torch.equal(pair[..., 0], flat[..., 0])
    assert torch.equal(actual.reshape(rows, 2, -1, 128).sum(-1), flat[..., 1])


class _SkipA8Launch:
    """Drop a whole CTA launch while tracing the other half of a flat program."""

    def __call__(self, *args):
        return self

    def launch(self, **kwargs):
        pass


def _flat_a8_stage(monkeypatch, marker, *, fc1, **options):
    """Compile rotation + FC1 or FC2 alone, keeping production argument packing.

    Flat programs have one width each. Give the two stages independent cache
    keys and never expose a partial program to the production launch cache.
    """
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt

    compile_kernel = mt.b12x_compile

    def compile_stage(kernel, *args, compile_spec, **kwargs):
        assert kernel.ws_flat_rotation and kernel.ws_prerotate_a8
        assert not kernel.ws_fc2_in_kernel_finalize
        remove = (("ws_fc2_a8_kernel", "m128_fc2_a8_kernel", "coop_fc2_a8_kernel") if fc1 else
                  ("ws_token_prerotate_a8_kernel", "ws_fc1_act_a8_kernel", "m128_fc1_act_a8_kernel"))
        for name in remove:
            setattr(kernel, name, _SkipA8Launch())
        stage = "fc1" if fc1 else "fc2"
        spec = mt.KernelCompileSpec.from_key(
            f"test.fitq_a8.{stage}", compile_spec.version, (compile_spec.json_key, stage)
        )
        return compile_kernel(kernel, *args, compile_spec=spec, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(mt, "_CACHE", {})
        patch.setattr(mt, "b12x_compile", compile_stage)
        launch = compile_mixed_trellis(tier0_bits=marker, tier1_bits=marker, **options)
    if fc1:
        launch = replace(launch, topk_sum=replace(launch.topk_sum, compiled=lambda *args: None))
    return launch


@pytest.mark.parametrize("gate_bits,down_bits", [(4, 1035), (10345, 1035), (1035, 4), (1035, 10345)])
def test_flat_a8_mixed_projection_bitwise(monkeypatch, gate_bits, down_bits):
    """K5 FC2 consumes a K128 sum even when the FC1 decoder needs none.

    Keep A8 vs A16 quality tests separate. Dropping the sum can fit inside
    their error budget while changing the very first FP32 output element.
    """
    from tests._reference.fitq_a8 import routed_a8

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("native flat A8 prefill is SM120 only")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    capacity, hidden, intermediate, experts, top_k = 1024, 512, 256, 4, 2
    tile = (64, 256, 64, 256)
    slots = max_packed_route_slots(capacity * top_k, 64, experts)
    options = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + 63) // 64, sms=props.multi_processor_count,
        max_shared_mem=props.shared_memory_per_block_optin, force_tile_config=tile,
        trellis_codebook="fitq", moe_block_size=64, warp_specialized=True, ws_dynamic_tiles=True,
        activations="a8", a8_schedule="fused", broadcast_suh=True, full_rotation_output_dtype="fp32",
    )

    def fixture(marker):
        return _tiered_fixture(hidden, intermediate, tile, "silu", device, seed=923,
                               bits=(marker, marker), assign=(GATE_TIERS,) * 3)

    first, mapping, descriptor, rot1, gate, up, _, _ = fixture(gate_bits)
    second, _, _, rot2, _, _, down, _ = fixture(down_bits)
    shared = rot1.gate_suh[:1]
    rotations = MixedTrellisRotations(
        gate_suh=shared, up_suh=shared, down_svh=rot2.down_svh,
        intermediate=torch.cat((rot1.intermediate[:, :2 * intermediate],
                                rot2.intermediate[:, 2 * intermediate:]), dim=1),
    )

    def bind(tiers, marker, fc1):
        launch = _flat_a8_stage(monkeypatch, marker, fc1=fc1, **options)
        units = None if marker == 4 else (fitq2_unit(marker),) * 2
        return bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch, fitq_units=units)

    producer = bind(first, gate_bits, True)
    consumer = bind(second, down_bits, False)
    buffers = make_mixed_trellis_buffers(consumer.launch, device=device, sms=props.multi_processor_count)
    rng = torch.Generator().manual_seed(923)
    x = (torch.randn(3, hidden, generator=rng) * 0.0125).to(device, torch.bfloat16)
    weights = torch.randn(3, top_k, generator=rng).softmax(1).to(device)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(len(x))]).to(device, torch.int32)
    expected = routed_a8(x, weights, ids, gate, up, down, rotations, consumer.fitq_ws_a8_accum_shift)
    for rows in (1, 3):
        buffers.output.fill_(float("nan"))
        buffers.activated.zero_()  # a missing sum must not inherit a previous launch's metadata
        args = x[:rows], weights[:rows], ids[:rows]
        run_bound_mixed_trellis(*args, producer, buffers)
        actual = run_bound_mixed_trellis(*args, consumer, buffers)
        assert_bitwise_equal(actual, expected[:rows], f"FC1={gate_bits} FC2={down_bits} rows={rows}")
