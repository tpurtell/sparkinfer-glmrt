"""V4.1 MUL1 INT8 prefill on GB10: the 32x384 FC1 tile's skip of empty half blocks.

A 4096-row program at widths 384 and 1152 splits every 64-row route block into two
32-row FC1 tiles and skips a half that holds no live row (duel #935). With 31, 32
and 33 rows per expert the second half is empty, empty at the exact boundary, and
one row long; 96 and 97 put the same boundary in an expert's second route block.
Each case must match the FP64 reference and equal, bit for bit, the same program
built with the 64-row tiles of the smaller capacities.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import k4_mul1_policy_override
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from tests.moe.test_mul1_k2p5_routed import _build_mixed_fixture, _reference_moe_f64

_HIDDEN, _EXPERTS, _TOP_K, _ROUTE_EXPERTS, _CAPACITY, _BLOCK = 5120, 6, 6, 384, 4096, 64
_TILES = (64, 128, 64, 256)
_ROWS_PER_EXPERT = (31, 32, 33, 96, 97)
# The capacity-2752 schedule: 192-wide FC1 tiles of whole route blocks on narrow warps.
_WHOLE_BLOCKS = {"a8_fc1_32x384": False, "widen_fc1_from_128_to_192": True, "a8_narrow_warps": True}


@pytest.mark.parametrize("inter", (384, 1152))
def test_v41_a8_fc1_32x384_skips_empty_half_blocks(inter: int) -> None:
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != (12, 1):
        pytest.skip("SM121 (GB10) CUDA device required")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    tiers, mapping, descriptor, rotations, slot_counts, gate_counts, up_counts, g_dense, u_dense, d_dense = (
        _build_mixed_fixture(
            hidden=_HIDDEN, intermediate=inter, num_experts=_EXPERTS, tier_bits=(25, 3),
            gate_tiers=(0, 1, 0, 1, 0, 1), up_tiers=(0, 1, 1, 0, 0, 1), down_tiers=(0, 1, 0, 1, 1, 0),
            tile_config=_TILES, device=device, seed=935_000 + inter,
            route_num_experts=_ROUTE_EXPERTS, decode_dense=True,
        )
    )
    slots = route_pack_capacity(_CAPACITY * _TOP_K, _BLOCK, _ROUTE_EXPERTS, topk=_TOP_K)[1]

    def build():
        launch = compile_mixed_trellis(
            size_m=_CAPACITY, hidden_size=_HIDDEN, intermediate_size=inter,
            tier0_num_experts=slot_counts[0], tier1_num_experts=slot_counts[1],
            route_num_experts=_ROUTE_EXPERTS, top_k=_TOP_K, max_m_blocks=(slots + _BLOCK - 1) // _BLOCK,
            sms=sms, workspace_sms=sms, max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=_TILES, tier0_bits=25, tier1_bits=3, trellis_codebook="mul1",
            swiglu_limit=10.0, activation="silu", moe_block_size=_BLOCK, rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16", route_ids_dtype=torch.int32, direct_topk_routes=False,
            warp_specialized=True, activations="a8",
        )
        binding = bind_mixed_trellis(
            tiers[0], tiers[1], mapping, descriptor, rotations, launch,
            gate_experts=gate_counts, up_experts=up_counts,
        )
        return launch, binding, make_mixed_trellis_buffers(launch, device=device, sms=sms)

    wide = build()
    with k4_mul1_policy_override(ws=_WHOLE_BLOCKS):
        whole = build()
    assert int(wide[0].fc1_tile_n) == 384 and int(whole[0].fc1_tile_n) == 192

    for rows in _ROWS_PER_EXPERT:
        rng = np.random.default_rng(935_100 + inter + rows)
        x = torch.from_numpy(rng.normal(0.0, 0.05, size=(rows, _HIDDEN)).astype(np.float32)).to(
            device=device, dtype=torch.bfloat16
        )
        # Every row routes to all six experts, so each expert holds exactly `rows` rows.
        ids = torch.tensor(
            [[(r + k) % _EXPERTS for k in range(_TOP_K)] for r in range(rows)], dtype=torch.int32, device=device
        )
        wts = torch.from_numpy(rng.dirichlet(np.ones(_TOP_K), size=rows).astype(np.float32)).to(device)
        outs = []
        for _launch, binding, buffers in (wide, whole):
            outs.append(run_bound_mixed_trellis(x, wts, ids, binding, buffers).clone())
            torch.cuda.synchronize()
        assert torch.isfinite(outs[0].float()).all()
        differ = int((outs[0].view(torch.int16) != outs[1].view(torch.int16)).sum().item())
        assert differ == 0, f"width {inter}, {rows} rows per expert: {differ} elements differ from whole-block tiles"

        ref = _reference_moe_f64(
            x, ids, wts, g_dense, u_dense, d_dense,
            rotations.gate_suh, rotations.up_suh, rotations.intermediate, rotations.down_svh, swiglu_limit=10.0,
        )
        out = outs[0].float().cpu()
        row_rel = torch.linalg.vector_norm(out - ref, dim=1) / torch.linalg.vector_norm(ref, dim=1)
        row_cos = torch.nn.functional.cosine_similarity(out, ref, dim=1)
        print(f"width {inter} rows/expert {rows}: max row rel {float(row_rel.max()):.4e} min row cos {float(row_cos.min()):.6f}")
        assert float(row_cos.min()) > 0.999 and float(row_rel.max()) < 0.05, (
            f"width {inter}, {rows} rows per expert: worst row rel {float(row_rel.max()):.4e}, "
            f"cos {float(row_cos.min()):.6f} against the FP64 reference"
        )
