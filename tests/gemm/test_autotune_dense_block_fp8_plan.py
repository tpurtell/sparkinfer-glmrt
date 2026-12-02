from __future__ import annotations

import torch

from b12x.gemm import block_fp8_linear as bfl
from b12x.gemm._tuning import TUNING as DENSE
from b12x.gemm.block_fp8_linear._tuning import dense_query
from b12x.preparation import DeviceIdentity, ParameterBinding


def test_block_fp8_preparation_contract_retains_real_compile_knobs() -> None:
    declaration = bfl.plan(bfl.Caps(device="cpu", max_tokens=8, in_features=128, out_features=256,
                                    output_dtype=torch.bfloat16))
    assert tuple(knob.name for knob in declaration.contract.knobs) == (
        "backend", "tile_m", "tile_n", "tile_k", "load_path", "swap_ab",
        "split_k_slices", "large_m_unroll", "target_occupancy",
    )
    assert all(knob.binding is ParameterBinding.COMPILE for knob in declaration.contract.knobs)
    device = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    candidates = tuple(declaration.contract.choices(declaration.query, device))
    configs = [config for _, config in candidates]
    # Block-FP8 is an ordinary dense MXFP8 search: every eligible coupled
    # configuration, not just independently valid M/N tiles, must survive.
    ordinary = DENSE.choices(dense_query(declaration.query), device)
    assert set(configs) == {config for _, config in ordinary}
    assert configs
    assert {config.backend for config in configs} == {"cutedsl"}
    assert {config.load_path for config in configs} == {"tma"}
    assert {config.tile_k for config in configs} <= {64, 128}
    assert all(config.target_occupancy is None for config in configs)
    # Known valid unswapped, unsplit decode configurations remain available.
    assert {(c.tile_m, c.tile_n) for c in configs if not c.swap_ab and c.split_k_slices == 1} >= {
        (16, 64), (32, 64), (64, 64),
    }
