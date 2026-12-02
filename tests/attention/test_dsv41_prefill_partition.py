"""DSV4.1 host dispatch must deliver valid MG head ranges to the launcher."""
from __future__ import annotations

import inspect

import pytest
import torch

from b12x._lib.compile_plan import compile_only_launches
from b12x.attention._shared.mla import prefill_mg
from b12x.attention._shared.mla.prefill import run_unified_prefill
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)


@pytest.mark.parametrize(
    "heads, expected",
    [
        (8, [(1, 8, 0)]),
        (16, [(1, 16, 0)]),
        (24, [(1, 16, 0), (1, 8, 16)]),
        (32, [(1, 32, 0)]),
        (40, [(1, 32, 0), (1, 8, 32)]),
        (48, [(1, 48, 0)]),
    ],
)
def test_dsv41_partition_reaches_validated_flat_launcher(monkeypatch, heads, expected):
    # Keep the real unified dispatcher and MG range validation. Intercept only
    # the final native compile/launch boundary; no GPU or numerical inputs.
    signature = inspect.signature(prefill_mg._sparse_mla_prefill_mg_flat_launch)
    calls = []

    def record(*args, **kwargs):
        actual = signature.bind(*args, **kwargs).arguments
        assert actual["model_type"] == ModelType.DSV41
        assert actual["scale_format"] == ScaleFormat.NVFP4_E4M3
        assert actual["compute_mode"] == ComputeMode.BF16
        partition = (actual["mg_n_hg"], actual["active_heads"], actual["head_offset"])
        calls.append(partition)
        return partition

    monkeypatch.setattr(prefill_mg, "_sparse_mla_prefill_mg_flat_launch", record)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3,
    )
    page_size = 64
    page_bytes = page_size * traits.kv_gmem_stride
    q = torch.empty((2, heads, traits.d_nope), dtype=torch.bfloat16)
    kv_cache = torch.empty((4, page_bytes), dtype=torch.uint8)
    topk_indices = torch.zeros((2, 512), dtype=torch.int32)
    with compile_only_launches():
        launched = run_unified_prefill(
            q=q,
            kv_cache=kv_cache,
            topk_indices=topk_indices,
            sm_scale=0.1,
            page_block_size=page_size,
            stride_kv_block=page_bytes,
            traits_override=traits,
        )

    assert calls == expected
    assert launched == tuple(expected)
