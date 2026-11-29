from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.attention import sparse_mla
from b12x.attention._shared.mla import api as mla_api
from b12x.attention._shared.mla.reference import (
    pack_mla_kv_cache_reference,
    unpack_mla_kv_cache_reference,
)
from b12x.attention._shared.mla.kv_cache import (
    _glm_next_cache_byte_offset,
    _glm_next_cache_record_address,
)
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    infer_model_type,
    make_unified_traits,
    resolve_unplanned_traits,
)

from ..conftest import require_b12x as require_sm120


_GLM_NEXT_RECORD_BYTES = 528
_GLM_NEXT_NVFP4_RECORD_BYTES = 304
_GLM_NEXT_PAGE_SIZE = 64
_GLM_NEXT_HEAD_DIM = 512
_GLM_NEXT_SM_SCALE = 256**-0.5
_ALLOCATOR_COUNTERS = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
    "num_alloc_retries",
    "num_ooms",
)


def _allocator_counters(device: torch.device) -> dict[str, int]:
    stats = torch.cuda.memory_stats(device)
    return {name: int(stats.get(name, 0)) for name in _ALLOCATOR_COUNTERS}


def _glm_next_dense_physical_reference(
    q: torch.Tensor,
    latent: torch.Tensor,
    w_uk_t: torch.Tensor,
    w_uv: torch.Tensor,
) -> torch.Tensor:
    keys = torch.einsum("rl,hpl->rhp", latent.float(), w_uk_t.float()).to(
        torch.bfloat16
    )
    values = torch.einsum("rl,hlv->rhv", latent.float(), w_uv.float()).to(
        torch.bfloat16
    )
    logits = torch.einsum("rhp,shp->hrs", q.float(), keys.float())
    logits.mul_(_GLM_NEXT_SM_SCALE)
    causal_mask = torch.ones(
        (q.shape[0], q.shape[0]), dtype=torch.bool, device=q.device
    ).triu_(1)
    logits.masked_fill_(causal_mask.unsqueeze(0), -torch.inf)
    probabilities = torch.softmax(logits, dim=-1)
    return torch.einsum("hrs,shv->rhv", probabilities, values.float()).to(
        torch.bfloat16
    )


def _pooled_selection_reference(
    pool_indices: torch.Tensor,
    positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    *,
    pool_size: int,
    block_size: int,
    block_stride_rows: int,
    num_cache_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, pool_topk = pool_indices.shape
    output_width = pool_topk * pool_size + pool_size - 1
    logical = torch.full(
        (rows, output_width), -1, dtype=torch.int64, device=pool_indices.device
    )
    sequence_lengths = positions + 1
    complete_pools = torch.div(sequence_lengths, pool_size, rounding_mode="floor")
    selected_pools = torch.minimum(
        complete_pools, torch.full_like(complete_pools, pool_topk)
    )
    selected_history_tokens = selected_pools * pool_size
    columns = torch.arange(output_width, dtype=torch.int64, device=pool_indices.device)
    pool_columns = torch.div(columns, pool_size, rounding_mode="floor").clamp_max(
        pool_topk - 1
    )
    selected_pool_ids = pool_indices[:, pool_columns].to(torch.int64)
    history = columns.unsqueeze(0) < selected_history_tokens.unsqueeze(1)
    history_values = selected_pool_ids * pool_size + columns.remainder(pool_size)
    logical.copy_(torch.where(history & (selected_pool_ids >= 0), history_values, -1))

    tail_start = complete_pools * pool_size
    tail_counts = sequence_lengths - tail_start
    tail_offsets = columns.unsqueeze(0) - selected_history_tokens.unsqueeze(1)
    in_tail = (tail_offsets >= 0) & (tail_offsets < tail_counts.unsqueeze(1))
    logical.copy_(torch.where(in_tail, tail_start.unsqueeze(1) + tail_offsets, logical))

    safe_logical = logical.clamp_min(0)
    block_ids = torch.div(safe_logical, block_size, rounding_mode="floor")
    valid = (logical >= 0) & (block_ids < block_table.shape[1])
    safe_blocks = block_ids.clamp_max(block_table.shape[1] - 1)
    pages = block_table[request_ids.to(torch.int64).unsqueeze(1), safe_blocks]
    valid &= (pages >= 0) & (pages < num_cache_blocks)
    physical = pages.to(torch.int64) * block_stride_rows + safe_logical % block_size
    output = torch.where(valid, physical, -1).to(torch.int32)
    active_counts = (selected_pools * pool_size + tail_counts).to(torch.int32)
    return output, active_counts


@torch.inference_mode()
@pytest.mark.parametrize("rows", [1, 7, 32])
def test_pooled_topk_expands_to_physical_slots(rows: int) -> None:
    device = require_sm120()
    pool_size = 4
    block_size = 256
    block_stride_rows = 256
    num_cache_blocks = 8_000_000
    requests = min(rows, 8)
    positions_data = [0, 1, 3, 4, 255, 256, 2047, 2048, 4095, 16383]
    positions = torch.tensor(
        [positions_data[row % len(positions_data)] for row in range(rows)],
        dtype=torch.int64,
        device=device,
    )
    request_ids = torch.arange(rows, dtype=torch.int32, device=device) % requests
    block_table = torch.arange(requests * 80, dtype=torch.int32, device=device).reshape(
        requests, 80
    )
    block_table.mul_(101).add_(7_000_000)
    block_table[:, -1] = -1
    pool_indices = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
    for row, position in enumerate(positions.cpu().tolist()):
        selected = min((position + 1) // pool_size, 512)
        if selected:
            pool_indices[row, :selected] = torch.arange(
                selected - 1, -1, -1, dtype=torch.int32, device=device
            )
    output = torch.empty((rows, 2051), dtype=torch.int32, device=device)
    active_counts = torch.empty(rows, dtype=torch.int32, device=device)

    sparse_mla.expand_pooled_topk_to_physical_slots(
        pool_indices,
        positions,
        request_ids,
        block_table,
        output,
        active_counts,
        pool_size=pool_size,
        block_size=block_size,
        block_stride_rows=block_stride_rows,
        num_cache_blocks=num_cache_blocks,
    )
    expected, expected_counts = _pooled_selection_reference(
        pool_indices,
        positions,
        request_ids,
        block_table,
        pool_size=pool_size,
        block_size=block_size,
        block_stride_rows=block_stride_rows,
        num_cache_blocks=num_cache_blocks,
    )

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(active_counts, expected_counts, rtol=0, atol=0)


@torch.inference_mode()
def test_pooled_topk_physical_expansion_replays_live_inputs() -> None:
    device = require_sm120()
    rows, requests = 7, 4
    pool_indices = torch.arange(512, dtype=torch.int32, device=device).repeat(rows, 1)
    positions = torch.full((rows,), 2047, dtype=torch.int64, device=device)
    request_ids = torch.arange(rows, dtype=torch.int32, device=device) % requests
    block_table = torch.arange(requests * 16, dtype=torch.int32, device=device).reshape(
        requests, 16
    )
    output = torch.empty((rows, 2051), dtype=torch.int32, device=device)
    active_counts = torch.empty(rows, dtype=torch.int32, device=device)

    def expand() -> None:
        sparse_mla.expand_pooled_topk_to_physical_slots(
            pool_indices,
            positions,
            request_ids,
            block_table,
            output,
            active_counts,
            pool_size=4,
            block_size=256,
            block_stride_rows=256,
            num_cache_blocks=8_000_000,
        )

    expand()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        expand()

    pool_indices.copy_(pool_indices.flip(dims=(1,)))
    positions.add_(1)
    request_ids.copy_(
        torch.tensor([3, 1, 2, 0, 3, 2, 1], dtype=torch.int32, device=device)
    )
    block_table.add_(7_000_000)
    output.fill_(37)
    active_counts.fill_(37)
    graph.replay()
    torch.cuda.synchronize(device)

    expected, expected_counts = _pooled_selection_reference(
        pool_indices,
        positions,
        request_ids,
        block_table,
        pool_size=4,
        block_size=256,
        block_stride_rows=256,
        num_cache_blocks=8_000_000,
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(active_counts, expected_counts, rtol=0, atol=0)

    allocator_before = _allocator_counters(device)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize(device)
    assert _allocator_counters(device) == allocator_before


def test_pooled_topk_rejects_physical_slots_above_int32() -> None:
    pool_size = 4
    block_size = 256
    num_cache_blocks = torch.iinfo(torch.int32).max // block_size + 2
    with pytest.raises(
        ValueError, match="physical cache slots exceed the int32 index range"
    ):
        sparse_mla.expand_pooled_topk_to_physical_slots(
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int32),
            torch.full((1, 1), num_cache_blocks - 1, dtype=torch.int32),
            torch.empty((1, 7), dtype=torch.int32),
            torch.empty((1,), dtype=torch.int32),
            pool_size=pool_size,
            block_size=block_size,
            block_stride_rows=block_size,
            num_cache_blocks=num_cache_blocks,
        )


def test_glm_next_traits_define_no_rope_record() -> None:
    traits = make_unified_traits(
        ModelType.GLM_NEXT,
        ComputeMode.FP8,
        ScaleFormat.ARBITRARY_FP32,
    )

    assert (traits.d_nope, traits.d_rope, traits.d_v) == (512, 0, 512)
    assert traits.kv_gmem_stride == 528
    assert traits.kv_smem_stride == 528
    assert traits.bulk_tx_bytes == 64 * 528
    assert traits.rope_payload_bytes == 0
    assert not traits.v_has_rope
    assert not traits.fp8_rope


def test_glm_next_requires_explicit_identity_for_ambiguous_head_width() -> None:
    assert infer_model_type(512, torch.uint8) == (
        ModelType.DSV4,
        ComputeMode.FP8,
        ScaleFormat.UE8M0_BYTE,
    )
    assert infer_model_type(
        512,
        torch.uint8,
        model_type=ModelType.GLM_NEXT,
    ) == (
        ModelType.GLM_NEXT,
        ComputeMode.FP8,
        ScaleFormat.ARBITRARY_FP32,
    )

    with pytest.raises(ValueError, match="requires q_head_dim=512"):
        infer_model_type(576, torch.uint8, model_type=ModelType.GLM_NEXT)


def test_glm_next_accepts_inline_scale_nvfp4_without_rope() -> None:
    nvfp4_traits = make_unified_traits(
        ModelType.GLM_NEXT,
        ComputeMode.BF16,
        ScaleFormat.NVFP4_E4M3,
        fp8_rope=False,
        latent_scale_per_token=True,
    )

    assert nvfp4_traits.kv_gmem_stride == _GLM_NEXT_NVFP4_RECORD_BYTES
    assert nvfp4_traits.kv_smem_stride == 288
    assert nvfp4_traits.d_rope == 0
    assert nvfp4_traits.compute_mode == ComputeMode.BF16

    compatibility_traits = resolve_unplanned_traits(
        512,
        torch.uint8,
        _GLM_NEXT_NVFP4_RECORD_BYTES,
        model_type=ModelType.GLM_NEXT,
        scale_format=ScaleFormat.NVFP4_E4M3,
    )
    assert compatibility_traits.latent_scale_per_token

    with pytest.raises(ValueError, match="inline per-token latent scale"):
        make_unified_traits(
            ModelType.GLM_NEXT,
            ComputeMode.BF16,
            ScaleFormat.NVFP4_E4M3,
        )
    with pytest.raises(ValueError, match="no RoPE cache payload"):
        make_unified_traits(
            ModelType.GLM_NEXT,
            ComputeMode.BF16,
            ScaleFormat.NVFP4_E4M3,
            fp8_rope=True,
            latent_scale_per_token=True,
        )
    # BF16 attention over the same 528-byte FP8 records is a compute mode,
    # not a cache format.
    bf16_traits = make_unified_traits(
        ModelType.GLM_NEXT,
        ComputeMode.BF16,
        ScaleFormat.ARBITRARY_FP32,
    )
    assert (bf16_traits.kv_gmem_stride, bf16_traits.kv_smem_stride) == (528, 528)


def test_glm_next_nvfp4_unplanned_traits_enable_inline_latent_scale() -> None:
    traits = resolve_unplanned_traits(
        512,
        torch.uint8,
        _GLM_NEXT_NVFP4_RECORD_BYTES,
        model_type=ModelType.GLM_NEXT,
        scale_format=ScaleFormat.NVFP4_E4M3,
        fp8_rope=False,
    )

    assert traits.model_type == ModelType.GLM_NEXT
    assert traits.scale_format == ScaleFormat.NVFP4_E4M3
    assert traits.latent_scale_per_token is True
    assert traits.kv_gmem_stride == _GLM_NEXT_NVFP4_RECORD_BYTES


def test_traits_less_nvfp4_route_rejects_non_sm120_backend() -> None:
    q = torch.zeros((1, 1, _GLM_NEXT_HEAD_DIM), dtype=torch.bfloat16)
    cache = torch.zeros((1, 1, _GLM_NEXT_NVFP4_RECORD_BYTES), dtype=torch.uint8)
    selected = torch.zeros((1, 1), dtype=torch.int32)
    lengths = torch.ones((1,), dtype=torch.int32)
    workspace = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        kv_dtype=torch.uint8,
        v_head_dim=_GLM_NEXT_HEAD_DIM,
        page_size=1,
        cache_traits=None,
    )

    with pytest.raises(
        NotImplementedError, match="NVFP4 sparse MLA requires the active SM120"
    ):
        mla_api._run_sparse_mla(
            q_all=q,
            kv_cache=cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            active_token_counts=lengths,
            workspace=workspace,
            sm_scale=_GLM_NEXT_SM_SCALE,
            v_head_dim=_GLM_NEXT_HEAD_DIM,
            scale_format=ScaleFormat.NVFP4_E4M3,
            model_type=ModelType.GLM_NEXT,
        )


def test_glm_next_pooled_selection_maps_compact_physical_slots_and_replays() -> None:
    device = require_sm120()
    pool_ids = torch.full((2, 512), -1, dtype=torch.int32, device=device)
    pool_ids[0, :2] = torch.tensor([1, 0], dtype=torch.int32, device=device)
    pool_ids[1, 0] = 0
    positions = torch.tensor([9, 4], dtype=torch.int64, device=device)
    request_ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    block_table = torch.tensor(
        [[3, 1, -1], [5, 2, -1]], dtype=torch.int32, device=device
    )
    output = torch.empty((2, 2051), dtype=torch.int32, device=device)
    active = torch.empty((2,), dtype=torch.int32, device=device)

    kwargs = dict(
        pool_size=4,
        block_size=8,
        block_stride_rows=16,
        num_cache_blocks=8,
    )
    sparse_mla.expand_pooled_topk_to_physical_slots(
        pool_ids,
        positions,
        request_ids,
        block_table,
        output,
        active,
        **kwargs,
    )
    torch.cuda.synchronize(device)

    assert active.cpu().tolist() == [10, 5]
    assert output[0, :10].cpu().tolist() == [52, 53, 54, 55, 48, 49, 50, 51, 16, 17]
    assert output[1, :5].cpu().tolist() == [80, 81, 82, 83, 84]
    assert bool(torch.all(output[:, 10:] == -1).item())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sparse_mla.expand_pooled_topk_to_physical_slots(
            pool_ids,
            positions,
            request_ids,
            block_table,
            output,
            active,
            **kwargs,
        )
    allocator_counters = _allocator_counters(device)
    output.fill_(7)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize(device)
    assert _allocator_counters(device) == allocator_counters
    assert active.cpu().tolist() == [10, 5]
    assert output[0, :10].cpu().tolist() == [52, 53, 54, 55, 48, 49, 50, 51, 16, 17]
    assert output[1, :5].cpu().tolist() == [80, 81, 82, 83, 84]
    assert bool(torch.all(output[0, 10:] == -1).item())
    assert bool(torch.all(output[1, 5:] == -1).item())


def test_glm_next_reference_record_is_528_bytes() -> None:
    torch.manual_seed(20260826)
    latent = torch.randn((7, 512), dtype=torch.bfloat16) / 4

    packed = pack_mla_kv_cache_reference(latent)
    unpacked = unpack_mla_kv_cache_reference(packed)

    assert tuple(packed.shape) == (7, 1, 528)
    assert tuple(unpacked.shape) == (7, 1, 512)
    cosine = torch.nn.functional.cosine_similarity(
        unpacked[:, 0].flatten(), latent.float().flatten(), dim=0
    )
    assert float(cosine) > 0.999


def test_glm_next_packed_page_view_preserves_padded_page_stride() -> None:
    from b12x.attention._shared.mla.api import _is_supported_packed_kv_cache_view
    from b12x.attention._shared.mla.kernel import _cache_block_stride_bytes

    page_size = 64
    record_bytes = 528
    semantic_page_bytes = page_size * record_bytes
    pooled_tail_bytes = (page_size // 4) * 128 * 2
    padded_page_bytes = semantic_page_bytes + pooled_tail_bytes
    storage = torch.empty((3, padded_page_bytes), dtype=torch.uint8)
    cache = torch.as_strided(
        storage,
        size=(3, page_size, record_bytes),
        stride=(padded_page_bytes, record_bytes, 1),
    )

    assert tuple(cache.shape) == (3, 64, 528)
    assert not cache.is_contiguous()
    assert _is_supported_packed_kv_cache_view(cache, page_size=page_size)
    assert (
        _cache_block_stride_bytes(
            cache,
            page_size=page_size,
            model_type=ModelType.GLM_NEXT,
            record_bytes=record_bytes,
        )
        == padded_page_bytes
    )


def test_glm_next_cache_writer_uses_wide_padded_page_offsets() -> None:
    page_size = 64
    page_stride = page_size * 528 + (page_size // 4) * 128 * 2
    high_page = 2**31 // page_stride + 1
    slot = high_page * page_size + 7

    offset = _glm_next_cache_byte_offset(
        slot,
        block_size=page_size,
        block_stride=page_stride,
    )

    assert offset == high_page * page_stride + 7 * 528
    assert offset > 2**31
    annotations = _glm_next_cache_record_address.__annotations__
    assert annotations["slot"] == "Int64"
    assert annotations["block_stride"] == "Int64"
    assert annotations["entry_stride"] == "Int64"
    assert annotations["return"] == "Int64"


@pytest.mark.parametrize("container_width", [2051, 2112, 2176])
def test_glm_next_prefill_routes_exact_or_aligned_selector_width(
    monkeypatch: pytest.MonkeyPatch,
    container_width: int,
) -> None:
    import b12x.attention._shared.mla.prefill_mg as prefill_mg
    from b12x.attention._shared.mla.prefill import run_unified_prefill

    calls: list[dict] = []

    def fake_run_unified_prefill_mg(**kwargs):
        calls.append(kwargs)
        return kwargs["output"], kwargs["lse_out"]

    monkeypatch.setattr(
        prefill_mg,
        "run_unified_prefill_mg",
        fake_run_unified_prefill_mg,
    )

    q = torch.empty((2, 8, 512), dtype=torch.bfloat16)
    cache = torch.empty((4, 528), dtype=torch.uint8)
    selected = torch.full((2, container_width), -1, dtype=torch.int32)
    selected[:, :2051] = 0
    active = torch.full((2,), 2051, dtype=torch.int32)

    output, lse = run_unified_prefill(
        q=q,
        kv_cache=cache,
        topk_indices=selected,
        topk_length=active,
        sm_scale=256**-0.5,
        page_block_size=64,
        model_type=ModelType.GLM_NEXT,
    )

    assert output.shape == (2, 8, 512)
    assert lse.shape == (2, 8)
    assert len(calls) == 1
    assert calls[0]["model_type"] == ModelType.GLM_NEXT
    assert calls[0]["scale_format"] == ScaleFormat.ARBITRARY_FP32
    assert calls[0]["fp8_rope"] is False
    torch.testing.assert_close(calls[0]["topk_length"], active)
