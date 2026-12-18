"""PyTorch reference oracles for NoPE DSA Sparse MQA (BF16 & 528B FP8 KV).

Matches `families.nemochonk.ops` (`quantize_fp8_kv_rows`, `dequantize_fp8_kv_rows`,
`sparse_mqa_attention`, `dense_mqa_attention`) extended to paged block tables.
Never used as a runtime GPU fallback.
"""

from __future__ import annotations

import torch

FP8_E4M3_MAX = 448.0
HEAD_DIM = 256
FP8_KV_GROUP_SIZE = 128
FP8_KV_ROW_BYTES = 528


def ue8m0_pow2_scale_up_ref(
    amax: torch.Tensor,
    amax_floor: float = 0.0,
    fp8_max: float = FP8_E4M3_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    amax_clamped = torch.clamp(amax.float(), min=float(amax_floor))
    scale = amax_clamped / float(fp8_max)
    bits = scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded = ((bits + 0x7FFFFF) & 0x7F800000).to(torch.int32)
    scale_pow2 = rounded.view(torch.float32)
    inv_scale = torch.where(
        scale_pow2 == 0.0, torch.zeros_like(scale_pow2), 1.0 / scale_pow2
    )
    return scale_pow2, inv_scale


def quantize_fp8_kv_rows_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> torch.Tensor:
    """Pack `[T, 256]` K and V into `[T, 528]` uint8 rows."""
    k2 = k.reshape(-1, HEAD_DIM)
    v2 = v.reshape(-1, HEAD_DIM)
    t_len = int(k2.shape[0])
    packed = torch.empty((t_len, FP8_KV_ROW_BYTES), dtype=torch.uint8, device=k.device)
    if t_len == 0:
        return packed
    amax_floor = FP8_E4M3_MAX * float(scale_floor)
    groups = torch.stack(
        [
            k2[:, :FP8_KV_GROUP_SIZE],
            k2[:, FP8_KV_GROUP_SIZE:],
            v2[:, :FP8_KV_GROUP_SIZE],
            v2[:, FP8_KV_GROUP_SIZE:],
        ],
        dim=1,
    ).float()
    scales, inv_scales = ue8m0_pow2_scale_up_ref(
        groups.abs().amax(dim=-1), amax_floor, FP8_E4M3_MAX
    )
    q = (
        (groups * inv_scales.unsqueeze(-1))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    packed[:, :512] = q.view(torch.uint8).reshape(t_len, 512)
    packed[:, 512:] = scales.contiguous().view(torch.uint8).reshape(t_len, 16)
    return packed


def dequantize_fp8_kv_rows_ref(
    packed: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack `[..., 528]` uint8 FP8 KV rows -> `(k [..., 256], v [..., 256])`."""
    prefix = packed.shape[:-1]
    flat = packed.reshape(-1, FP8_KV_ROW_BYTES)
    t_len = int(flat.shape[0])
    if t_len == 0:
        empty = torch.empty((*prefix, HEAD_DIM), dtype=out_dtype, device=packed.device)
        return empty, empty.clone()
    q = (
        flat[:, :512]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
        .reshape(t_len, 4, FP8_KV_GROUP_SIZE)
    )
    scales = flat[:, 512:].contiguous().view(torch.float32).reshape(t_len, 4, 1)
    deq = (q * scales).to(out_dtype)
    k = deq[:, :2].reshape(*prefix, HEAD_DIM)
    v = deq[:, 2:].reshape(*prefix, HEAD_DIM)
    return k, v


def _gather_paged_kv_row(
    kv_cache: torch.Tensor,
    kv_format: str,
    block_table_row: torch.Tensor,
    logical_positions: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather `[K, 256]` FP32 K and V for one query row from a paged KV pool."""
    num_pages, page_size = int(kv_cache.shape[0]), int(kv_cache.shape[1])
    table_width = int(block_table_row.shape[0])
    pos = logical_positions.to(torch.int64)
    page_col = torch.div(pos, page_size, rounding_mode="floor")
    slot_in_page = pos - page_col * page_size
    in_table = valid_mask & (pos >= 0) & (page_col >= 0) & (page_col < table_width)
    safe_col = page_col.clamp(0, max(table_width - 1, 0))
    page_id = block_table_row[safe_col].to(torch.int64)
    valid = in_table & (page_id >= 0) & (page_id < num_pages)
    safe_page = page_id.clamp(0, max(num_pages - 1, 0))
    safe_slot = slot_in_page.clamp(0, max(page_size - 1, 0))

    raw = kv_cache[safe_page, safe_slot]
    if kv_format == "bf16":
        k = raw[:, :HEAD_DIM].float()
        v = raw[:, HEAD_DIM:].float()
    elif kv_format == "fp8":
        k, v = dequantize_fp8_kv_rows_ref(raw, out_dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported kv_format={kv_format!r}")
    return k, v, valid


def paged_sparse_mqa_reference(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    topk_indices: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    kv_format: str = "bf16",
    selection_mode: str = "sparse",
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for paged Sparse MQA or causal dense MQA."""
    rows, h_q, d = map(int, q.shape)
    assert d == HEAD_DIM
    scale = (HEAD_DIM ** -0.5) if sm_scale is None else float(sm_scale)
    out = torch.zeros((rows, h_q, HEAD_DIM), dtype=q.dtype, device=q.device)
    if rows == 0:
        return out

    num_reqs = int(block_table.shape[0])
    page_size = int(kv_cache.shape[1])
    table_max_tokens = int(block_table.shape[1]) * page_size

    for r in range(rows):
        req = int(request_ids[r].item())
        if req < 0 or req >= num_reqs:
            continue
        seqlen = (
            int(cache_seqlens[r].item())
            if cache_seqlens is not None
            else table_max_tokens
        )
        if seqlen <= 0:
            continue
        if selection_mode == "sparse":
            assert topk_indices is not None
            pos = topk_indices[r]
            valid0 = (pos >= 0) & (pos < seqlen)
        elif selection_mode == "dense":
            pos = torch.arange(seqlen, dtype=torch.int32, device=q.device)
            valid0 = torch.ones((seqlen,), dtype=torch.bool, device=q.device)
        else:
            raise ValueError(f"Unsupported selection_mode={selection_mode!r}")

        k_sel, v_sel, valid = _gather_paged_kv_row(
            kv_cache, kv_format, block_table[req], pos, valid0
        )
        if not valid.any().item():
            continue
        qk = torch.matmul(q[r].float(), k_sel.transpose(0, 1)) * scale
        qk = qk.masked_fill(~valid[None, :], float("-inf"))
        max_l = qk.amax(dim=-1, keepdim=True)
        safe_max = torch.where(torch.isfinite(max_l), max_l, torch.zeros_like(max_l))
        exp_s = torch.where(valid[None, :], torch.exp(qk - safe_max), torch.zeros_like(qk))
        denom = exp_s.sum(dim=-1, keepdim=True).clamp_min(1e-38)
        probs = exp_s / denom
        out[r] = torch.matmul(probs, v_sel).to(q.dtype)
    return out


__all__ = [
    "FP8_E4M3_MAX",
    "FP8_KV_GROUP_SIZE",
    "FP8_KV_ROW_BYTES",
    "HEAD_DIM",
    "dequantize_fp8_kv_rows_ref",
    "paged_sparse_mqa_reference",
    "quantize_fp8_kv_rows_ref",
    "ue8m0_pow2_scale_up_ref",
]
