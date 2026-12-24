"""Torch references for the GLM 5.4 loop programs (``transformers`` ``modeling_glm_loop``)."""
from __future__ import annotations

import torch

from b12x.attention._shared.kv_int_quant import (pack_mla_record_torch, parse_mla_kv_cache, seal_mla_bms_page_torch,
                                                 unpack_mla_bms_page_torch, unpack_mla_record_torch)
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference, unpack_mla_kv_cache_reference

SECTIONS = (8, 12, 12)
EPS = 2.0 ** -23


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def mrope_axes(sections=SECTIONS) -> torch.Tensor:
    """Pair ``i`` takes axis ``i % 3``, or the next axis with pairs left: [8,12,12] ends 1,1,2,1,1,2,2,2."""
    left, axes = list(sections), []
    for pair in range(sum(left)):
        axis = pair % 3
        while left[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        left[axis] -= 1
    return torch.tensor(axes, dtype=torch.int32)


def cos_sin_table(positions: int, theta: float = 8e6) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    angles = torch.arange(positions, dtype=torch.float32)[:, None] * inv
    return bf16(torch.cat((angles.cos(), angles.sin()), -1))


def mrope_rows(rope_positions, axes, table):
    at = rope_positions.long()[:, axes.long()]
    pair = torch.arange(32)
    return torch.cat((table[at, pair], table[at, pair + 32]), -1)


def merge_residual(residual, delta0, delta1, deltas, head_split=False):
    x = residual.float()
    if deltas:
        add = delta0.float()
        if deltas == 2:
            add = add + delta1.float() if head_split else bf16(add + delta1.float())
        x = bf16(x + add)
    return x


def blend(x, start, beta):
    return bf16(start.float() + bf16(beta.float()[:, None] * bf16(x - start.float())))


def gate_logit(x, w, b):
    """FP64 sums; the reference's FP32 sums may land one BF16 step beside it."""
    x = x.double()
    n = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)).to(torch.bfloat16)
    return ((n.double() * w.double()).sum(-1) + b.double()).to(torch.bfloat16)


def beta_candidates(logit):
    """The gate at ``logit`` and at its two BF16 neighbours."""
    up = torch.nextafter(logit, torch.full_like(logit, torch.inf))
    down = torch.nextafter(logit, torch.full_like(logit, -torch.inf))
    return torch.stack([torch.sigmoid(v.double()).to(torch.bfloat16) for v in (logit, up, down)])


def loop_indices(topk, lengths, positions, tables, *, window=128, page_rows=64):
    rows, k = topk.shape
    out = torch.full((rows, k + window), -1, dtype=torch.int32)
    total = torch.empty(rows, dtype=torch.int32)
    for r in range(rows):
        n, p = max(0, min(k, int(lengths[r]))), int(positions[r])
        table = tables[r % len(tables)]
        picks = topk[r, :n].tolist()
        for q in range(max(0, p - window + 1), p + 1):
            page = int(table[(q // page_rows) % len(table)])
            picks.append(page * page_rows + q % page_rows if page >= 0 else -1)
        out[r, :len(picks)] = torch.tensor(picks, dtype=torch.int32)
        total[r] = len(picks)
    return out, total


def index_rotate(x, table_rows):
    cos, sin = table_rows[:, :32], table_rows[:, 32:]
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    x = x.float()
    even, odd = x[..., 0:64:2], x[..., 1:64:2]
    return bf16(torch.cat((even * cos - odd * sin, odd * cos + even * sin, x[..., 64:]), -1))


def hadamard128(x):
    """FP32 butterflies at strides 1..64, times fl32(128^-0.5), one BF16 round."""
    y = x.float()
    for bit in range(7):
        h = 1 << bit
        y = y.reshape(*x.shape[:-1], -1, 2, h)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), -2)
    return bf16(y.reshape(x.shape) * torch.tensor(128.0 ** -0.5, dtype=torch.float32))


def e4m3(x):
    amax = x.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    return (x / scale).to(torch.float8_e4m3fn), scale


def pack_pages(latent, rope, kv_cache):
    """(pages u8 [P, page_bytes], decoded FP32 [P*64, 576]) of whole 64-row pages."""
    rows = latent.shape[0]
    assert rows % 64 == 0
    if kv_cache == "fp8":
        records = pack_mla_kv_cache_reference(latent, rope)
        return (records.reshape(rows // 64, -1).contiguous().view(torch.uint8),
                unpack_mla_kv_cache_reference(records).reshape(rows, 576).float())
    if kv_cache == "bf16":
        both = torch.cat((latent, rope), -1).contiguous()
        return both.view(torch.uint8).reshape(rows // 64, -1), both.float()
    layout = parse_mla_kv_cache(kv_cache)
    if layout.content_fmt == "i4m":
        pages, decoded = [], []
        for at in range(0, rows, 64):
            page = seal_mla_bms_page_torch(latent[at:at + 64], rope[at:at + 64], layout)
            pages.append(page)
            decoded.append(torch.cat(unpack_mla_bms_page_torch(page, layout), -1).float())
        return torch.stack(pages), torch.cat(decoded)
    records = pack_mla_record_torch(latent, rope, layout)
    return records.reshape(rows // 64, -1), torch.cat(unpack_mla_record_torch(records, layout), -1).float()


def two_bank_attention(query, bank_a, bank_b, picks, position, *, scale, window=128, dtype=torch.float32):
    """One row of the second cycle: masked logits over all of bank A and all of bank B,
    concatenated, one softmax. ``picks`` are bank A positions. The banks may differ in length, but
    bank B must hold ``position``."""
    q = query.to(dtype)
    assert position < len(bank_b), f"bank B ends before position {position}"
    at = torch.arange(len(bank_b), device=q.device)
    mask_a = torch.zeros(len(bank_a), dtype=torch.bool, device=q.device)
    mask_a[picks] = True
    mask_b = (at <= position) & (at > position - window)
    keys = torch.cat((bank_a, bank_b)).to(dtype)
    logits = (q @ keys.T * scale).masked_fill(~torch.cat((mask_a, mask_b)), -torch.inf)
    return torch.softmax(logits, -1) @ keys[:, :512]
