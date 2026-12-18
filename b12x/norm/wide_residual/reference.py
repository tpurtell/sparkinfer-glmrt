"""PyTorch reference oracles for 3-stream Wide Residual ops.

Never used as a runtime GPU fallback; strictly for test verification against
the NemoChonk reference contract (`families.nemochonk.ops`).
"""

from __future__ import annotations

import torch

FP8_E4M3_MAX = 448.0
MXFP8_GROUP_SIZE = 32


def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """FP32 RMSNorm cast to `weight.dtype`."""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + float(eps)) * weight.float()).to(weight.dtype)


def quantize_activations_mxfp8_ref(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamic 1x32 MXFP8 activation quant matching `ops.py` & `wide_residual.py`.

    Returns `(q_e4m3 [T, D], scale_rows [T, D//32] uint8, scale_mma [padded_T * D//32] uint8)`.
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D [T, D], got {tuple(x.shape)}")
    rows, dim = int(x.shape[0]), int(x.shape[1])
    if dim % MXFP8_GROUP_SIZE != 0:
        raise ValueError(f"dim {dim} must be divisible by {MXFP8_GROUP_SIZE}")
    groups = dim // MXFP8_GROUP_SIZE
    m_tiles = (rows + 127) // 128
    k_tiles = (groups + 3) // 4
    padded_scales_nbytes = m_tiles * k_tiles * 512

    if rows == 0:
        return (
            torch.empty((0, dim), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, groups), dtype=torch.uint8, device=x.device),
            torch.empty((0,), dtype=torch.uint8, device=x.device),
        )

    y = x.float().reshape(rows, groups, MXFP8_GROUP_SIZE)
    amax_div = y.abs().amax(dim=-1) * (1.0 / FP8_E4M3_MAX)
    bits = amax_div.view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254)
    inv_scale = torch.where(
        e8m0 == 0,
        torch.zeros_like(amax_div),
        ((254 - e8m0) << 23).view(torch.float32),
    )
    q = (y * inv_scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    scale_rows = e8m0.to(torch.uint8)

    scale_mma = torch.zeros((padded_scales_nbytes,), dtype=torch.uint8, device=x.device)
    row_idx = torch.arange(rows, device=x.device, dtype=torch.int64)[:, None]
    grp_idx = torch.arange(groups, device=x.device, dtype=torch.int64)[None, :]
    sf_offs = (
        (grp_idx % 4)
        + (grp_idx // 4) * 512
        + (row_idx % 32) * 16
        + ((row_idx % 128) // 32) * 4
        + (row_idx // 128) * (k_tiles * 512)
    )
    scale_mma[sf_offs] = scale_rows
    return q.reshape(rows, dim), scale_rows, scale_mma


def wide_residual_read_ref(
    streams: torch.Tensor, read_logit: torch.Tensor, num_streams: int
) -> torch.Tensor:
    residuals = streams.unflatten(-1, (num_streams, -1))
    factors = torch.sigmoid(read_logit.float()).to(residuals.dtype)
    return torch.einsum("s,...sd->...d", factors.float(), residuals.float()).to(residuals.dtype)


def wide_residual_read_norm_ref(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    num_streams: int,
) -> torch.Tensor:
    mixed = wide_residual_read_ref(streams, read_logit, num_streams).to(norm_weight.dtype)
    return rms_norm_ref(mixed, norm_weight, eps)


def wide_residual_write_ref(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    num_streams: int,
    *,
    extra_update: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update wide residual streams keeping coefficients and update sum in FP32.

    Matches Mistral vLLM's ``wide_residual.py:165-183`` and M0-GPU-verified
    ``families.nemochonk.ops.wide_residual_write`` + ``model.py:1014-1017``.
    """
    residuals = streams.unflatten(-1, (num_streams, -1))
    upd = update.float()
    if extra_update is not None:
        upd = upd + extra_update.float()
    shape = (1,) * (residuals.ndim - 2) + (num_streams, 1)
    write = (2.0 * torch.sigmoid(write_logit.float())).view(shape)
    retention = (1.0 - float(max_forget) * torch.sigmoid(-retention_logit.float())).view(shape)
    updated = (residuals.float() * retention + upd.unsqueeze(-2) * write).to(residuals.dtype)
    return updated.flatten(-2)


__all__ = [
    "FP8_E4M3_MAX",
    "MXFP8_GROUP_SIZE",
    "quantize_activations_mxfp8_ref",
    "rms_norm_ref",
    "wide_residual_read_norm_ref",
    "wide_residual_read_ref",
    "wide_residual_write_ref",
]
