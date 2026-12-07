"""MHC test inputs and numerical reference implementations."""

from __future__ import annotations

import torch
import torch.nn.functional as F


# Kernel-versus-oracle bounds per output precision. The mHC kernels differ
# from the oracle only in FP32 reduction order (split-K partials, the split
# TF32 projection, warp reductions, Sinkhorn normalization).
#
# BF16 outputs (residual carry, y) are rounded from those FP32 values once,
# or twice for the normalized y (bf16(bf16(raw) * rms * norm)), so they can
# land one or two BF16 ulps (each <= 2**-7 relative) from the oracle.
# Worst measured: one-ulp flips, 7.8e-3 absolute on SM121 (GB10) and
# 1.6e-2 absolute (a value above 2) on SM120 (RTX PRO 6000 Max-Q), at most
# 20% and 24% of this four-ulp bound.
BF16_TOL = {"rtol": 2**-5, "atol": 2**-7}
# FP32 outputs (post, comb, lagged pre mix) accumulate K = 4 * hidden (up to
# 28672) products and 20 Sinkhorn iterations in a different order. Worst
# measured: 1.05e-5 absolute on SM121 and 1.74e-5 absolute (5.7e-5 relative
# on smaller values) on SM120, at most 17% and 34% of this bound. A TF32
# projection moves post and comb by up to 2.4e-4.
FP32_TOL = {"rtol": 4e-5, "atol": 2e-5}


def project_reference(flat: torch.Tensor, fn: torch.Tensor) -> torch.Tensor:
    """FP32 mHC projection ``flat @ fn.T`` from an FP64 GEMM.

    NGC PyTorch images set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, which makes
    FP32 cuBLAS GEMMs run in TF32 whatever
    ``torch.backends.cuda.matmul.allow_tf32`` says. A TF32 reference at
    K = 4 * hidden moves post and comb by up to 2.4e-4 on SM120 and SM121,
    an order of magnitude more than the kernels under test. The FP64 GEMM
    rounded once to FP32 is the oracle.
    """
    return F.linear(flat.double(), fn.double()).float()


def pre_reference(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    y_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = residual.flatten(1).float()
    mixes = project_reference(flat, fn) * torch.rsqrt(
        flat.square().mean(dim=-1, keepdim=True) + rms_eps
    )
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + bias[:4]) + hc_eps
    post = 2 * torch.sigmoid(mixes[:, 4:8] * scale[1] + bias[4:8])
    comb = mixes[:, 8:].view(-1, 4, 4) * scale[2] + bias[8:].view(4, 4)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    y = (pre.unsqueeze(-1) * residual.float()).sum(dim=1)
    y = y.to(residual.dtype if y_dtype is None else y_dtype)
    return y, post, comb


def post_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    return (
        post.unsqueeze(-1) * x.unsqueeze(1).float()
        + (comb.unsqueeze(-1) * residual.unsqueeze(2).float()).sum(dim=1)
    ).to(x.dtype)


def make_inputs(
    *,
    tokens: int,
    hidden_size: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    residual = (
        torch.randn((tokens, 4, hidden_size), generator=gen, dtype=torch.float32).to(
            device
        )
        / 3
    ).to(torch.bfloat16)
    x = (
        torch.randn((tokens, hidden_size), generator=gen, dtype=torch.float32).to(
            device
        )
        / 4
    ).to(torch.bfloat16)
    fn = (
        torch.randn((24, 4 * hidden_size), generator=gen, dtype=torch.float32).to(
            device
        )
        / 64
    )
    scale = torch.randn((3,), generator=gen, dtype=torch.float32).to(device) / 3
    bias = torch.randn((24,), generator=gen, dtype=torch.float32).to(device) / 5
    return (
        residual.contiguous(),
        x.contiguous(),
        fn.contiguous(),
        scale.contiguous(),
        bias.contiguous(),
    )
