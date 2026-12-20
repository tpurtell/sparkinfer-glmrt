"""Independent NumPy CPU reference of the routed INT8 FITQ 2.0 decode GEMM (#1052), bit for bit (no kernel imports).

Contract of ``b12x/moe/_shared/kernels/w4a16/fitq2_routed_a8_decode.py`` (module docstring there): FP16 activations
quantised per ``(row, K128)`` exactly as the dense INT8 decode (:func:`fitq2_a8_decode.quantize`, no block scales),
exact INT8 weight fragments ``mul * q - offset`` (centre removed: ``2q - 2*centre``, fq6 ``q - 120``), exact INT32
block sums, one ascending FMA chain per K1024 split, ``v = ((0 + T_0) + T_1) + ...``, then
``fp16(v * fl(fl(s_row) * u))`` with the A16 row factor. Everything around the GEMMs (rotations, activation,
output rotation, top-k combine) is the A16 route's, so a routed-MoE oracle swaps only its GEMM for :func:`gemm`.
"""
from __future__ import annotations

import numpy as np
import torch

from tests._reference import fitq2_a8_decode as a8d


def quantize(x: np.ndarray):
    """``(a int64 [rows, K], s float32 [rows, K/128])`` of FP16-valued activations ``x`` (natural order)."""
    a, s, _, _ = a8d.quantize(np.asarray(x, dtype=np.float32))
    return a, s


def accumulate(a: np.ndarray, s: np.ndarray, frag) -> np.ndarray:
    """FP32 ``v [rows, N]`` before the row factor: exact block sums, per-split ascending FMA chains, split sum."""
    rows, k = a.shape
    frag = torch.as_tensor(np.asarray(frag)).to(torch.float64)
    n = frag.shape[1]
    nkb = k // 128
    acc = torch.einsum("rbk,bkn->rbn", torch.from_numpy(a.reshape(rows, nkb, 128)).double(),
                       frag.reshape(nkb, 128, n)).numpy()
    assert np.abs(acc).max(initial=0) < 2 ** 22  # the kernel's magic-number conversion range
    acc32 = acc.astype(np.float32)
    assert np.array_equal(acc32.astype(np.float64), acc)
    total = np.zeros((rows, n), dtype=np.float32)
    for split in range((k + 1023) // 1024):
        t = np.zeros((rows, n), dtype=np.float32)
        for kb in range(8 * split, min(8 * split + 8, nkb)):
            t = a8d.fma32(acc32[:, kb, :], s[:, kb:kb + 1], t)
        total = (total + t).astype(np.float32)
    return total


def gemm(x, frag, factor) -> np.ndarray:
    """FP16 ``[rows, N]`` output of FP16-valued activations ``x [rows, K]`` (any float array or tensor), exact
    integer fragments ``frag [K, N]`` and the FP32 row factor ``factor [N]`` (``fl(fl(s_row) * u)``)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    if isinstance(frag, torch.Tensor):
        frag = frag.detach().cpu().double().numpy()
    if isinstance(factor, torch.Tensor):
        factor = factor.detach().float().cpu().numpy()
    a, s = quantize(x)
    total = accumulate(a, s, frag)
    y = (total * np.asarray(factor, dtype=np.float32)[None, :]).astype(np.float32)
    return y.astype(np.float16)
