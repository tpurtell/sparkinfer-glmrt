"""Independent NumPy CPU reference of the opt-in INT8 FITQ 2.0 token decode (#1057), bit for bit (no kernel imports).

Same math and FP32 operation order as ``b12x/gemm/trellis_linear/_fitq_a8_decode.py`` (module docstring there):
per-(token, K128) activation quantisation in the FORMAT_2_DEV section 4 order, INT8 weights ``q`` (``q - 128`` for the
wide codes), exact INT32 block sums, ascending FMA chains per K1024 split, the factored-centre term, the row factor.
FMAs are rounded once, exactly (:func:`fma32`).
"""
from __future__ import annotations

import numpy as np
import torch

from tests._reference import fitq2_trellis as ref

WIDE = ("fq5", "fq5p5", "fq6", ref.PLAIN8)
AMAX_FLOOR = np.float32(1e-8)


def fma32(a, b, c) -> np.ndarray:
    """``fl32(a * b + c)`` with one rounding (round to nearest even), elementwise over float32 arrays.

    ``a * b`` is exact in float64; ``s + e = a*b + c`` exactly (TwoSum). Rounding ``s`` to float32 is wrong only when
    ``s`` is a float32 midpoint and ``e != 0``; then ``s`` moves one float64 ulp towards ``e`` (still on the correct
    side of the midpoint, which is representable)."""
    a, b, c = (np.asarray(v, dtype=np.float32) for v in (a, b, c))
    p = a.astype(np.float64) * b.astype(np.float64)
    c64 = c.astype(np.float64)
    s = p + c64
    bb = s - p
    e = (p - (s - bb)) + (c64 - bb)
    bits = s.view(np.uint64)
    exp = (bits >> np.uint64(52)) & np.uint64(0x7FF)
    # Normal float32 results: a midpoint has float64 mantissa bits 28..0 == 1 << 28.
    midpoint = ((bits & np.uint64((1 << 29) - 1)) == np.uint64(1 << 28)) & (exp >= np.uint64(1023 - 126))
    fix = midpoint & (e != 0)
    if fix.any():
        s = s.copy()
        s[fix] = np.nextafter(s[fix], np.where(e[fix] > 0, np.inf, -np.inf))
    tiny = (s != 0) & (exp < np.uint64(1023 - 126))
    if (tiny & (e != 0)).any():
        raise ValueError("fma32: float32 subnormal results with an inexact float64 sum are not handled")
    return s.astype(np.float32)


def centre(code: str) -> float:
    if code == ref.PLAIN8:
        return 0.0
    c = ref.CODES[code].centre
    return c - 128.0 if code in WIDE else c


def unit(code: str):
    return None if code == ref.PLAIN8 else np.float32(ref.f32(ref.CODES[code].unit_bits).item())


def s8_weights(q: torch.Tensor, code: str) -> torch.Tensor:
    """INT8 weights of unsigned codes: ``q`` (``q - 128`` for the wide codes and plain8)."""
    return q - 128 if code in WIDE else q


def dense_q_matrix(q: torch.Tensor, k: int, n: int, side: int) -> torch.Tensor:
    """Per-tile values ``[count, 256]`` (2.0 order) of a dense payload to the ``[k, n]`` matrix (outer tile order of
    ``fitq2_trellis.dense_matrix``)."""
    tiles = q.reshape(-1, 16, 16).transpose(1, 2)
    if side == 1:
        return torch.cat([ref.unit_matrix(t, "gate", k) for t in tiles.reshape(n // 128, -1, 16, 16)], dim=1)
    return torch.cat([ref.unit_matrix(t, "down", n) for t in tiles.reshape(k // 128, -1, 16, 16)], dim=0)


def quantize(x: np.ndarray, block_scales: np.ndarray | None = None):
    """Natural-order FP32 activations ``[rows, K]`` (BF16 values) to ``(a int64 [rows, K], s float32 [rows, K/128],
    sum_a int64 [rows, K/128], S float32 [rows])``."""
    x = np.asarray(x, dtype=np.float32)
    rows, k = x.shape
    xb = x.reshape(rows, k // 128, 128)
    amax = np.maximum(np.abs(xb).max(axis=-1), AMAX_FLOOR).astype(np.float32)
    inv = (np.float32(127.0) / amax).astype(np.float32)
    prod = (xb * inv[..., None]).astype(np.float32)
    a = np.rint(prod).astype(np.int64)
    assert np.abs(a).max(initial=0) <= 127
    s = (amax / np.float32(127.0)).astype(np.float32)
    if block_scales is not None:
        s = (s * np.asarray(block_scales, dtype=np.float32)[None, :]).astype(np.float32)
    sum_a = a.sum(axis=-1)
    nkb = k // 128
    lanes = np.zeros((rows, 32), dtype=np.float32)
    for kb in range(nkb):
        j = kb % 32
        lanes[:, j] = fma32(s[:, kb], sum_a[:, kb].astype(np.float32), lanes[:, j])
    for i in range(5):
        lanes = (lanes + lanes[:, np.arange(32) ^ (1 << i)]).astype(np.float32)
    return a.reshape(rows, k), s, sum_a, lanes[:, 0].copy()


def forward(x: np.ndarray, w8: torch.Tensor, srow: np.ndarray, code: str, block_scales: np.ndarray | None = None):
    """INT8 decode output ``[rows, N]`` float32 for natural-order activations ``x [rows, K]`` and INT8 weights
    ``w8 [K, N]``."""
    a, s, _, S = quantize(x, block_scales)
    rows, k = a.shape
    n = w8.shape[1]
    nkb = k // 128
    a_b = torch.from_numpy(a.reshape(rows, nkb, 128)).double()
    w_b = w8.reshape(nkb, 128, n).double()
    acc = torch.einsum("rbk,bkn->rbn", a_b, w_b).numpy()  # exact: |acc| < 2^22
    acc32 = acc.astype(np.float32)
    assert np.array_equal(acc32.astype(np.float64), acc)
    total = np.zeros((rows, n), dtype=np.float32)
    for split in range((k + 1023) // 1024):
        t = np.zeros((rows, n), dtype=np.float32)
        for kb in range(8 * split, min(8 * split + 8, nkb)):
            t = fma32(acc32[:, kb, :], s[:, kb:kb + 1], t)
        total = (total + t).astype(np.float32)
    c = centre(code)
    if c != 0.0:
        total = fma32(np.float32(-c), S[:, None], total)
    f = np.asarray(srow, dtype=np.float32)
    u = unit(code)
    if u is not None:
        f = (f * u).astype(np.float32)
    return (total * f[None, :]).astype(np.float32)


def produce(x: torch.Tensor) -> torch.Tensor:
    """Natural-order activations in the A16 producer order (what the rotated-input ABI reads)."""
    return torch.index_select(x, -1, ref.a16_perm_index(x.shape[-1]).to(x.device))
