"""Host data for the lane-mapping microbench: random tiles in each variant's layout and their exact references.

Speed does not depend on code values, so every arm streams random words of its own layout (shape twins).
Correctness uses the CPU oracles: ``tests/_reference/fitq2_trellis.py`` (C3, FITQ 2.0 order) for ``c`` and ``a``,
``tests/_reference/fitq_trellis.py`` for ``mc``. Fragments and integer activations keep every GEMM exact in FP32,
so outputs compare bit for bit.
"""
from __future__ import annotations

import numpy as np
import torch

from tests._reference import fitq2_trellis as ref2
from tests._reference import fitq_trellis as ref1

from .frag import C_IL_ORDER, MC_KIND, TILE_WORDS


def random_tiles(kind: str, n: int, k: int, gen: torch.Generator) -> torch.Tensor:
    """Logical tiles ``[K/16, N/16, W]`` (int32 bit patterns) of random words."""
    w = TILE_WORDS[kind]
    return torch.randint(-(1 << 31), 1 << 31, (k // 16, n // 16, w), generator=gen, dtype=torch.int64).to(torch.int32)


def tiles_for_variant(kind: str, variant: str, n: int, k: int, gen: torch.Generator):
    """``(tiles [K/16, N/16, W] int32, u8 matrix or None)``: plain8 ``c`` tiles are the loader's lane-order re-tile
    of a random ``u [N, K]``, plain8 ``a`` tiles its 2.0 row-major tiles; everything else is random words."""
    if variant == "c_il" and kind != "plain8":
        t = random_tiles(kind, n, k, gen)
        return t[..., list(C_IL_ORDER[kind])].contiguous(), None
    if kind != "plain8" or variant == "mc":
        return random_tiles(kind, n, k, gen), None
    u = torch.randint(0, 256, (n, k), generator=gen, dtype=torch.int64)
    t = ref2.plain8_lane_tiles(u, (n, k)) if variant in ("c", "c_il") else ref2.plain8_tiles(u, (n, k))
    t = t.to(torch.uint8).contiguous().view(torch.int32).reshape(k // 16, n // 16, 64)
    return t, u


def fragment_matrix(kind: str, variant: str, tiles: torch.Tensor, u) -> torch.Tensor:
    """Exact integer B matrix ``[N, K]`` (int64) the kernels multiply: ``2q - 2*centre`` (fq6 ``q - 120``, plain8
    ``u - 128``), decoded by the variant's oracle."""
    tk, tn, w = tiles.shape
    n, k = 16 * tn, 16 * tk
    if variant == "mc":
        raw = tiles.contiguous().numpy().astype("<i4").tobytes()
        q = ref1.decode_codes(raw, MC_KIND[kind])                # [tiles, 256] MC value order
        frags = q - 120 if kind == "fq6" else q - 128 if kind == "plain8" else 2 * q - int(2 * ref1.CENTRE[MC_KIND[kind]])
        m = ref1.tile_matrix(frags)                              # [tiles, 16 in, 16 out]
        return m.reshape(tk, tn, 16, 16).permute(1, 3, 0, 2).reshape(n, k)
    if kind == "plain8":
        return u - 128
    if variant == "c_il":
        inverse = [0] * len(C_IL_ORDER[kind])
        for pos, w in enumerate(C_IL_ORDER[kind]):
            inverse[w] = pos
        tiles = tiles[..., inverse]
    words = tiles.to(torch.int64) & 0xFFFFFFFF
    q = ref2.decode_codes(words, kind)                          # [K/16, N/16, 256] 2.0 order
    return ref2.bf16_fragment(ref2.untile(q), kind)


def s8_matrix(kind: str, variant: str, frag16: torch.Tensor) -> torch.Tensor:
    """The INT8 fragments equal the 16-bit ones for every code here (fq3, fq4, fq6, plain8)."""
    return frag16


def engine_scale(kind: str, s_row: torch.Tensor) -> torch.Tensor:
    """FP32 output factor per column (identical for MC and 2.0)."""
    return ref2.engine_scale(s_row, kind)


def random_srow(n: int, gen: torch.Generator) -> torch.Tensor:
    return (torch.rand(n, generator=gen, dtype=torch.float32) + 0.5).contiguous()


def int_acts(rows: int, k: int, gen: torch.Generator, lo: int = -3, hi: int = 3) -> torch.Tensor:
    return torch.randint(lo, hi + 1, (rows, k), generator=gen, dtype=torch.int64)


def a16_perm(k: int) -> torch.Tensor:
    """Physical input index for each logical k of a ``c`` ldmatrix-fed activation (``FITQ2_A16_K_PERM`` per 16)."""
    return (torch.arange(k // 16)[:, None] * 16 + torch.tensor(ref2.A16_K_PERM)).flatten()


# MC's INT8 path feeds IMMA B registers ``{2c, 2c+1, 2c+8, 2c+9}`` of one 16-chunk, so the activations are pre-permuted
# (``_fitq_a8.py``): logical k ``4c + v`` holds physical ``2c + (v & 1) + 8 (v >> 1)``.
A8_MC_PERM = tuple(2 * (j >> 2) + (j & 1) + 8 * ((j >> 1) & 1) for j in range(16))


def a8_mc_perm(k: int) -> torch.Tensor:
    return (torch.arange(k // 16)[:, None] * 16 + torch.tensor(A8_MC_PERM)).flatten()


def reference(x: torch.Tensor, b: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """``x [R, K] @ b[N, K]^T`` exactly (integers), then the FP32 factor per column (one rounding)."""
    acc = (x.to(torch.float64) @ b.to(torch.float64).T)
    assert acc.abs().max() < 2 ** 24, "integer sums must stay exact in FP32"
    acc = acc.to(torch.float32)
    return acc if scale is None else acc * scale[None, :]


def dense_outer_order(tiles: torch.Tensor) -> torch.Tensor:
    """Logical tiles ``[K/16, N/16, W]`` to the dense decode kernels' default order: N128 blocks, then k16, then the
    8 N16 tiles of the block (``FitqDecode`` with ``sharded_side != 2``)."""
    tk, tn, w = tiles.shape
    return tiles.reshape(tk, tn // 8, 8, w).permute(1, 0, 2, 3).contiguous()


def _check_a8_perm():
    # The MC INT8 register of k-group c is MC step {2c, 2c+1, 2c+8, 2c+9}.
    for c in range(4):
        assert A8_MC_PERM[4 * c:4 * c + 4] == (2 * c, 2 * c + 1, 2 * c + 8, 2 * c + 9)


_check_a8_perm()
