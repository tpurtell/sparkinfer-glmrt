"""Independent bit-serial Torch CPU oracle for the FITQ 2.0 codes below 2 bits (#1052; no kernel imports).

FORMAT_2_DEV sections 2, 2.1 and 3. A matrix ``[N, K]`` is stored as U32 ``[K/16, N/16, W]`` tiles, exactly as
:mod:`fitq2_trellis`; value ``p`` of a tile is output ``p >> 4``, input ``p & 15``. Unlike the V=4 codes, a step
holds ``V`` values (V = 4, 8 or 16): step ``t`` is output ``t*V // 16``, inputs ``(t*V) % 16 .. +V-1``, and the
tile has ``n = 256 / V`` steps and ``W = n * kS / 32`` coarse words (no fine words). The state of step ``t`` is the
32 stream bits ending at bit ``(t + 1) * kS`` of the circular MSB-first stream, read bit by bit here. Each step
yields ``V / 4`` packed quads of four values from ``a = x * K0[t & 3]`` and ``b = x * K1[t & 3]`` (wrapping u32):

- ``V16_LIN`` (fq0p5): quad ``q`` = ``(a >> 2q) & 0x03030303``.
- ``V16_TERN`` (fq0p75): ``s = a - ((a >> 1) & 0x55555555)``, quad ``q`` = ``(s >> 2q) & 0x03030303``.
- ``U4_V8`` (fq1): quads ``a & 0x0F0F0F0F`` and ``(a >> 4) & 0x0F0F0F0F``.
- ``Q2`` (fq1p25, fq1p5 at V=8: quads ``nib(a)``, ``nib(b)``; fq1p75 at V=4: ``nib(a)``), ``nib(y)`` = per byte
  sum of its two nibbles.

Value: ``(q - centre) * unit * s_row``. Fragments the kernels multiply are the exact integers ``2q - 2*centre`` in
FP16/BF16 and INT8 alike (every low code has ``q <= 30``), with the row factor ``s_row * unit / 2``.

Engine registers (option C, #1030 section 3 / #1052 design): whatever the per-code lane mapping, lane ``l``
(``g = l >> 2``, ``c = l & 3``) ends with ``r_h`` (``h = 0, 1``) whose byte ``v`` is output ``2g + h``, input
``4c + v`` -- the same registers as the V=4 codes, so producer, epilogue and activation order are shared.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
M32 = 0xFFFFFFFF
NIB = 0x0F0F0F0F


class LowCode(NamedTuple):
    name: str
    v: int          # values per step
    ks: int         # coarse bits per step
    family: str     # V16_LIN, V16_TERN, U4_V8, Q2
    centre2: int    # twice the centre
    unit_bits: int  # FP32 unit (FORMAT_2_DEV section 2)

    @property
    def steps(self) -> int:
        return 256 // self.v

    @property
    def words(self) -> int:
        return self.steps * self.ks // 32

    @property
    def centre(self) -> float:
        return self.centre2 / 2

    @property
    def qmax(self) -> int:
        return {"V16_LIN": 3, "V16_TERN": 2, "U4_V8": 15, "Q2": 30}[self.family]


CODES = {code.name: code for code in (
    LowCode("fq0p5", 16, 8, "V16_LIN", 3, 0x3F40BFF2),
    LowCode("fq0p75", 16, 12, "V16_TERN", 2, 0x3FA43882),
    LowCode("fq1", 8, 8, "U4_V8", 15, 0x3E56958A),
    LowCode("fq1p25", 8, 10, "Q2", 30, 0x3E18AD25),
    LowCode("fq1p5", 8, 12, "Q2", 30, 0x3E19EED5),
    LowCode("fq1p75", 4, 7, "Q2", 30, 0x3E24ED9B),
)}
LOW_CODES = tuple(CODES)
# Logical k of the bf16 m16n8k16 A fragment -> physical input of the 16-wide chunk (same as every V=4 code).
A16_K_PERM = (0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)


def f32(bits: int) -> torch.Tensor:
    return torch.tensor([bits], dtype=torch.int64).to(torch.int32).view(torch.float32)[0]


def as_words(streams, code: str) -> torch.Tensor:
    """Little-endian U32 tile words (bytes, numpy or torch) to int64 ``[..., W]``."""
    width = CODES[code].words
    if isinstance(streams, (bytes, bytearray, memoryview)):
        streams = np.frombuffer(bytes(streams), dtype="<u4")
    words = torch.as_tensor(np.asarray(streams, dtype=np.int64) if not torch.is_tensor(streams) else streams)
    words = words.to(torch.int64) & M32
    if words.numel() % width:
        raise ValueError(f"{code} tiles are {width} words")
    return words.reshape(*(words.shape[:-1] if words.shape[-1] == width else (-1,)), width)


def _quads(x: torch.Tensor, t: int, code: LowCode) -> list[torch.Tensor]:
    a, b = (x * K0[t & 3]) & M32, (x * K1[t & 3]) & M32
    nib = lambda y: (y & NIB) + ((y >> 4) & NIB)
    f = code.family
    if f == "V16_LIN":
        return [(a >> (2 * q)) & 0x03030303 for q in range(4)]
    if f == "V16_TERN":
        s = (a - ((a >> 1) & 0x55555555)) & M32
        return [(s >> (2 * q)) & 0x03030303 for q in range(4)]
    if f == "U4_V8":
        return [a & NIB, (a >> 4) & NIB]
    if f == "Q2":
        return [nib(a), nib(b)][: code.v // 4]
    raise ValueError(f)


def decode_codes(streams, code: str) -> torch.Tensor:
    """Unsigned codes ``q[..., p]`` of each tile in 2.0 value order, ``p = 0..255`` (state read bit by bit)."""
    spec = CODES[code]
    words = as_words(streams, code)
    nbits = spec.steps * spec.ks
    stream = ((words[..., :, None] >> torch.arange(31, -1, -1)) & 1).flatten(-2)
    out = []
    for t in range(spec.steps):
        end = (t + 1) * spec.ks
        x = torch.zeros(words.shape[:-1], dtype=torch.int64)
        for bit in range(end - 32, end):
            x = (x << 1) | stream[..., bit % nbits]
        for cw in _quads(x, t, spec):
            out += [(cw >> (8 * e)) & 0xFF for e in range(4)]
    return torch.stack(out, dim=-1)


def tile_matrix(values: torch.Tensor) -> torch.Tensor:
    return values.reshape(*values.shape[:-1], 16, 16)


def untile(tiles: torch.Tensor) -> torch.Tensor:
    """Per-tile values ``[K/16, N/16, 256]`` (2.0 order) to the ``[N, K]`` matrix."""
    tk, tn = tiles.shape[:2]
    return tile_matrix(tiles).permute(1, 2, 0, 3).reshape(16 * tn, 16 * tk)


def value(q: torch.Tensor, code: str) -> torch.Tensor:
    """FITQ 2.0 value without the row scale, FP32 left to right: ``fl32(fl32(q) - centre) * unit``."""
    spec = CODES[code]
    return (q.to(torch.float32) - spec.centre) * f32(spec.unit_bits)


def rotated(streams, s_row: torch.Tensor, code: str, shape) -> torch.Tensor:
    """The rotated matrix ``Wr [N, K]`` (FP32): ``value(q) * s_row[n]``."""
    n, k = shape
    s = s_row.to(torch.float32).reshape(n, 1)
    q = decode_codes(as_words(streams, code).reshape(k // 16, n // 16, CODES[code].words), code)
    return value(untile(q), code) * s


def bf16_fragment(q: torch.Tensor, code: str) -> torch.Tensor:
    """Exact integer the FP16/BF16 and INT8 fragments hold: ``2q - 2*centre``."""
    return 2 * q - CODES[code].centre2


s8_fragment = bf16_fragment


def engine_scale(s_row: torch.Tensor, code: str) -> torch.Tensor:
    """FP32 factor per output multiplying the fragment accumulator: ``s * unit / 2``."""
    return s_row.to(torch.float32) * (f32(CODES[code].unit_bits) * torch.tensor(0.5, dtype=torch.float32))


def output_unit_bits(code: str) -> int:
    """FP32 bits of ``unit / 2`` (every low-code unit is a normal float)."""
    return CODES[code].unit_bits - (1 << 23)


# ---------------------------------------------------------------------------------------------- engine fragments
def lane_value_index() -> torch.Tensor:
    """``[32 lanes, 2 halves, 4 bytes]`` tile value index ``p`` of option C's registers: output ``2g + h``, input
    ``4c + v``."""
    idx = torch.empty((32, 2, 4), dtype=torch.int64)
    for lane in range(32):
        g, c = lane >> 2, lane & 3
        for h in range(2):
            for v in range(4):
                idx[lane, h, v] = 16 * (2 * g + h) + 4 * c + v
    return idx


LANE_INDEX = lane_value_index()


def _f16_bits(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.float16).view(torch.int16).to(torch.int64) & 0xFFFF


def lane_fragments(q: torch.Tensor, code: str) -> dict[str, torch.Tensor]:
    """Per-lane option C registers of tiles ``q [..., 256]``: ``codes`` u8x4 ``[..., 32, 2]`` (raw ``q``), ``f16``
    ``[..., 32, 4]`` = (half 0 b0, half 0 b1, half 1 b0, half 1 b1) and ``s8`` ``[..., 32, 2]``, as u32 bits."""
    vals = q[..., LANE_INDEX]  # [..., 32, 2, 4]
    pack8 = lambda b: sum((b[..., v] & 255) << (8 * v) for v in range(4))
    halves = _f16_bits(bf16_fragment(vals, code).to(torch.float32))
    f16 = (halves[..., 0::2] | (halves[..., 1::2] << 16)).flatten(-2)
    return {"codes": pack8(vals), "f16": f16, "s8": pack8(s8_fragment(vals, code))}


# -------------------------------------------------------------------------------------------------- test tiles
def random_tiles(gen: torch.Generator, count: int, code: str) -> torch.Tensor:
    """``[count, W]`` int64 random tile words (any U32 stream is a valid tile)."""
    return torch.randint(0, 1 << 32, (count, CODES[code].words), generator=gen, dtype=torch.int64)


def edge_tiles(code: str) -> torch.Tensor:
    """Edge streams: all zeros, all ones, alternating bits, single set bits at the ring wrap (first/last bit), a
    walking word, and every ring word = 0x80000001 (state crossing the wrap)."""
    w = CODES[code].words
    rows = [[0] * w, [M32] * w, [0xAAAAAAAA] * w, [0x55555555] * w,
            [0x80000000] + [0] * (w - 1), [0] * (w - 1) + [1],
            [(0x01234567 * (i + 1)) & M32 for i in range(w)], [0x80000001] * w]
    return torch.tensor(rows, dtype=torch.int64)
