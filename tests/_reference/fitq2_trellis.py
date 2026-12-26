"""Independent Torch CPU oracle for FITQ 2.0 tiles (no kernel imports).

FITQ 2.0 stores one matrix ``[N, K]`` (outputs, inputs) as ``streams`` U32
``[K/16, N/16, W]``: tile ``(ti, tj)`` covers inputs ``16*ti..+15`` and outputs
``16*tj..+15``. Value ``p = 0..255`` of a tile is output ``p >> 4``, input
``p & 15`` (row-major over ``[N, K]``); step ``t = p >> 2`` holds values
``4t..4t+3``, so a step is one output and four consecutive inputs. Every code
stores its words planar: the coarse ring ``C[0 .. 2*kS-1]`` then the fine words
``F[...]`` (fq4 and fq6 included). ``plain8`` is an untiled U8 ``[N, K]`` matrix.

Code math, units and centres follow FITQ 2.0 (https://github.com/Morrowmake/fitq, Apache-2.0).
The oracle reads the circular trellis state bit by bit independently of the kernels.

Engine lane mapping (#1030 design section 3, option C): lane ``l`` with
``g = l >> 2`` and ``c = l & 3`` decodes steps ``8g + c`` and ``8g + 4 + c``:
physical outputs ``2g`` (MMA n-half 0) and ``2g + 1`` (n-half 1), inputs
``4c .. 4c+3``. The bf16 ``m16n8k16`` B pairs are ``(4c, 4c+1)`` and
``(4c+2, 4c+3)``; the activation for logical k must be physical input
:data:`A16_K_PERM` ``[k]``. An INT8 ``m16n8k32`` B register is a whole step
word (tile ``ti`` gives ``b0``, tile ``ti + 1`` gives ``b1``) with no
activation permutation. The accumulators of a lane cover physical outputs
``4c .. 4c+3``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from tests._reference import fitq2_lowbit as _low

K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
M32 = 0xFFFFFFFF
NIB = 0x0F0F0F0F


class Code(NamedTuple):
    """One FITQ 2.0 trellis code (contract #1005 section 3)."""
    name: str
    ks: int        # coarse bits per 4-value step
    window: int    # L, state bits
    coarse: int    # Q2, Q3 or Q4 value function
    f_bits: int    # uncoded bits per value
    sc: int
    delta: int
    centre2: int   # twice the centre
    unit_bits: int

    @property
    def coarse_words(self) -> int:
        return 2 * self.ks

    @property
    def words(self) -> int:
        return 2 * self.ks + 8 * self.f_bits

    @property
    def centre(self) -> float:
        return self.centre2 / 2


CODES = {code.name: code for code in (
    Code("fq2", 8, 32, 3, 0, 1, 0, 45, 0x3E004030),
    Code("fq2p5", 10, 32, 3, 0, 1, 0, 45, 0x3E05617A),
    Code("fq3", 8, 32, 2, 1, 1, 8, 38, 0x3E18A01C),
    Code("fq3p5", 6, 24, 2, 2, 1, 4, 42, 0x3E14F4B8),
    Code("fq4", 8, 32, 3, 2, 1, 4, 57, 0x3DF62ACF),
    Code("fq4p5", 10, 32, 3, 2, 1, 4, 57, 0x3DFCE181),
    Code("fq5", 8, 32, 3, 3, 4, 7, 229, 0x3D073D59),
    Code("fq5p5", 6, 24, 3, 4, 3, 4, 195, 0x3D1DDC2B),
    Code("fq6", 8, 32, 4, 4, 3, 4, 240, 0x3D116618),
)}
PLAIN8 = "plain8"
# Logical k of the bf16 m16n8k16 A fragment -> physical input of the 16-wide chunk.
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


def _fine(fine: torch.Tensor, code: Code, t: int) -> torch.Tensor:
    """Fine bits of step ``t`` per byte (contract section 4)."""
    if code.f_bits == 1:
        return (fine[..., t >> 3] >> (t & 7)) & 0x01010101
    if code.f_bits == 2:
        return (fine[..., t >> 2] >> (2 * (t & 3))) & 0x03030303
    if code.f_bits == 4:
        return (fine[..., t >> 1] >> (4 * (t & 1))) & NIB
    u = fine[..., 3 * (t >> 3):3 * (t >> 3) + 3]
    i = t & 7
    if i < 6:
        return (u[..., i >> 1] >> (3 * (i & 1))) & 0x07070707
    if i == 6:
        return ((u[..., 0] >> 6) & 0x03030303) | ((u[..., 1] >> 4) & 0x04040404)
    return ((u[..., 1] >> 7) & 0x01010101) | ((u[..., 2] >> 5) & 0x06060606)


def step_codes(streams, code: str) -> torch.Tensor:
    """Packed u8x4 code words ``r[..., t]`` of the 64 steps (byte ``v`` = value ``4t + v``)."""
    spec = CODES[code]
    words = as_words(streams, code)
    coarse, fine = words[..., :spec.coarse_words], words[..., spec.coarse_words:]
    bits = 64 * spec.ks
    stream = ((coarse[..., :, None] >> torch.arange(31, -1, -1)) & 1).flatten(-2)
    out = torch.empty((*words.shape[:-1], 64), dtype=torch.int64)
    for t in range(64):
        end = spec.ks * (t + 1)
        x = torch.zeros(words.shape[:-1], dtype=torch.int64)
        for bit in range(end - spec.window, end):
            x = (x << 1) | stream[..., bit % bits]
        a, b = (x * K0[t & 3]) & M32, (x * K1[t & 3]) & M32
        c = (a & NIB) + ((a >> 4) & NIB)
        if spec.coarse >= 3:
            c = c + (b & NIB)
        if spec.coarse == 4:
            c = c + ((b >> 4) & NIB)
        f = _fine(fine, spec, t) if spec.f_bits else 0
        out[..., t] = (spec.sc * c + spec.delta * f) & M32
    return out


def decode_codes(streams, code: str) -> torch.Tensor:
    """Unsigned codes ``q[..., p]`` of each tile in 2.0 value order, ``p = 0..255``."""
    r = step_codes(streams, code)
    return torch.stack([(r >> (8 * v)) & 255 for v in range(4)], dim=-1).flatten(-2)


def tile_matrix(values: torch.Tensor) -> torch.Tensor:
    """``[..., 256]`` in 2.0 value order to ``[..., 16 outputs, 16 inputs]``."""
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
    """The rotated matrix ``Wr [N, K]`` (FP32): ``value(q) * s_row[n]``, or ``s_row[n] * (u - 128)`` for plain8
    (``streams`` is then the U8 ``[N, K]`` matrix)."""
    n, k = shape
    s = s_row.to(torch.float32).reshape(n, 1)
    if code == PLAIN8:
        return s * (plain8_matrix(streams, shape).to(torch.float32) - 128.0)
    q = decode_codes(as_words(streams, code).reshape(k // 16, n // 16, CODES[code].words), code)
    return value(untile(q), code) * s


def plain8_matrix(u, shape) -> torch.Tensor:
    if isinstance(u, (bytes, bytearray, memoryview)):
        u = np.frombuffer(bytes(u), dtype=np.uint8)
    return torch.as_tensor(np.array(u) if not torch.is_tensor(u) else u).to(torch.int64).reshape(shape)


# ---------------------------------------------------------------------------------------------- engine fragments
def lane_steps(lane: int) -> tuple[int, int]:
    """The two steps of lane ``l``: n-half 0 (output ``2g``) and n-half 1 (output ``2g + 1``)."""
    g, c = lane >> 2, lane & 3
    return 8 * g + c, 8 * g + 4 + c


LANE_STEPS = torch.tensor([lane_steps(lane) for lane in range(32)])
# plain8's loader re-tile keeps contiguous n-halves: n-half h of lane l is output 8h + g (step 32h + l), inputs 4c .. 4c+3.
PLAIN8_LANE_STEPS = torch.tensor([(lane, 32 + lane) for lane in range(32)])


def code_lane_steps(code: str) -> torch.Tensor:
    """``[32, 2]`` steps of each lane's two n-halves: option C, or contiguous n-halves for plain8."""
    return PLAIN8_LANE_STEPS if code == PLAIN8 else LANE_STEPS


def lane_step_words(r: torch.Tensor) -> torch.Tensor:
    """Step words ``[..., 64]`` to the lane's ``[..., 32 lanes, 2 halves]``."""
    return r[..., LANE_STEPS]


def code_spec(code: str):
    """Code spec for any FITQ 2.0 trellis code (both ``fq2 .. fq6`` and sub-2-bit ``fq0p5 .. fq1p75``)."""
    return _low.CODES[code] if code in _low.CODES else CODES[code]


def bf16_fragment(q: torch.Tensor, code: str) -> torch.Tensor:
    """Exact integer the bf16/f16 fragments hold: ``2q - 2*centre`` (fq6: ``q - 120``, plain8: ``u - 128``)."""
    if code == PLAIN8:
        return q - 128
    if code == "fq6":
        return q - 120
    return 2 * q - code_spec(code).centre2


def s8_fragment(q: torch.Tensor, code: str) -> torch.Tensor:
    """Exact INT8 the IMMA fragments hold: as bf16 where it fits a byte, else ``q - floor(centre)`` (fq5, fq5p5:
    the engine adds the half-unit term per block)."""
    if code not in (PLAIN8, "fq6") and code_spec(code).centre2 > 127:
        return q - code_spec(code).centre2 // 2
    return bf16_fragment(q, code)


def engine_scale(s_row: torch.Tensor, code: str) -> torch.Tensor:
    """FP32 factor per output that multiplies the bf16-fragment accumulator: ``s * unit / 2`` (fq6: ``s * unit``,
    plain8: ``s``)."""
    s = s_row.to(torch.float32)
    if code == PLAIN8:
        return s
    unit = f32(code_spec(code).unit_bits)
    return s * (unit if code == "fq6" else unit * torch.tensor(0.5, dtype=torch.float32))


def _bf16_bits(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF


def lane_fragments(q: torch.Tensor, code: str) -> dict[str, torch.Tensor]:
    """Per-lane registers of tiles ``q [..., 256]`` (2.0 order; plain8 ``u``): ``codes`` u8x4 ``[..., 32, 2]`` (raw
    ``q`` bytes, inputs ``4c + v``), ``bf16`` ``[..., 32, 4]`` = (half 0 b0, half 0 b1, half 1 b0, half 1 b1) and
    ``s8`` ``[..., 32, 2]`` (half 0, half 1), all as u32 bit patterns."""
    steps = q.reshape(*q.shape[:-1], 64, 4)[..., code_lane_steps(code), :]  # [..., 32, 2, 4]
    pack8 = lambda b: sum((b[..., v] & 255) << (8 * v) for v in range(4))
    halves = _bf16_bits(bf16_fragment(steps, code).to(torch.float32))
    bf16 = (halves[..., 0::2] | (halves[..., 1::2] << 16)).flatten(-2)
    return {"codes": pack8(steps), "bf16": bf16, "s8": pack8(s8_fragment(steps, code))}


def plain8_lane_tiles(u, shape) -> torch.Tensor:
    """The loader's plain8 re-tile ``[K/16, N/16, 256]`` U8 in lane order: byte ``8l + 4h + v`` of tile
    ``(ti, tj)`` is ``u[16tj + 8h + g, 16ti + 4c + v]`` (contiguous n-halves, the A16 producer's k order)."""
    n, k = shape
    q = plain8_tiles(u, shape).reshape(k // 16, n // 16, 64, 4)
    return q[:, :, PLAIN8_LANE_STEPS.flatten(), :].reshape(k // 16, n // 16, 256)


def plain8_tiles(u, shape) -> torch.Tensor:
    """``u [N, K]`` as tiles ``[K/16, N/16, 256]`` in 2.0 value order (the decode view of trellis codes)."""
    n, k = shape
    m = plain8_matrix(u, shape)
    return m.reshape(n // 16, 16, k // 16, 16).permute(2, 0, 1, 3).reshape(k // 16, n // 16, 256)


def a16_permute(x: torch.Tensor) -> torch.Tensor:
    """Activations ``[..., K]`` in logical m16n8k16 k order: chunk position ``j`` holds physical input
    ``A16_K_PERM[j]`` (what an ``ldmatrix`` path stages)."""
    k = x.shape[-1]
    perm = (torch.arange(k // 16)[:, None] * 16 + torch.tensor(A16_K_PERM)).flatten()
    return x[..., perm]


# ------------------------------------------------------------------------------------- dense kernel payloads (#1037)
# The dense kernels keep the codebook ids as program keys; their tiles are FITQ 2.0 tiles, staged by the loader.
DENSE_CODE = {
    "fitq_t4": "fq4", "fitq_q4k6": "fq6", "fitq_plain8": PLAIN8,
    "fitq_fq0p5": "fq0p5", "fitq_fq0p75": "fq0p75", "fitq_fq1": "fq1",
    "fitq_fq1p25": "fq1p25", "fitq_fq1p5": "fq1p5", "fitq_fq1p75": "fq1p75",
    "fitq_fq2": "fq2", "fitq_q3k2p5": "fq2p5", "fitq_fq3": "fq3", "fitq_q2k3p5": "fq3p5",
    "fitq_q3k4p5": "fq4p5", "fitq_q3k5": "fq5", "fitq_q3k5p5": "fq5p5",
}
DENSE_BITS = {
    "fitq_t4": 4, "fitq_q4k6": 6, "fitq_plain8": 8,
    "fitq_fq0p5": 20050, "fitq_fq0p75": 20075, "fitq_fq1": 20100,
    "fitq_fq1p25": 20125, "fitq_fq1p5": 20150, "fitq_fq1p75": 20175,
    "fitq_fq2": 2020, "fitq_q3k2p5": 10325, "fitq_fq3": 2030, "fitq_q2k3p5": 10235,
    "fitq_q3k4p5": 10345, "fitq_q3k5": 1035, "fitq_q3k5p5": 10355,
}
# Loader staging of fq6 tiles (#1036 ``c_il``, a whole-word interleave): per lane group g the words
# C[2g], C[2g+1], F[4g], F[4g+2], F[4g+1], F[4g+3]; of fq4 tiles (#1056): C[2g], C[2g+1], F[2g], F[2g+1]. The planar
# codes are staged as stored.
FQ6_STAGED_ORDER = [w for g in range(8) for w in (2 * g, 2 * g + 1, 16 + 4 * g, 18 + 4 * g, 17 + 4 * g, 19 + 4 * g)]
FQ4_STAGED_ORDER = [w for g in range(8) for w in (2 * g, 2 * g + 1, 16 + 2 * g, 17 + 2 * g)]
STAGED_ORDER = {"fq6": FQ6_STAGED_ORDER, "fq4": FQ4_STAGED_ORDER}


def dense_tile_words(codebook: str) -> int:
    code = DENSE_CODE[codebook]
    return 64 if code == PLAIN8 else code_spec(code).words


def dense_stage(words: np.ndarray, codebook: str) -> np.ndarray:
    """Planar 2.0 tile words ``[tiles, W]`` in the kernel's staged order."""
    order = STAGED_ORDER.get(DENSE_CODE[codebook])
    return words if order is None else words[:, order]


def dense_tiles(rng, count: int, codebook: str, words: np.ndarray | None = None):
    """``count`` random FITQ 2.0 tiles (or the given planar ``words``): the staged payload bytes and the unsigned
    codes ``[count, 256]`` in 2.0 value order. plain8 tiles hold random bytes in 2.0 order and are staged in lane
    order (:func:`plain8_lane_tiles`)."""
    code = DENSE_CODE[codebook]
    if code == PLAIN8:
        q = rng.integers(0, 256, (count, 256), dtype=np.uint8)
        staged = q.reshape(count, 64, 4)[:, PLAIN8_LANE_STEPS.flatten().numpy(), :]
        return np.ascontiguousarray(staged).tobytes(), torch.from_numpy(q.astype(np.int64))
    spec = code_spec(code)
    if words is None:
        words = rng.integers(0, 1 << 32, (count, spec.words), dtype=np.uint32)
    decoder = _low.decode_codes if code in _low.CODES else decode_codes
    q = decoder(words.astype(np.int64), code)
    return np.ascontiguousarray(dense_stage(words, codebook)).astype("<u4").tobytes(), q


def dense_payload_codes(data: bytes, codebook: str) -> torch.Tensor:
    """Unsigned codes ``[tiles, 256]`` (2.0 value order) of staged dense payload bytes, any bytes allowed: the
    inverse of :func:`dense_tiles`' staging."""
    code = DENSE_CODE[codebook]
    if code == PLAIN8:
        staged = np.frombuffer(data, dtype=np.uint8).reshape(-1, 64, 4)
        q = np.empty_like(staged)
        q[:, PLAIN8_LANE_STEPS.flatten().numpy(), :] = staged
        return torch.from_numpy(q.reshape(-1, 256).astype(np.int64))
    spec = code_spec(code)
    words = np.frombuffer(data, dtype="<u4").reshape(-1, spec.words)
    if code in STAGED_ORDER:
        natural = np.empty_like(words)
        natural[:, STAGED_ORDER[code]] = words
        words = natural
    decoder = _low.decode_codes if code in _low.CODES else decode_codes
    return decoder(words.astype(np.int64), code)


def dense_engine_tiles(q: torch.Tensor, codebook: str) -> torch.Tensor:
    """Exact bf16/f16 fragment integers of tiles ``q [count, 256]`` as ``[count, 16 inputs, 16 outputs]``."""
    return bf16_fragment(q, DENSE_CODE[codebook]).reshape(-1, 16, 16).transpose(1, 2)


def unit_matrix(tiles: torch.Tensor, projection: str, hidden: int) -> torch.Tensor:
    """Per-tile ``[16 inputs, 16 outputs]`` values of one 128-wide native shard to ``[k, n]``."""
    if projection in ("gate", "up"):
        return tiles.reshape(hidden // 16, 8, 16, 16).permute(0, 2, 1, 3).reshape(hidden, 128)
    if projection == "down":
        return tiles.reshape(hidden // 128, 8, 8, 16, 16).permute(1, 3, 0, 2, 4).reshape(128, hidden)
    raise ValueError(projection)


def dense_matrix(q: torch.Tensor, codebook: str, k: int, n: int, side: int) -> torch.Tensor:
    """Fragment integers ``[k, n]`` of a dense payload's tiles (128-wide shards on ``side``)."""
    tiles = dense_engine_tiles(q, codebook)
    if side == 1:
        return torch.cat([unit_matrix(t, "gate", k) for t in tiles.reshape(n // 128, -1, 16, 16)], dim=1)
    return torch.cat([unit_matrix(t, "down", n) for t in tiles.reshape(k // 128, -1, 16, 16)], dim=0)


def a16_perm_index(k: int) -> torch.Tensor:
    """Index ``[K]``: position ``j`` of a producer-ordered activation row holds physical input ``index[j]``."""
    return (torch.arange(k // 16)[:, None] * 16 + torch.tensor(A16_K_PERM)).flatten()


def fq6_max_tile() -> np.ndarray:
    """Planar fq6 words of a tile that holds the largest code, 240 (one value in about two million of random tiles):
    step 3's state has every nibble of byte 3 of ``x*K0`` and ``x*K1`` at 15, and its fine nibble is 15. (Byte 0 can
    never: the multipliers' low bytes are odd, so each fixes the state's low byte, to different values.)"""
    rng = np.random.default_rng(240)
    while True:
        x = rng.integers(0, 1 << 32, 1 << 20, dtype=np.uint64)
        a, b = ((x * K0[3]) & M32) >> 24, ((x * K1[3]) & M32) >> 24
        hit = np.flatnonzero((a == 0xFF) & (b == 0xFF))
        if hit.size:
            break
    words = np.zeros(CODES["fq6"].words, dtype=np.uint32)
    # Step 3 reads stream bits 0..31 (end 8 * 4 = 32): the first coarse word, MSB first.
    words[0] = int(x[hit[0]])
    words[16 + 1] = 0xF0000000  # F[t >> 1 = 1], nibble 4 * (t & 1) of byte 3
    return words
