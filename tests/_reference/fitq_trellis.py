"""Independent Torch CPU oracle for MC-FITQ tiles (no kernel imports).

Storage contract: GPTQModel ``docs/exl3-fitq-layout.md``. The code math is the
FITQ format's (https://github.com/Morrowmake/fitq, Apache-2.0; ``FORMAT.md``
sections 5.2, 6.3 and 6.7). The coarse state is read bit by bit from the
circular stream, as the format's normative decoder does, rather than with the
word shifts the kernels use.
"""
import numpy as np
import torch

BITS = {"fitq_t4": 4, "fitq_t6": 6, "fitq_plain8": 8}
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
CENTRE = {"fitq_t4": 28.5, "fitq_t6": 112.5, "fitq_plain8": 128.0}
UNIT_BITS = {"fitq_t4": 0x3DF62ACF, "fitq_t6": 0x3D16A4F8}
M32 = 0xFFFFFFFF


def _f32(bits):
    return torch.tensor([bits], dtype=torch.int64).to(torch.int32).view(torch.float32)[0]


def tile_words(data, codebook):
    bits = BITS[codebook]
    if len(data) % (32 * bits):
        raise ValueError("expected complete tiles")
    words = np.frombuffer(bytes(data), dtype="<u4").astype(np.int64)
    return torch.from_numpy(words).reshape(-1, 8 * bits)


def decode_codes(data, codebook):
    """Unsigned codes ``q[tile, p]`` in the tile's value order, ``p = 0..255``."""
    words = tile_words(data, codebook)
    tiles = words.shape[0]
    if codebook == "fitq_plain8":
        return torch.from_numpy(np.frombuffer(bytes(data), dtype=np.uint8).astype(np.int64)).reshape(tiles, 256)
    width = 2 if codebook == "fitq_t4" else 3
    coarse = words[:, 0::width]
    stream = ((coarse[:, :, None] >> torch.arange(31, -1, -1)) & 1).reshape(tiles, 512)
    q = torch.empty((tiles, 256), dtype=torch.int64)
    for t in range(64):
        j, i = t >> 2, t & 3
        x = torch.zeros(tiles, dtype=torch.int64)
        for bit in range(32):
            x = (x << 1) | stream[:, (8 * (t + 1) - 32 + bit) % 512]
        a, b = (x * K0[i]) & M32, (x * K1[i]) & M32
        c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)
        if codebook == "fitq_t4":
            f = (words[:, 2 * j + 1] >> (2 * i)) & 0x03030303
            r = c + 4 * f
        else:
            f = (words[:, 3 * j + 1 + (i >> 1)] >> (4 * (i & 1))) & 0x0F0F0F0F
            r = 4 * c + 3 * f
        for v in range(4):
            q[:, 4 * t + v] = (r >> (8 * v)) & 255
    return q


def tile_matrix(values):
    """``[tiles, 256]`` in value order to ``[tiles, 16 input rows, 16 output columns]``."""
    out = torch.empty((values.shape[0], 16, 16), dtype=values.dtype)
    for p in range(256):
        b, a, qq, nn, m = p >> 5, (p >> 3) & 3, (p >> 2) & 1, (p >> 1) & 1, p & 1
        out[:, 8 * nn + 2 * a + m, 8 * qq + b] = values[:, p]
    return out


def engine_fragments(data, codebook):
    """The exact integers the kernels feed the MMA: ``2q - 2*centre`` (plain8: ``u - 128``)."""
    q = decode_codes(data, codebook)
    return q - 128 if codebook == "fitq_plain8" else 2 * q - int(2 * CENTRE[codebook])


def engine_scale(srow, codebook):
    """FP32 factor the kernels apply per output feature: ``fp32(srow) * unit / 2``."""
    s = srow.to(torch.float32)
    if codebook == "fitq_plain8":
        return s
    return s * (_f32(UNIT_BITS[codebook]) * torch.tensor(0.5, dtype=torch.float32))


def format_weight(q, s, codebook):
    """Format value arithmetic: FP32, left to right, for codes ``q`` and scales ``s``."""
    qf, s = q.to(torch.float32), s.to(torch.float32)
    if codebook == "fitq_plain8":
        return s * (qf - 128.0)
    return ((qf - CENTRE[codebook]) * _f32(UNIT_BITS[codebook])) * s


def unit_matrix(tiles, projection, hidden):
    """Per-tile ``[16,16]`` values of one 128-wide native shard to ``[k, n]``."""
    if projection in ("gate", "up"):
        return tiles.reshape(hidden // 16, 8, 16, 16).permute(0, 2, 1, 3).reshape(hidden, 128)
    if projection == "down":
        return tiles.reshape(hidden // 128, 8, 8, 16, 16).permute(1, 3, 0, 2, 4).reshape(128, hidden)
    raise ValueError(projection)
