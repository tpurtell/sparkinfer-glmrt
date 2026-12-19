"""Independent Torch CPU oracle for MC-FITQ tiles (no kernel imports).

Storage contract: GPTQModel ``docs/exl3-fitq-layout.md``. The code math is the
FITQ format's (https://github.com/Morrowmake/fitq, Apache-2.0; ``FORMAT.md``
sections 5.2, 6.1, 6.2, 6.3 and 6.7). The trellis state is read bit by bit from
the circular stream, as the format's normative decoder does, rather than with
the word shifts the kernels use.

Codes: the split-trellis ``fitq_t4`` / ``fitq_t6`` (section 6.3), ``fitq_plain8``
(5.2), and the SyAv family (6.2), table-driven over its step width ``kS``:
``fitq_t2`` (8), ``fitq_t2p5`` (10) and ``fitq_t3`` (12). A SyAv tile is its
stream words in order (layout section 3.3). ``fitq_t2p5`` (2.5 bits) is an MC
width with ``.fitq`` marker 25 (its code id, also the kernels' tier key) and a
tile of 20 words (40 int16, 80 bytes); its engine contract is the SyAv one
(``q - 128`` fragments, zero point ``421/256``, row factor ``fp32(srow) * unit``).

The experimental Q codes (#751 ``FORMAT.md``: ``fitq_q2k2`` / ``fitq_q2k3`` / ``fitq_q3k2`` /
``fitq_q3k3``, markers 1022 / 1023 / 1032 / 1033) are the split trellis with the Q2 or Q3 value
function and ``K - 2`` fine bits; their engine contract is t4's (``2q - 2*centre`` fragments, row
factor ``fp32(srow) * unit / 2``). ``unit`` is runtime data there: ``Q_UNIT_BITS`` are the
``codes.json`` defaults.

``fitq_q4k6`` (marker 1046) is the second 6-bit code: the ``fitq_t6`` stream with the coarse value
``c = nib(A) + nib(B)`` and ``q = 3c + 4f``. Its centre is the integer 120, so its engine contract is
``q - 120`` fragments and the row factor ``fp32(srow) * unit``.
Its value function, value arithmetic and unit come
from the FITQ project by Morrowmake (Apache-2.0); this decoder is ours.
"""
import json
import os

import numpy as np
import torch

A16_BITS = {"fitq_q3k2p5": 2.5, "fitq_q2k3p5": 3.5, "fitq_q3k4p5": 4.5, "fitq_q3k5": 5}
BITS = {**A16_BITS, "fitq_fq2": 2, "fitq_fq3": 3, "fitq_t2": 2, "fitq_t2p5": 2.5, "fitq_t3": 3, "fitq_t4": 4, "fitq_t6": 6, "fitq_plain8": 8,
        "fitq_q2k2": 2, "fitq_q2k3": 3, "fitq_q3k2": 2, "fitq_q3k3": 3, "fitq_q4k6": 6}
# Q codes: (marker, uses the second multiply, delta); FORMAT.md section 1.
Q_CODES = {"fitq_q2k2": (1022, False, 0), "fitq_q2k3": (1023, False, 6),
           "fitq_q3k2": (1032, True, 0), "fitq_q3k3": (1033, True, 8)}
FQ_CODES = {"fitq_fq2": (2020, True, 0), "fitq_fq3": (2030, False, 8)}
# The final codes.json units (fp32 bits; the file is data/fitq_q_codes.json), those of the quantizer's code table. An
# earlier format folder had 2-bit units about 5% smaller under the same code ids. A codes.json named by
# B12X_FITQ_CODES_JSON replaces the units of the Q codes it lists; an artifact may list only some of them.
Q_UNIT_BITS = {"fitq_q2k2": 0x3E2D0722, "fitq_q2k3": 0x3E2073F8, "fitq_q3k2": 0x3E080380, "fitq_q3k3": 0x3DF515B1}
if "B12X_FITQ_CODES_JSON" in os.environ:
    with open(os.environ["B12X_FITQ_CODES_JSON"], encoding="utf8") as source:
        Q_UNIT_BITS.update({r["name"]: np.float32(r["unit"]).view(np.uint32).item()
                            for r in json.load(source)["codes"] if r.get("name") in Q_CODES})
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
# FORMAT.md 6.2: one 4-constant table, one mask and one centre for the whole SyAv family; kS bits per step.
SYAV_KS = {"fitq_t2": 8, "fitq_t2p5": 10, "fitq_t3": 12}
# The ``.fitq`` marker / kernel tier key of each SyAv code: K bits per weight, or 10 * rate (t2p5).
SYAV_CODE_IDS = {"fitq_t2": 2, "fitq_t2p5": 25, "fitq_t3": 3}
SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
SYAV_M = 0x87878787
SYAV_CENTRE = 32347 / 256
CENTRE = {"fitq_fq2": 22.5, "fitq_fq3": 19,
          "fitq_q3k2p5": 22.5, "fitq_q2k3p5": 21, "fitq_q3k4p5": 28.5, "fitq_q3k5": 114.5,
          "fitq_t2": SYAV_CENTRE, "fitq_t2p5": SYAV_CENTRE, "fitq_t3": SYAV_CENTRE,
          "fitq_t4": 28.5, "fitq_t6": 112.5, "fitq_plain8": 128.0,
          "fitq_q2k2": 15.0, "fitq_q2k3": 18.0, "fitq_q3k2": 22.5, "fitq_q3k3": 26.5,
          "fitq_q4k6": 120.0}
# FORMAT.md 6.7: the converter's default units (fp32 bits); MC stores no unit, these are the codes' constants.
UNIT_BITS = {"fitq_fq2": 0x3E004030, "fitq_fq3": 0x3E18A01C,
             "fitq_q3k2p5": 0x3E05617A, "fitq_q2k3p5": 0x3E14F4B8,
             "fitq_q3k4p5": 0x3DFCE181, "fitq_q3k5": 0x3D073D59,
             "fitq_t2": 0x3C99E99B, "fitq_t2p5": 0x3CA84241, "fitq_t3": 0x3CAB35F1,
             "fitq_t4": 0x3DF62ACF, "fitq_t6": 0x3D16A4F8, "fitq_q4k6": 0x3D116618, **Q_UNIT_BITS}
DENSE_PLANAR = {"fitq_q3k4p5": 10345, "fitq_q3k5": 1035, "fitq_q3k5p5": 10355}
A16_BITS["fitq_q3k5p5"] = BITS["fitq_q3k5p5"] = 5.5
CENTRE["fitq_q3k5p5"] = 97.5
UNIT_BITS["fitq_q3k5p5"] = 0x3D1DDC2B
TILE_WORDS = {codebook: int(8 * bits) for codebook, bits in BITS.items()}
M32 = 0xFFFFFFFF


def q_codes_json(units=None):
    """A ``codes.json`` document of the Q codes (FORMAT.md section 1): ``units`` maps code names to fp32 units
    (default: ``Q_UNIT_BITS``, every code)."""
    if units is None:
        units = {name: float(np.array(bits, dtype="<u4").view("<f4")) for name, bits in Q_UNIT_BITS.items()}
    codes = []
    for name, unit in units.items():
        marker, q3, delta = Q_CODES[name]
        codes.append({"name": name, "code_id": marker, "value": "q3" if q3 else "q2", "K": int(BITS[name]),
                      "delta": delta, "centre": CENTRE[name], "unit": float(unit)})
    return {"codes": codes}


def _f32(bits):
    return torch.tensor([bits], dtype=torch.int64).to(torch.int32).view(torch.float32)[0]


def tile_words(data, codebook):
    width = TILE_WORDS[codebook]
    if len(data) % (4 * width):
        raise ValueError("expected complete tiles")
    words = np.frombuffer(bytes(data), dtype="<u4").astype(np.int64)
    return torch.from_numpy(words).reshape(-1, width)


def syav_ring_codes(words, codebook, values=256):
    """FORMAT.md 6.6 ``decode_ring`` for SyAv rings ``words [rings, ceil(values * kS / 128)]``: step ``t`` reads
    the 32 stream bits ending before bit ``kS * (t + 1)``, modulo ``B = values / 4 * kS``, bit by bit."""
    kS = SYAV_KS[codebook]
    if values <= 0 or values % 32:
        raise ValueError("a ring holds a positive multiple of 32 values")
    steps = values // 4
    total = steps * kS
    words = torch.as_tensor(words, dtype=torch.int64).reshape(-1, (total + 31) // 32)
    rings = words.shape[0]
    stream = ((words[:, :, None] >> torch.arange(31, -1, -1)) & 1).reshape(rings, 32 * words.shape[1])[:, :total]
    q = torch.empty((rings, values), dtype=torch.int64)
    for t in range(steps):
        x = torch.zeros(rings, dtype=torch.int64)
        for bit in range(32):
            x = (x << 1) | stream[:, (kS * (t + 1) - 32 + bit) % total]
        r1 = (x * SYAV_K[t & 3]) & M32
        r = ((r1 & SYAV_M) * 0x11 + r1) & M32
        for v in range(4):
            q[:, 4 * t + v] = (r >> (8 * v)) & 255
    return q


def decode_codes(data, codebook):
    """Unsigned codes ``q[tile, p]`` in the tile's value order, ``p = 0..255``."""
    words = tile_words(data, codebook)
    tiles = words.shape[0]
    if codebook in SYAV_KS:
        return syav_ring_codes(words, codebook)
    if codebook == "fitq_plain8":
        return torch.from_numpy(np.frombuffer(bytes(data), dtype=np.uint8).astype(np.int64)).reshape(tiles, 256)
    if codebook in A16_BITS:
        return a16_codes(words, codebook)
    if codebook in Q_CODES or codebook in FQ_CODES:
        return q_codes(words, codebook)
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
            if codebook == "fitq_q4k6":
                r = 3 * (c + ((b >> 4) & 0x0F0F0F0F)) + 4 * f
            else:
                r = 4 * c + 3 * f
        for v in range(4):
            q[:, 4 * t + v] = (r >> (8 * v)) & 255
    return q


def a16_codes(words, codebook):
    """GPTQModel layout sections 3.3 and 3.7, in stream and byte order."""
    width = A16_BITS[codebook]
    step = {2.5: 10, 3.5: 6, 4.5: 10, 5: 8, 5.5: 6}[width]
    window = 24 if width in (3.5, 5.5) else 32
    coarse, fine = words[:, :2 * step], words[:, 2 * step:]
    stream = ((coarse[:, :, None] >> torch.arange(31, -1, -1)) & 1).flatten(1)
    end = (torch.arange(64) + 1) * step
    x = sum(stream[:, (end - b) % (64 * step)] << (b - 1) for b in range(1, window + 1))
    shifts = torch.arange(4) * 8
    a = ((x * torch.tensor(K0 * 16))[:, :, None] >> shifts) & 255
    q = (a & 15) + (a >> 4)
    if width != 3.5:
        q += ((x * torch.tensor(K1 * 16))[:, :, None] >> shifts) & 15
    f = (fine[:, :, None] >> shifts) & 255
    if width in (3.5, 4.5):
        for i in range(4):
            q[:, i::4] += 4 * ((f >> (2 * i)) & 3)
    if width == 5.5:
        q *= 3
        q[:, 0::2] += 4 * (f & 15)
        q[:, 1::2] += 4 * (f >> 4)
    if width == 5:
        q *= 4
        for i in range(6):
            q[:, i::8] += 7 * ((f[:, i // 2::3] >> (3 * (i % 2))) & 7)
        q[:, 6::8] += 7 * ((f[:, 0::3] >> 6) | ((f[:, 1::3] >> 4) & 4))
        q[:, 7::8] += 7 * ((f[:, 1::3] >> 7) | ((f[:, 2::3] >> 5) & 6))
    return q.flatten(1)


def q_codes(words, codebook):
    """Q codes (FORMAT.md section 2): the coarse stream is read bit by bit, as for t4 / t6; K = 3 tiles
    interleave it with the fine words as ``C[2g], F[g], C[2g+1]``."""
    _, q3, delta = (Q_CODES | FQ_CODES)[codebook]
    tiles = words.shape[0]
    if BITS[codebook] == 2:
        coarse, fine = words, None
    elif codebook == "fitq_fq3":
        coarse, fine = words[:, :16], words[:, 16:]
    else:
        coarse = torch.stack((words[:, 0::3], words[:, 2::3]), dim=2).reshape(tiles, 16)
        fine = words[:, 1::3]
    stream = ((coarse[:, :, None] >> torch.arange(31, -1, -1)) & 1).reshape(tiles, 512)
    q = torch.empty((tiles, 256), dtype=torch.int64)
    for t in range(64):
        x = torch.zeros(tiles, dtype=torch.int64)
        for bit in range(32):
            x = (x << 1) | stream[:, (8 * (t + 1) - 32 + bit) % 512]
        a = (x * K0[t & 3]) & M32
        r = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        if q3:
            r = r + (((x * K1[t & 3]) & M32) & 0x0F0F0F0F)
        if fine is not None:
            r = r + delta * ((fine[:, t >> 3] >> (t & 7)) & 0x01010101)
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


def q4k6_golden() -> dict:
    """The quantizer's 64 golden fitq_q4k6 tiles (``data/mc_fitq_q4k6_golden_decode.json``): the header fields
    and the raw ``trellis_i16``, ``q_u8``, ``srow_f16`` and ``rotated_f32`` bytes. Tile 1 is all zeros (every
    code 0) and tile 3 holds the largest code, 240."""
    import base64
    import json
    from pathlib import Path

    golden = json.loads((Path(__file__).parent / "data" / "mc_fitq_q4k6_golden_decode.json").read_text())
    raw = {key[:-4]: base64.b64decode(value) for key, value in golden["decode"].items() if key.endswith("_b64")}
    return {key: golden[key] for key in ("code", "marker", "centre", "unit_f32_hex")} | raw


def engine_fragments(data, codebook):
    """The exact integers the kernels feed the MMA: ``2q - 2*centre`` (plain8 and SyAv: ``q - 128``;
    fitq_q4k6: ``q - 120``).

    The SyAv centre 32347/256 is not a half-integer, so SyAv fragments are ``q - 128`` and the kernels add
    :func:`engine_zero_point` times each activation row's sum (see the routed-expert kernel contract)."""
    q = decode_codes(data, codebook)
    if codebook == "fitq_q4k6":
        return q - 120
    return q - 128 if codebook == "fitq_plain8" or codebook in SYAV_KS else 2 * q - int(2 * CENTRE[codebook])


def engine_zero_point(codebook):
    """The per-row zero point weight ``128 - centre`` of the SyAv fragments (``421/256``, exact in FP16);
    ``None`` for codes whose fragments carry their centre."""
    return 128.0 - SYAV_CENTRE if codebook in SYAV_KS else None


def engine_scale(srow, codebook):
    """FP32 factor the kernels apply per output feature: ``fp32(srow) * unit / 2`` (plain8: ``fp32(srow)``,
    SyAv and fitq_q4k6: ``fp32(srow) * unit``)."""
    s = srow.to(torch.float32)
    if codebook == "fitq_plain8":
        return s
    if codebook in SYAV_KS or codebook == "fitq_q4k6":
        return s * _f32(UNIT_BITS[codebook])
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
