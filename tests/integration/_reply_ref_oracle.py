"""CPU oracle of the reply-wire reference transform (RFC #573) and the i6 record.

A line-for-line port of CuteAFD's landed CPU reference (``cuteafd_core::reply_ref`` and
``cuteafd_core::i6_row``), in NumPy F32 arithmetic with one exactly rounded FMA. The
fp8, row-scaled NVFP4 and i8 records reuse the transform-off codecs of
``test_cuteafd_tp_replies`` (``_encode``/``_decode``), which the writers already match.

``reply_ref_fixture.json`` pins this oracle to the Rust reference: SHA-256 digests of the
Rust tool's records, gains and rank sums for the splitmix64 rows of ``fixture_rows``.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

REF_FORMATS = ("fp8", "nvfp4r", "i8", "i6")
# Records that append a 16-byte trailer for the gain (the others carry it in their own).
APPENDS_TRAILER = ("fp8", "i8")
# Receivers that sum every rank's decoded values before any add-back.
RANKS_FIRST = ("i8",)
THREADS, WARP = 256, 32
I6_GROUP, I6_CODE_MAX = 32, 31


def plain_bytes(format: str, width: int) -> int:
    return {"fp8": width + width // 32, "nvfp4r": width // 2 + width // 16 + 16,
            "i8": width + width // 32 + width // 64,
            "i6": width * 6 // 8 + width // 32 + 16}[format]


def record_bytes(format: str, width: int, reference: bool) -> int:
    return plain_bytes(format, width) + (16 if reference and format in APPENDS_TRAILER else 0)


def gain_offset(format: str, width: int) -> int:
    plain = plain_bytes(format, width)
    return {"fp8": plain, "i8": plain, "nvfp4r": plain - 16 + 4, "i6": plain - 16 + 4}[format]


# -- BF16 and exact F32 arithmetic -------------------------------------------------------

def to_bf16(values: np.ndarray) -> np.ndarray:
    """F32 to BF16 bits, round to nearest even (finite values), as ``reply_ref::to_bf16``."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def fma_f32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``fma.rn.f32``: a * b + c rounded once (a * b has at most 48 bits: exact in F64)."""
    a, b, c = (np.asarray(v, dtype=np.float32).astype(np.float64) for v in (a, b, c))
    p = a * b
    s = p + c
    # TwoSum: s + e == p + c exactly.
    bp = s - c
    e = (p - bp) + (c - (s - bp))
    r = s.astype(np.float32)
    # F64 -> F32 is wrong only when s is an F32 midpoint and e breaks the tie.
    lo = np.nextafter(r, np.float32(-np.inf)).astype(np.float64)
    hi = np.nextafter(r, np.float32(np.inf)).astype(np.float64)
    rd = r.astype(np.float64)
    tie_low = (s == (rd + lo) / 2) & (e < 0)   # s sat on the midpoint below r and the truth is lower
    tie_high = (s == (rd + hi) / 2) & (e > 0)
    out = np.where(tie_low, lo.astype(np.float32), r)
    out = np.where(tie_high, hi.astype(np.float32), out)
    return np.where(e == 0, r, out).astype(np.float32)


def gain(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The canonical ``sum_i y_i q_i`` per row: thread t sums columns t + 256 i (rounded
    multiply, rounded add), a warp butterfly (shifts 1..16), then warps 0..7 from 0.0."""
    y = np.asarray(y, dtype=np.float32)
    width = y.shape[-1]
    qf = bf16(q)
    lanes = np.zeros(y.shape[:-1] + (THREADS,), dtype=np.float32)
    for i in range(width // THREADS):
        lanes = lanes + y[..., i * THREADS:(i + 1) * THREADS] * qf[..., i * THREADS:(i + 1) * THREADS]
    lanes = lanes.reshape(y.shape[:-1] + (THREADS // WARP, WARP))
    for shift in range(5):
        lanes = lanes + lanes[..., np.arange(WARP) ^ (1 << shift)]
    total = np.zeros(y.shape[:-1], dtype=np.float32)
    for warp in range(THREADS // WARP):
        total = total + lanes[..., warp, 0]
    return total.astype(np.float32)


def residual(y: np.ndarray, q: np.ndarray, g: np.ndarray) -> np.ndarray:
    return fma_f32(-np.asarray(g, dtype=np.float32)[..., None], bf16(q), y)


# -- the i6 record -----------------------------------------------------------------------

def _e5m3_table() -> np.ndarray:
    codes = np.arange(256)
    exponent, mantissa = codes >> 3, (codes & 7).astype(np.float64)
    value = np.where(exponent == 0, mantissa / 8 * 2.0 ** -14, (1 + mantissa / 8) * 2.0 ** (exponent - 15))
    return value.astype(np.float32)


E5M3 = _e5m3_table()


def i6_row_scale(amax: np.ndarray) -> np.ndarray:
    bits = np.asarray(amax, dtype=np.float32).view(np.uint32)
    exponent = np.clip((bits >> 23) & 255, 1, 253).astype(np.uint32)
    return np.where(bits == 0, np.uint32(0), exponent << 23).astype(np.uint32).view(np.float32)


def i6_group_scale(amax: np.ndarray, s_row: np.ndarray) -> np.ndarray:
    """``round_up_e5m3((amax / s_row) / 31)``, raised to code 1 (the 2^-17 floor)."""
    v = (np.asarray(amax, np.float32) / np.asarray(s_row, np.float32)) / np.float32(I6_CODE_MAX)
    code = np.minimum(np.searchsorted(E5M3, v, side="left"), 255)
    return np.maximum(code, 1).astype(np.uint8)


def i6_encode(rows: np.ndarray, gains: np.ndarray | None = None) -> np.ndarray:
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    lead, width = rows.shape[:-1], rows.shape[-1]
    flat = rows.reshape(-1, width)
    n = flat.shape[0]
    s_row = i6_row_scale(np.abs(flat).max(-1))
    groups = flat.reshape(n, width // I6_GROUP, I6_GROUP)
    zero = s_row == 0
    scale = i6_group_scale(np.abs(groups).max(-1), np.where(zero, np.float32(1), s_row)[:, None])
    scale = np.where(zero[:, None], np.uint8(0), scale)
    step = E5M3[scale] * s_row[:, None]                 # exact
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.rint(groups / step[..., None])           # F32 division, ties to even
    codes = np.clip(np.where(zero[:, None, None], 0, q), -I6_CODE_MAX, I6_CODE_MAX).astype(np.int64)
    fields = (codes.reshape(n, width // 4, 4) & 63).astype(np.uint32)
    word = fields[..., 0] | fields[..., 1] << 6 | fields[..., 2] << 12 | fields[..., 3] << 18
    packed = np.stack([word & 255, (word >> 8) & 255, (word >> 16) & 255], -1).astype(np.uint8).reshape(n, -1)
    trailer = np.zeros((n, 4), dtype=np.float32)
    trailer[:, 0] = s_row
    if gains is not None:
        trailer[:, 1] = np.asarray(gains, dtype=np.float32).reshape(-1)
    out = np.concatenate([packed, scale, trailer.view(np.uint8)], -1)
    return out.reshape(lead + (out.shape[-1],))


def i6_decode(records: np.ndarray, width: int) -> np.ndarray:
    records = np.ascontiguousarray(records, dtype=np.uint8)
    lead = records.shape[:-1]
    flat = records.reshape(-1, records.shape[-1])
    n = flat.shape[0]
    packed = flat[:, :width * 6 // 8].reshape(n, width // 4, 3).astype(np.uint32)
    word = packed[..., 0] | packed[..., 1] << 8 | packed[..., 2] << 16
    fields = np.stack([(word >> (6 * i)) & 63 for i in range(4)], -1).astype(np.int32)
    codes = np.where(fields & 32, fields - 64, fields).reshape(n, width // I6_GROUP, I6_GROUP)
    sigma = E5M3[flat[:, width * 6 // 8:width * 6 // 8 + width // 32]]
    s_row = np.ascontiguousarray(flat[:, width * 6 // 8 + width // 32:][:, :4]).view(np.float32)
    values = (codes.astype(np.float32) * sigma[..., None]) * s_row[:, :, None]
    return values.reshape(lead + (width,)).astype(np.float32)


# -- formats -------------------------------------------------------------------------------

def encode_plain(format: str, rows: np.ndarray) -> np.ndarray:
    """The transform-off record (``ReferenceFormat::encode``)."""
    if format == "i6":
        return i6_encode(rows)
    from .test_cuteafd_tp_replies import _encode
    return _encode(torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float32)), format).numpy()


def decode_plain(format: str, records: np.ndarray, width: int) -> np.ndarray:
    plain = plain_bytes(format, width)
    records = np.ascontiguousarray(records[..., :plain])
    if format == "i6":
        return i6_decode(records, width)
    if format == "nvfp4r":
        records = records.copy()
        records[..., plain - 12:] = 0   # the gain rides in the row-scale trailer's padding
    from .test_cuteafd_tp_replies import _decode
    return _decode(torch.from_numpy(records), format, width).numpy().astype(np.float32)


def send(format: str, y: np.ndarray, q: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Records of rows ``y`` against directions ``q`` (``None``: transform-off records), and
    the gains (zeros without ``q``)."""
    y = np.ascontiguousarray(y, dtype=np.float32)
    width = y.shape[-1]
    if q is None:
        return encode_plain(format, y), np.zeros(y.shape[:-1], dtype=np.float32)
    g = gain(y, q)
    rho = residual(y, q, g)
    if format == "i6":
        return i6_encode(rho, g), g
    record = encode_plain(format, rho)
    if format in APPENDS_TRAILER:
        record = np.concatenate([record, np.zeros(record.shape[:-1] + (16,), dtype=np.uint8)], -1)
    record = np.ascontiguousarray(record)
    at = gain_offset(format, width)
    record[..., at:at + 4] = np.ascontiguousarray(g[..., None]).view(np.uint8)
    return record, g


def read_gain(format: str, records: np.ndarray, width: int) -> np.ndarray:
    at = gain_offset(format, width)
    return np.ascontiguousarray(records[..., at:at + 4]).view(np.float32)[..., 0]


def combine_sum(format: str, records: np.ndarray, q: np.ndarray | None) -> np.ndarray:
    """The coordinator's F32 rank sum before the BF16 pack (``reply_ref::combine``):
    ``records`` [ranks, ..., bytes] and ``q`` [ranks, ..., width] or ``None``."""
    ranks = records.shape[0]
    width = q.shape[-1] if q is not None else None
    if width is None:
        raise ValueError("combine_sum needs q, or use combine_sum_off")
    decoded = [decode_plain(format, records[r], width) for r in range(ranks)]
    gains = [read_gain(format, records[r], width) for r in range(ranks)]
    s = np.zeros(decoded[0].shape, dtype=np.float32)
    for r in range(ranks):
        s = s + decoded[r]
        if format not in RANKS_FIRST:
            s = fma_f32(gains[r][..., None], bf16(q[r]), s)
    if format in RANKS_FIRST:
        for r in range(ranks):
            s = fma_f32(gains[r][..., None], bf16(q[r]), s)
    return s


def combine_sum_off(format: str, records: np.ndarray, width: int) -> np.ndarray:
    s = np.zeros(records.shape[1:-1] + (width,), dtype=np.float32)
    for r in range(records.shape[0]):
        s = s + decode_plain(format, records[r], width)
    return s


# -- splitmix64 fixture rows (bit-identical in Rust) ---------------------------------------

def splitmix64(index: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = np.asarray(index, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def fixture_rows(seed: int, rows: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Partials ``y`` [rows, width] and BF16 directions ``q``, the same bits on every host.

    ``y = 2^row_octave * (along_r * 2^7 * q + noise)``: noise is a 24-bit integer times
    2^(column_octave - 27) (octaves vary by 32-column group), ``along_r`` spreads over
    signs and magnitudes (0 included), row octaves span 2^-11..2^11, row 1 is all zero and
    row 2 has an all-zero 32-column group. Every operation is one F32 rounding in NumPy.
    """
    with np.errstate(over="ignore"):
        base = np.uint64(seed) << np.uint64(40)
    index = base + np.arange(rows * width * 2, dtype=np.uint64)
    bits = splitmix64(index).reshape(2, rows, width)
    noise_int = ((bits[0] >> np.uint64(40)).astype(np.int64) - (1 << 23)).astype(np.float32)
    col_octave = (np.arange(width) // 32 % 13) - 9
    row_octave = (np.arange(rows) * 7 % 23) - 11
    noise = noise_int * np.exp2(col_octave - 27).astype(np.float32)[None, :]
    q_raw = ((bits[1] >> np.uint64(48)).astype(np.int64) - (1 << 15)).astype(np.float32) * np.float32(2.0 ** -22)
    q = to_bf16(q_raw)
    along = np.array([(r % 9 - 4) * 2.0 ** (r % 5 - 2) for r in range(rows)], dtype=np.float32)
    signal = (along[:, None] * np.float32(128.0)) * bf16(q)
    y = ((signal + noise) * np.exp2(row_octave).astype(np.float32)[:, None]).astype(np.float32)
    if rows > 2:
        y[1] = 0.0
        y[2, 64:96] = 0.0
    return y, q


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
