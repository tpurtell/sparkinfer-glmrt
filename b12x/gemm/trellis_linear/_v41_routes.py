"""Launch lists of the V4.1 MUL1 core on SM120: which program runs at which row count, and where its scratch lies.

The host picks the launches by ``rows`` before a launch or a graph capture. Every launch list fits one scratch
buffer of the owner's capacity (:func:`wo_a_scratch_bytes`, :func:`dense_scratch_bytes`); operands that are live
together never overlap. :func:`counter_words` int32 counters are zeroed once, live outside that buffer, and are
zero again after every list. Pure Python: the export and the engine's port are checked against these functions.

Routes of ``wo_a`` (eight 4096x1024 slices, BF16):

- 1 to 128 rows: the fused decode program.
- from 2048 rows, as long as the 256-row tiles of one slice fit one wave (5888 rows at 188 SMs): unpacked
  weights, two slices per launch or one.
- everything else: the prefill GEMM in chunks of 768 rows.

Plain projections take the unpacked weights from ``unpacked_min_rows`` (default 1024, V4.1) on where that fills
enough SMs, else the prefill GEMM. The cross-family cores (Qwen4 MoE, GLM 5.3 Flash) pass 4096: below that the packed
GEMM is as fast or faster on their shapes (CuteAFD #1025, job #28891).

INT8 activations have their own lists (``*_a8``): one quantizing input program and one GEMM at every row count.
"""
from __future__ import annotations

from typing import NamedTuple

DECODE_ROWS = 128
WO_A_CHUNK_ROWS = 768
WO_A_A8_CHUNK_ROWS = 1024
WO_A_UNPACKED_MIN_ROWS = 2048
UNPACKED_MIN_ROWS = 1024
UNPACKED_MIN_FILL = 0.6  # of the SMs, per launch
UNPACKED_BAND_BYTES = 64 << 20  # unpacked weights of one launch, to stay inside L2 with the input
SCRATCH_ALIGN = 256
SLICES, SLICE_K, SLICE_N = 8, 4096, 1024
TILE_ROWS = (256, 128)  # by tile mode (0: 256x128_sk, 1: 128x128_sk)


class Launch(NamedTuple):
    """``scratch`` maps the program's scratch operands to (byte offset, bytes). ``slice`` names the ``wo_a``
    slice whose payload the program reads by itself."""

    program: str
    scalars: tuple[int, ...]
    scratch: dict[str, tuple[int, int]]
    counter: bool = False
    slice: int | None = None


def counter_words(sms: int) -> int:
    """Int32 counters one owner keeps for all its launches."""
    return max(DECODE_ROWS, sms)


def _align(nbytes: int) -> int:
    return -(-nbytes // SCRATCH_ALIGN) * SCRATCH_ALIGN


def _pack(**nbytes: int) -> dict[str, tuple[int, int]]:
    out, at = {}, 0
    for name, size in nbytes.items():
        out[name] = (at, size)
        at += _align(size)
    return out


def _tiles(rows: int, tile: int) -> int:
    return -(-rows // tile)


def _partial_bytes(k: int, n128: int, rows: int, tile: int, sms: int) -> int:
    """Split-K slots the prefill GEMM writes: two per CTA that works on the split last wave. Mirrors its launch."""
    num_kb, total = k // 128, _tiles(rows, tile) * n128
    waves, tail = divmod(total, sms)
    split = 0
    if tail and num_kb >= 2:
        if waves == 0:
            split = total if 4 * tail < 3 * sms else 0
        elif (num_kb >= 32 and waves <= 4 and 4 * tail < 3 * sms) or (num_kb >= 24 and 2 * tail < sms):
            split = tail
    return 2 * min(sms, split * min(num_kb, 6)) * tile * 128 * 4


def _swizzle(n128: int, m_tiles: int, sms: int) -> int:
    if n128 <= 12:
        return -max(1, min(4, n128))
    return -max(4, min(16, sms // m_tiles))


def _prefill_tiles(k: int, n128: int, rows: int, sms: int, wo_a: bool) -> tuple[int, int, int]:
    """(tile mode, swizzle, split-K bytes) of the 16-bit prefill GEMM (0: 256 rows, 1: 128)."""
    m256, m128 = _tiles(rows, 256), _tiles(rows, 128)
    partial = _partial_bytes(k, n128, rows, 256, sms)
    if (
        rows >= 256
        and 5 * (256 * m256 - rows) <= rows
        and m256 * n128 >= sms
        and (k >= 2304 or wo_a or m256 * n128 >= 4 * sms)
        # Never more split-K scratch than tiles of 128 rows can take.
        and partial <= 2 * sms * 128 * 128 * 4
    ):
        return 0, -8 if wo_a else _swizzle(n128, m256, sms), partial
    return 1, -8 if wo_a else _swizzle(n128, m128, sms), _partial_bytes(k, n128, rows, 128, sms)


def _wo_a_unpacked_slices(rows: int, sms: int) -> int:
    """Slices per launch on unpacked weights: two if their tiles fit one wave, else one; 0: other route."""
    if rows < WO_A_UNPACKED_MIN_ROWS:
        return 0
    return next((s for s in (2, 1) if s * SLICES * _tiles(rows, 256) <= sms), 0)


def wo_a_launches(bits: int, rows: int, sms: int) -> list[Launch]:
    """``attn.wo_a`` with the inverse RoPE in front, 16-bit activations."""
    limit = 4 * sms
    if rows <= DECODE_ROWS:
        program = f"v41_wo_a_decode_k{bits}_s8"
        if rows <= 16:
            scratch = {"rot": (0, 0), "partial": (0, 64 * 8 * rows * 128 * 4)}
        else:
            scratch = _pack(rot=SLICES * rows * SLICE_K * 2, partial=_tiles(rows, 64) * 64 * 4 * 64 * 128 * 4)
        return [Launch(program, (rows, limit), scratch, counter=True)]
    out = []
    slices = _wo_a_unpacked_slices(rows, sms)
    if slices:
        a, w, svh = _pack(a=slices * _tiles(rows, 256) * 640 * SLICE_K, w=slices * 8 * 320 * SLICE_K,
                          svh=SLICES * SLICE_N * 2).values()
        for first in range(0, SLICES, slices):
            out.append(Launch("v41_wo_a_staged_ingress", (rows, first, slices, slices, limit),
                              {"a": a, "svh_cat": svh}))
            out.extend(Launch(f"v41_mul1_unpack_k{bits}_s1", (SLICE_K, SLICE_N, 0, 8, 8 * j, limit),
                              {"w": w}, slice=first + j) for j in range(slices))
            out.append(Launch("v41_prefill_unpacked_bf16",
                              (rows, SLICE_K, 8 * first, 8 * slices, 0, 8, slices, SLICES * SLICE_N, limit),
                              {"a": a, "w": w, "svh": svh}))
        return out
    for offset in range(0, rows, WO_A_CHUNK_ROWS):
        chunk = min(WO_A_CHUNK_ROWS, rows - offset)
        mode, swizzle, partial = _prefill_tiles(SLICE_K, SLICES * SLICE_N // 128, chunk, sms, True)
        scratch = _pack(rot=SLICES * chunk * SLICE_K * 2, partial=partial)
        out.append(Launch("v41_wo_a_ingress_bf16", (offset, chunk, limit), {"rot": scratch["rot"]}))
        out.append(Launch(f"v41_prefill_a16_k{bits}_wo_a",
                          (chunk, SLICE_K, SLICES * SLICE_N, offset, sms, limit, mode, swizzle), scratch, counter=True))
    return out


def _unpacked_bands(k: int, n: int, rows: int, sms: int) -> list[tuple[int, int]]:
    """(first block, blocks) per launch: equal bands, each at most one wave of tiles and the weight budget."""
    blocks = n // 128
    most = max(1, min(sms // _tiles(rows, 256), UNPACKED_BAND_BYTES // (320 * k)))
    count = _tiles(blocks, _tiles(blocks, most))
    return [(first, min(count, blocks - first)) for first in range(0, blocks, count)]


def dense_launches(
    k: int,
    n: int,
    bits: int,
    side: int,
    rows: int,
    sms: int,
    out_f32: bool = False,
    out_raw_f32: bool = False,
    unpacked_min_rows: int = UNPACKED_MIN_ROWS,
) -> list[Launch]:
    """One plain MUL1 projection with its input and output transforms, 16-bit activations.

    With ``out_raw_f32=True`` (TP2 ``side=2`` pre-egress), output H128 and ``svh`` are skipped and raw
    FP32 accumulators are written for post-reduce ``trellis_output``.
    """
    limit = 4 * sms
    dtype = "raw_f32" if out_raw_f32 else ("f32" if out_f32 else "bf16")
    if rows >= unpacked_min_rows:
        bands = _unpacked_bands(k, n, rows, sms)
        if (n // 128) * _tiles(rows, 256) >= UNPACKED_MIN_FILL * sms * len(bands):
            scratch = _pack(a=_tiles(rows, 256) * 640 * k, w=bands[0][1] * 320 * k)
            out = [Launch("v41_staged_ingress", (rows, k, limit), {"a": scratch["a"]})]
            for first, count in bands:
                out.append(Launch(f"v41_mul1_unpack_k{bits}_s{side}", (k, n, first, count, 0, limit),
                                  {"w": scratch["w"]}))
                out.append(Launch(f"v41_prefill_unpacked_{dtype}",
                                  (rows, k, first, count, first, n // 128, 1, n, limit), scratch))
            return out
    mode, swizzle, partial = _prefill_tiles(k, n // 128, rows, sms, False)
    scratch = _pack(rot=rows * k * 2, partial=partial)
    return [Launch("v41_h128_ingress_bf16", (rows, k, limit), {"rot": scratch["rot"]}),
            Launch(f"v41_prefill_a16_k{bits}_s{side}_{dtype}", (rows, k, n, 0, sms, limit, mode, swizzle), scratch,
                   counter=True)]


def _prefill_tiles_a8(k: int, n128: int, rows: int, bits: int, sms: int, wo_a: bool) -> tuple[int, int, int]:
    """(tile mode, swizzle, split-K bytes) of the INT8 prefill GEMM; its tile mode 0 has 192 rows."""
    if rows < 128:
        return 2, 4, 0
    m192, m128 = _tiles(rows, 192), _tiles(rows, 128)
    wide = (
        not wo_a
        and bits >= 5
        and rows >= 192
        and 100 * (192 * m192 - rows) <= 8 * rows
        and m192 * n128 >= 2 * sms
        and (k >= 4096 or m192 * n128 >= 4 * sms)
    )
    mode, m_tiles, tile = (0, m192, 192) if wide else (1, m128, 128)
    return mode, -8 if wo_a else _swizzle(n128, m_tiles, sms), _partial_bytes(k, n128, rows, tile, sms)


def wo_a_launches_a8(bits: int, rows: int, sms: int) -> list[Launch]:
    """``attn.wo_a`` with the inverse RoPE in front, INT8 activations."""
    limit, out = 4 * sms, []
    for offset in range(0, rows, WO_A_A8_CHUNK_ROWS):
        chunk = min(WO_A_A8_CHUNK_ROWS, rows - offset)
        mode, swizzle, partial = _prefill_tiles_a8(SLICE_K, SLICES * SLICE_N // 128, chunk, bits, sms, True)
        scratch = _pack(aq=SLICES * chunk * SLICE_K, asc=SLICES * chunk * SLICE_K // 128 * 4, partial=partial)
        out.append(Launch("v41_wo_a_quant_a8", (offset, chunk, limit),
                          {name: scratch[name] for name in ("aq", "asc")}))
        out.append(Launch(f"v41_prefill_a8_k{bits}_wo_a",
                          (chunk, SLICE_K, SLICES * SLICE_N, offset, sms, limit, mode, swizzle), scratch, counter=True))
    return out


def dense_launches_a8(
    k: int,
    n: int,
    bits: int,
    side: int,
    rows: int,
    sms: int,
    out_f32: bool = False,
    out_raw_f32: bool = False,
) -> list[Launch]:
    """One plain MUL1 projection with its input and output transforms, INT8 activations.

    With ``out_raw_f32=True`` (TP2 ``side=2`` pre-egress), output H128 and ``svh`` are skipped and raw
    FP32 accumulators are written for post-reduce ``trellis_output``.
    """
    limit = 4 * sms
    dtype = "raw_f32" if out_raw_f32 else ("f32" if out_f32 else "bf16")
    mode, swizzle, partial = _prefill_tiles_a8(k, n // 128, rows, bits, sms, False)
    scratch = _pack(aq=rows * k, asc=rows * k // 128 * 4, partial=partial)
    return [Launch("v41_h128_quant_a8", (rows, k, limit), {name: scratch[name] for name in ("aq", "asc")}),
            Launch(f"v41_prefill_a8_k{bits}_s{side}_{dtype}", (rows, k, n, 0, sms, limit, mode, swizzle), scratch,
                   counter=True)]


def launch_scratch_bytes(launches: list[Launch]) -> int:
    return max(_align(at + size) for launch in launches for at, size in launch.scratch.values())


def wo_a_scratch_bytes(bits: int, capacity: int, sms: int) -> int:
    """Scratch that serves every row count from 1 to ``capacity``."""
    return max(launch_scratch_bytes(wo_a_launches(bits, rows, sms)) for rows in range(1, capacity + 1))


def dense_scratch_bytes(k: int, n: int, bits: int, side: int, first: int, capacity: int, sms: int,
                        unpacked_min_rows: int = UNPACKED_MIN_ROWS) -> int:
    """Scratch that serves every row count from ``first`` to ``capacity``."""
    return max(launch_scratch_bytes(dense_launches(k, n, bits, side, rows, sms, unpacked_min_rows=unpacked_min_rows))
               for rows in range(first, capacity + 1))


def dense_scratch_bytes_a8(k: int, n: int, bits: int, side: int, first: int, capacity: int, sms: int) -> int:
    """Scratch that serves every row count from ``first`` to ``capacity`` for INT8 dense prefill."""
    return max(launch_scratch_bytes(dense_launches_a8(k, n, bits, side, rows, sms)) for rows in range(first, capacity + 1))
