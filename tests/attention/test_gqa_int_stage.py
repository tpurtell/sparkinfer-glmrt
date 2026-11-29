"""CPU check of the K3 staging indices and metadata extraction against K1 records."""
import inspect
import struct
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared import gqa_int_cache as stage
from b12x.attention._shared.kv_int_quant import (
    gqa_record_layout, pack_gqa_record_torch, unpack_gqa_record_torch,
)


@pytest.mark.parametrize("k_dim,v_dim", [(64, 64), (128, 128), (192, 128), (256, 256), (192, 0), (128, 0)])
@pytest.mark.parametrize("fmt", ["i8", "i8:i4", "i4"])
def test_staged_group_bytes_match_k1(monkeypatch, k_dim, v_dim, fmt):
    # Evaluate the production index/loop bodies on host integers. Replace only
    # the DSL primitives (copies, shared loads/stores, and K1 arithmetic).
    k_fmt, _, v_fmt = fmt.partition(":")
    layout = gqa_record_layout(3, k_dim, v_dim, k_fmt, v_fmt or k_fmt)
    rows, threads = 16, 64
    rng = torch.Generator().manual_seed(44)

    def inputs(dim):
        src = torch.randn(rows, 3, dim, generator=rng)
        src[0] *= 1e-4
        src[1] += 1.5
        return src.bfloat16()

    records = pack_gqa_record_torch(inputs(k_dim), inputs(v_dim) if v_dim else None, layout)
    expected_planes = unpack_gqa_record_torch(records, layout)
    cache_base = 16
    cache = SimpleNamespace(toint=lambda: cache_base)
    source = bytes(cache_base) + records.numpy().tobytes()
    for name in ("Int32", "Int64", "Uint32"):
        monkeypatch.setattr(stage, name, int)
    monkeypatch.setattr(stage, "cutlass", SimpleNamespace(
        range_constexpr=range, range=lambda n, unroll: range(n),
        select_=lambda valid, yes, no: yes if valid else no,
    ))
    monkeypatch.setattr(stage, "cute", SimpleNamespace(arch=SimpleNamespace(sync_warp=lambda: None, sync_threads=lambda: None)))
    monkeypatch.setattr(stage, "const_expr", bool)
    monkeypatch.setattr(stage, "_meta_offsets", inspect.unwrap(stage._meta_offsets))
    monkeypatch.setattr(stage, "stage_int_group", inspect.unwrap(stage.stage_int_group))

    def unpack_words(codes, scale, zp):
        values = ((torch.tensor(codes, dtype=torch.float32) - zp) * scale).bfloat16()
        return struct.unpack("<4I", values.view(torch.uint8).numpy().tobytes())

    def unpack_bytes(lo, hi, scale, zp):
        return unpack_words(list(struct.pack("<2I", lo, hi)), scale, zp)

    def unpack_nibbles(word, scale, zp):
        return unpack_words([(word >> (4 * i)) & 15 for i in range(8)], scale, zp)

    monkeypatch.setattr(stage, "u8x8_asym_to_bf16x2x4", unpack_bytes)
    monkeypatch.setattr(stage, "u4x8_asym_to_bf16x2x4", unpack_nibbles)
    def fp16_scale(bits):
        return struct.unpack("<e", struct.pack("<H", bits & 65535))[0]

    monkeypatch.setattr(stage, "cvt_f16_bits_to_f32", fp16_scale)

    for is_k, expected in zip((True, False), expected_planes):
        if expected is None:
            continue
        dim = expected.shape[-1]

        def addr(tile, row, col):
            return (row * dim // 8 + ((col // 8) ^ (row % 8))) * 16

        monkeypatch.setattr(stage, "_tile_addr", addr)
        for head in range(layout.kv_heads):
            shared = bytearray(rows * dim * 2)

            def copy(dst, src, size, count):
                assert dst % size == src % size == 0
                assert count in (0, size) and src + count <= len(source)
                shared[dst:dst + size] = source[src:src + count] + bytes(size - count)

            monkeypatch.setattr(stage, "_copy_zfill", copy)
            # Selected forward supplies relative byte offsets. MiMo, Muse and
            # Inkling supply absolute addresses. Vary the address mode by head.
            relative = head % 2 == 0
            bases = {(1, row): (rows - 1 - row) * layout.record_bytes + (0 if relative else cache_base)
                     for row in range(rows)}
            bases[1, 0] = -1
            for thread in range(threads):
                inspect.unwrap(stage.stage_int_plane)(
                    shared, bases, 1, cache, head, thread, rows, threads, layout, is_k, relative,
                )

            def store(dst, *words):
                struct.pack_into("<4I", shared, dst, *words)

            monkeypatch.setattr(stage, "st_shared_v4_u32", store)
            for warp in range(0, threads, 32):
                # A warp reads its own packed words before the in-place stores.
                raw = bytes(shared)
                monkeypatch.setattr(stage, "ld_shared_v2_u32", lambda at: struct.unpack_from("<2I", raw, at))
                monkeypatch.setattr(stage, "ld_shared_u32", lambda at: struct.unpack_from("<I", raw, at)[0])
                for thread in range(warp, warp + 32):
                    inspect.unwrap(stage.widen_int_plane)(shared, head, thread, rows, threads, layout, is_k)

            logical = bytearray()
            for row in range(rows):
                for col in range(0, dim, 8):
                    at = addr(shared, row, col)
                    logical.extend(shared[at:at + 16])
            actual = torch.frombuffer(logical, dtype=torch.bfloat16).reshape(rows, dim)
            want = expected.flip(0)[:, head].clone()
            want[0].zero_()
            assert torch.isfinite(actual).all() and actual.count_nonzero()
            assert torch.equal(actual.view(torch.int16), want.view(torch.int16))
