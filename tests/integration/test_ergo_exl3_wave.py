"""Decode wave shape contracts and native rank/checked reply bit equality."""

import pytest
import torch

pytest.importorskip("cutlass")
from b12x.integration.cuteafd.ergo_exl3_wave import _tiles, compile_ergo_exl3_wave_aot


@pytest.mark.parametrize("override", [
    dict(width=0), dict(width=639), dict(width=4224), dict(bits=5),
    dict(experts=64), dict(max_rows=0), dict(max_rows=65), dict(format="i6"),
])
def test_wave_rejects_unsupported_geometry(override):
    with pytest.raises(ValueError):
        compile_ergo_exl3_wave_aot(**override)


@pytest.mark.parametrize("experts", [128, 256])
def test_wave_compact_tile_bound(experts):
    # The adversarial case spends a single row per active expert before
    # adding 16 routes for each additional M16 tile.
    for rows in range(1, 65):
        pairs = rows * 8
        assert _tiles(pairs, experts) == max(
            active + (pairs - active) // 16 for active in range(1, min(experts, pairs) + 1)
        )


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
                    reason="requires SM12x")
@pytest.mark.parametrize("bits,fmt", [(4, "bf16"), (4, "nvfp4r"), (6, "i8"), (8, "fp8")])
def test_wave_frozen_prefix_and_wire(bits, fmt):
    from benchmarks.bench_ergo_exl3_wave import Case

    case = Case(768, bits, 8, high=bits == 4 and fmt == "bf16")
    case.bind(fmt)
    case.qualify()
