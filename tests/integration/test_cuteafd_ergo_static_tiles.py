"""Ergo's static BF16 core projections with ``ERGO_STATIC_TILES`` row tiles.

Every entry retiles the same uncompensated K16 MMA accumulation as ``prefill_config``, so the
tiled program's outputs are byte-identical to the untiled one at every row count: each band's
first and last rows, several row tiles, and the ``prefill_config`` route past the table. The
Ergo exporter (``*_static`` programs) and its ``_live`` twins take these tiles; nothing else does.
"""

from __future__ import annotations

import pytest
import torch

from ..conftest import require_b12x

ROWS = (1, 2, 5, 16, 17, 33, 64, 65)
OUTPUT = {(256, 8192): torch.float32}


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _program(n: int, k: int, tiles: tuple):
    import cutlass
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    dtype = OUTPUT.get((n, k), torch.bfloat16)
    launch = TmaBf16Projection(n, k, out_dtype=cutlass.Float32 if dtype == torch.float32 else cutlass.BFloat16,
                               tiles_by_rows=tiles)
    return compile_program(launch, name="test_ergo_static_tiles", operands=(
        Operand("x", torch.bfloat16, f"[rows,{k}]"), Operand("w", torch.bfloat16, f"[{n},{k}]"),
        Operand("out", dtype, f"[rows,{n}]", "out")), scalars=(Scalar("rows"),), key=(str(dtype),) + launch.key())


def test_table_covers_only_ergo_shapes_with_valid_entries():
    from b12x.gemm.bf16_gemv._skinny import ERGO_STATIC_TILES, RowTiledBf16Projection, ergo_static_tiles

    assert set(ERGO_STATIC_TILES) == {(256, 8192), (8192, 8192), (10240, 8192)}
    for (n, k), tiles in ERGO_STATIC_TILES.items():
        assert ergo_static_tiles(n, k) == tiles
        assert max(entry[0] for entry in tiles) == 64, "prefill rows keep prefill_config"
        RowTiledBf16Projection(n, k, tiles)  # shape, order and shared-memory checks
    assert ergo_static_tiles(262144, 8192) == ()


@pytest.mark.parametrize("shape", [(256, 8192), (8192, 8192), (10240, 8192)])
def test_tiles_match_prefill_config_bits(shape):
    from b12x.gemm.bf16_gemv._skinny import ergo_static_tiles

    n, k = shape
    tiled, default = _program(n, k, ergo_static_tiles(n, k)), _program(n, k, ())
    gen = torch.Generator(device="cuda").manual_seed(n)
    w = (torch.randn((n, k), generator=gen, device="cuda") / 16).bfloat16()
    x = torch.randn((max(ROWS), k), generator=gen, device="cuda").bfloat16()
    dtype = OUTPUT.get(shape, torch.bfloat16)
    view = torch.int32 if dtype == torch.float32 else torch.int16
    for rows in ROWS:
        want = torch.full((rows, n), float("nan"), dtype=dtype, device="cuda")
        got = torch.full_like(want, float("nan"))
        default.launch(x[:rows], w, want, scalars=(rows,))
        tiled.launch(x[:rows], w, got, scalars=(rows,))
        torch.cuda.synchronize()
        assert not torch.isnan(want).any()
        assert torch.equal(want.view(view), got.view(view)), rows
