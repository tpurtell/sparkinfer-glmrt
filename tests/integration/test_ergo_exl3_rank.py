"""Geometry/packed-byte checks on a real #192 layer-1/expert-121 diagnostic."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from b12x.integration.cuteafd import ergo_exl3_rank as rank


@pytest.fixture(scope="module")
def source():
    root = os.environ.get("ERGO_EXL3_REAL_FIXTURE")
    if not root:
        pytest.skip("provide the #192 diagnostic packed up/down projection pair")
    paths = [Path(root) / f"{p}_proj.safetensors" for p in ("up", "down")]
    expected = ("e40e639504170c7b053d9d410141293942cc4863e4801b45bcf9b8713b9cc36c",
                "913abddd6ca6d71f740af1d976923bee250d8ee36930222f0c1b66e7535d1574")
    result = {}
    for name, path, digest, k, n in zip(("up", "down"), paths, expected,
                (8192, 4096), (4096, 8192)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        tensors = load_file(path)
        prefix = f"layers.1.feed_forward.experts.121.{name}_proj."
        assert set(tensors) == {prefix + s for s in ("trellis", "suh", "svh", "mul1")}
        t = {key.removeprefix(prefix): value for key, value in tensors.items()}
        assert t["trellis"].shape == (k//16, n//16, 64)
        assert t["trellis"].dtype == np.int16
        assert t["suh"].shape == (k,) and t["svh"].shape == (n,)
        assert t["suh"].dtype == t["svh"].dtype == np.float16
        assert int(t["mul1"]) & 0xFFFFFFFF == rank.MUL1
        result[name] = t
    return result


@pytest.mark.parametrize("world,widths", [(1,(4096,)), (2,(2048,)*2), (4,(1024,)*4),
    (6,(768,768,640,640,640,640)), (8,(512,)*8)])
def test_exact_packed_units(source, world, widths):
    # Exact-even worlds are contiguous. TP6 ownership rotates by expert and
    # layer as RankUnits::Rotated in cuteafd-core/tp_units.rs.
    up, down = (source[name]["trellis"] for name in ("up","down"))
    covered = set()
    for r in range(world):
        if world == 6:
            units = tuple(u for u in range(32) if (32*121 + u + 1) % world == r)
            width = len(units)*128
        else:
            width = widths[r]
            units = tuple(range(r*width//128, (r+1)*width//128))
        g = rank.RankGeometry(width)
        assert len(units) == g.units
        assert not covered.intersection(units)
        covered.update(units)
        spans = rank.packed_unit_spans(units)
        for name, array in (("up",up),("down",down)):
            raw = memoryview(array).cast("B")
            packed = b"".join(raw[start:start+size] for start,size in spans[name])
            assert len(packed) == g.payload_bytes
            # Independent native tensor-axis layout: [K16,N16,64] ->
            # up[N128,K16,N16-in-unit,64] / down[K128,N128,K16,N16,64].
            if name == "up":
                expected = array.reshape(512,32,8,64).transpose(1,0,2,3)[list(units)]
            else:
                expected = array.reshape(32,8,64,8,64).transpose(0,2,1,3,4)[list(units)]
            assert packed == expected.tobytes()
            # Actual unit payload decodes to the independently gathered tile
            # reference (not an invented dense or random weight fixture).
            from tests._reference.native_trellis import Reference
            ref = Reference("mul1")
            unit = ref.decode_unit(packed[:g.unit_bytes],4,name,8192)
            u = units[0]
            if name == "up":
                tiles = array[:,u*8:(u+1)*8,:]
                direct = ref.decode_tiles(tiles.tobytes(),4).reshape(512,8,16,16).transpose(0,2,1,3).reshape(8192,128)
            else:
                tiles = array[u*8:(u+1)*8,:,:]
                direct = ref.decode_tiles(tiles.tobytes(),4).reshape(8,512,16,16).transpose(0,2,1,3).reshape(128,8192)
            np.testing.assert_array_equal(unit, direct)
        for name, proj, scale in (("up_svh","up","svh"), ("down_suh","down","suh")):
            raw = memoryview(source[proj][scale]).cast("B")
            actual = b"".join(raw[start:start+size] for start,size in spans[name])
            expected = source[proj][scale].reshape(32,128)[list(units)].tobytes()
            assert actual == expected
    assert covered == set(range(32))
    if world == 6:
        assert sorted(sum((32*121 + u + 1) % world == r for u in range(32))*128
                      for r in range(world)) == sorted(widths)


def test_rejects_non_native_width_and_invalid_units():
    for w in (0, 639, 641, 896, 4095, 4097):
        with pytest.raises(ValueError):
            rank.RankGeometry(w)
    for units in ((0,1,2,3,32), (0,1,2,3,3), (4,3,2,1,0), (0,1,2)):
        with pytest.raises(ValueError):
            rank.packed_unit_spans(units)
