"""Routes of the V4.1 / cross-family MUL1 core on SM120: launch lists, scratch layout, and GPU FP64 oracles."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]

SMS = (170, 188)
# (K, N, bits, side) of every plain V4.1 projection.
DENSE = (
    (5120, 129280, 6, 1), (5120, 64640, 6, 1), (1280, 4096, 6, 1), (5120, 1280, 5, 1), (5120, 512, 5, 1),
    (1280, 32768, 5, 1), (8192, 5120, 5, 1), (5120, 2304, 5, 1), (5120, 1152, 5, 1), (2304, 5120, 5, 1),
    (1152, 5120, 5, 2), (15360, 5120, 4, 1), (15360, 5120, 3, 1),
)
# Representative cross-family dense MUL1 projections from AUDIT_MATRIX.md (#912):
# (K, N, bits, side, out_f32, out_raw_f32)
CROSS_FAMILY_DENSE = (
    # qwen4_moe (K6 side=1)
    (2048, 248320, 6, 1, True, False),
    (2048, 8192, 6, 1, False, False),
    (512, 2048, 6, 1, False, False),
    # hy4_flash / ernie55_flash / glm5_flash / hy4 (K6 side=2 raw_f32 + hy4 K8 lm_head)
    (3072, 3072, 6, 2, False, True),
    (4096, 4096, 6, 2, False, True),
    (6144, 6144, 6, 2, False, True),
    (6144, 120832, 8, 1, True, False),
    # ergo (K6 & K8 side=2 raw_f32 + K8 lm_head)
    (4096, 8192, 6, 2, False, True),
    (4096, 8192, 8, 2, False, True),
    (8192, 262144, 8, 1, True, False),
)
# Both sides of every edge between two wo_a routes at 188 SMs, and a full chunk of the prefill GEMM.
EDGE_ROWS = (1, 16, 17, 64, 65, 128, 129, 768, 1023, 1024, 2047, 2048, 2816, 2817, 5888, 5889)


def _split_slots(num_kb, n128, rows, tile, sms):
    """(slots written, counters used) by the prefill GEMM, from its launch and its CTAs' K ranges."""
    total = -(-rows // tile) * n128
    waves, tail = divmod(total, sms)
    split = 0
    if tail and num_kb >= 2:
        if waves == 0:
            split = total if tail * 4 < sms * 3 else 0
        elif num_kb >= 24 and ((waves <= 4 and num_kb >= 32 and tail * 4 < sms * 3) or tail * 2 < sms):
            split = tail
    if not split:
        return 0, 0
    work = split * num_kb
    grid = sms if split < total else min(sms, work, split * 6)
    ctas = min(grid, work, split * 6)
    slots, counters = [0], [0]
    for cta in range(ctas):
        at, end = cta * work // ctas, (cta + 1) * work // ctas
        while at < end:
            block, low = divmod(at, num_kb)
            high = min(num_kb, low + end - at)
            if (low, high) != (0, num_kb):
                slots.append((ctas + cta if low == 0 else cta) + 1)
                counters.append(block + 1)
            at += high - low
    return max(slots), max(counters)


def _check_list(launches, sms):
    from b12x.gemm.trellis_linear import _v41_routes as routes

    for launch in launches:
        spans = sorted(span for span in launch.scratch.values() if span[1])
        assert all(at % routes.SCRATCH_ALIGN == 0 for at, _ in spans)
        assert all(a + size <= b for (a, size), (b, _) in zip(spans, spans[1:])), launch
        if launch.program.startswith(("v41_prefill_a16", "v41_prefill_a8")):
            rows, k, n, *_, mode, _ = launch.scalars
            if "_a8_" in launch.program:
                assert mode in (0, 1, 2), launch
                tile = (192, 128, 64)[mode]
                slots, counters = (0, 0) if mode == 2 else _split_slots(k // 128, n // 128, rows, tile, sms)
            else:
                assert mode in (0, 1), launch
                tile = routes.TILE_ROWS[mode]
                slots, counters = _split_slots(k // 128, n // 128, rows, tile, sms)
            assert launch.scratch["partial"][1] >= slots * tile * 128 * 4, launch
            assert counters <= routes.counter_words(sms)


@pytest.mark.parametrize("sms", SMS)
def test_wo_a_launches_cover_every_row_and_slice(sms):
    from b12x.gemm.trellis_linear import _v41_routes as routes

    for rows in range(1, 8193):
        launches = routes.wo_a_launches(5, rows, sms)
        _check_list(launches, sms)
        programs = [launch.program for launch in launches]
        if rows <= 128:
            assert programs == ["v41_wo_a_decode_k5_s8"]
        elif "v41_prefill_unpacked_bf16" in programs:
            assert rows >= 2048
            assert [launch.slice for launch in launches if launch.slice is not None] == list(range(8))
            gemms = [launch.scalars for launch in launches if launch.program == "v41_prefill_unpacked_bf16"]
            assert [tile for s in gemms for tile in range(s[2], s[2] + s[3])] == list(range(64))
        else:
            chunks = [launch.scalars for launch in launches if launch.counter]
            assert [(s[3], s[0]) for s in chunks] == [(at, min(768, rows - at)) for at in range(0, rows, 768)]


@pytest.mark.parametrize("sms", SMS)
@pytest.mark.parametrize("k,n,bits,side", DENSE)
def test_dense_launches_cover_every_column(k, n, bits, side, sms):
    from b12x.gemm.trellis_linear import _v41_routes as routes

    for rows in range(1, 4097):
        launches = routes.dense_launches(k, n, bits, side, rows, sms)
        _check_list(launches, sms)
        bands = [launch.scalars for launch in launches if launch.program == "v41_prefill_unpacked_bf16"]
        if bands:
            assert [tile for s in bands for tile in range(s[2], s[2] + s[3])] == list(range(n // 128))


@pytest.mark.parametrize("sms", SMS)
@pytest.mark.parametrize("k,n,bits,side,out_f32,out_raw_f32", CROSS_FAMILY_DENSE)
def test_unpacked_min_rows_moves_only_the_unpacked_threshold(k, n, bits, side, out_f32, out_raw_f32, sms):
    """The cross-family cores take unpacked weights only in 4096-row units; every other list is the default one."""
    from b12x.gemm.trellis_linear import _v41_routes as routes

    kw = dict(out_f32=out_f32, out_raw_f32=out_raw_f32)
    for rows in (1, 128, 1023, 1024, 1536, 2048, 3072, 4095, 4096):
        default = routes.dense_launches(k, n, bits, side, rows, sms, **kw)
        late = routes.dense_launches(k, n, bits, side, rows, sms, unpacked_min_rows=4096, **kw)
        _check_list(late, sms)
        if rows >= 4096 or not any(launch.program.startswith("v41_prefill_unpacked") for launch in default):
            assert late == default, (rows, late)
        else:
            assert not any(launch.program.startswith("v41_prefill_unpacked") for launch in late), rows
            assert [launch.program for launch in late][0] == "v41_h128_ingress_bf16", rows


@pytest.mark.parametrize("sms", SMS)
@pytest.mark.parametrize("k,n,bits,side,out_f32,out_raw_f32", CROSS_FAMILY_DENSE)
def test_cross_family_dense_launches_cover_every_column(k, n, bits, side, out_f32, out_raw_f32, sms):
    from b12x.gemm.trellis_linear import _v41_routes as routes

    dtype_tag = "raw_f32" if out_raw_f32 else ("f32" if out_f32 else "bf16")
    unpacked_name = f"v41_prefill_unpacked_{dtype_tag}"
    a16_name = f"v41_prefill_a16_k{bits}_s{side}_{dtype_tag}"
    for rows in (1, 64, 128, 129, 256, 512, 768, 1023, 1024, 1536, 2048, 4096):
        launches = routes.dense_launches(k, n, bits, side, rows, sms, out_f32=out_f32, out_raw_f32=out_raw_f32)
        _check_list(launches, sms)
        progs = [launch.program for launch in launches]
        if unpacked_name in progs:
            assert f"v41_mul1_unpack_k{bits}_s{side}" in progs
            bands = [launch.scalars for launch in launches if launch.program == unpacked_name]
            assert [tile for s in bands for tile in range(s[2], s[2] + s[3])] == list(range(n // 128))
        else:
            assert progs == ["v41_h128_ingress_bf16", a16_name]


@pytest.mark.parametrize("sms", SMS)
def test_a8_launches_cover_every_row(sms):
    from b12x.gemm.trellis_linear import _v41_routes as routes

    for rows in range(1, 8193):
        launches = routes.wo_a_launches_a8(5, rows, sms)
        _check_list(launches, sms)
        chunks = [launch.scalars for launch in launches if launch.counter]
        assert [(s[3], s[0]) for s in chunks] == [(at, min(1024, rows - at)) for at in range(0, rows, 1024)]
        for k, n, bits, side in DENSE:
            _check_list(routes.dense_launches_a8(k, n, bits, side, rows, sms), sms)


def test_wo_a_scratch_at_the_engine_capacities():
    from b12x.gemm.trellis_linear import _v41_routes as routes

    assert routes.counter_words(188) == 188 and routes.counter_words(100) == 128
    got = {rows: routes.wo_a_scratch_bytes(5, rows, 188) for rows in (16, 64, 128, 2048, 2752, 4096)}
    assert got == {16: 4 << 20, 64: 12 << 20, 128: 24 << 20, 2048: 66519040, 2752: 78659584, 4096: 78659584}


def test_prefill_a16_only_selects_tile_modes_0_and_1_and_rejects_removed_mode_2(monkeypatch):
    """Tile mode 2 (prefill_64x128) is removed: routes emit only modes 0 and 1, the dead kernel/layout
    are gone, and AotProgram scalar validation fails closed on tile_mode != 0|1."""
    from b12x.gemm.trellis_linear import _v41_prefill_a16 as a16, _v41_routes as routes

    assert routes.TILE_ROWS == (256, 128)
    assert not hasattr(a16.V41PrefillA16, "prefill_64x128")
    assert not hasattr(a16, "_a16_p64_layout")

    seen_modes = set()
    probe_rows = (1, 17, 64, 65, 79, 100, 112, 127, 128, 129, 256, 512, 768, 847, 1024, 1280, 2048, 3008, 4096)
    for sms in SMS:
        for rows in probe_rows:
            for bits in (3, 4, 5):
                for launch in routes.wo_a_launches(bits, rows, sms):
                    if launch.program.startswith("v41_prefill_a16"):
                        assert launch.scalars[6] in (0, 1), launch
                        seen_modes.add(launch.scalars[6])
            for k, n, bits, side in DENSE:
                for launch in routes.dense_launches(k, n, bits, side, rows, sms):
                    if launch.program.startswith("v41_prefill_a16"):
                        assert launch.scalars[6] in (0, 1), launch
                        seen_modes.add(launch.scalars[6])
            for k in (1152, 1280, 2304, 5120, 8192, 15360):
                for blocks in (1, 2, 4, 8, 9, 10, 18, 32, 40):
                    for launch in routes.dense_launches(k, blocks * 128, 5, 1, rows, sms):
                        if launch.program.startswith("v41_prefill_a16"):
                            assert launch.scalars[6] in (0, 1), launch
                            seen_modes.add(launch.scalars[6])
    assert seen_modes == {0, 1}

    validators = {}

    def record(launch, *, name, validate_scalars=None, **_):
        validators[name] = validate_scalars
        return name

    monkeypatch.setattr(a16, "compile_program", record)
    a16.compile_v41_prefill_a16_aot(5, 1, False, wo_a_mode=False)
    a16.compile_v41_prefill_a16_aot(5, 1, False, wo_a_mode=True)
    a16.compile_v41_prefill_a16_aot(8, 2, False, out_raw_f32=True)
    for name, validate in validators.items():
        assert validate is not None, name
        for good_mode in (0, 1):
            validate((79, 5120, 512, 0, 188, 752, good_mode, -4))
        for bad_mode in (-1, 2, 3):
            with pytest.raises(ValueError, match="tile_mode"):
                validate((79, 5120, 512, 0, 188, 752, bad_mode, -4))


def test_v41_prefill_a16_and_unpacked_raw_constructors_and_scalar_validation(monkeypatch):
    """Direct construction of V41PrefillA16Raw and V41PrefillUnpackedRaw forces raw FP32
    mode, and A16/unpacked AOT factories validate rows/k/n alignment before launch."""
    from b12x.gemm.trellis_linear import (
        _v41_prefill_a16 as a16,
        _v41_prefill_unpacked as unpacked,
    )

    for bits in (3, 4, 5, 6, 8):
        for side in (1, 2):
            raw_a16 = a16.V41PrefillA16Raw(bits, side)
            assert raw_a16.bits == bits
            assert raw_a16.side == side
            assert raw_a16.input_units is (side == 2)
            assert raw_a16.out_f32 is True
            assert raw_a16.out_raw_f32 is True
            assert raw_a16.wo_a_mode is False
    for bad_kw in ({"out_f32": False}, {"out_raw_f32": False}, {"wo_a_mode": True}):
        with pytest.raises(TypeError):
            a16.V41PrefillA16Raw(5, 1, **bad_kw)

    raw_unpacked = unpacked.V41PrefillUnpackedRaw()
    assert raw_unpacked.out_f32 is True
    assert raw_unpacked.out_raw_f32 is True
    for bad_kw in ({"out_f32": False}, {"out_raw_f32": False}):
        with pytest.raises(TypeError):
            unpacked.V41PrefillUnpackedRaw(**bad_kw)

    validators = {}

    def record(launch, *, name, validate_scalars=None, **_):
        validators[name] = validate_scalars
        return name

    monkeypatch.setattr(a16, "compile_program", record)
    monkeypatch.setattr(unpacked, "compile_program", record)

    a16.compile_v41_h128_ingress_bf16_aot()
    a16.compile_v41_prefill_a16_aot(5, 1, False, wo_a_mode=False)
    a16.compile_v41_prefill_a16_aot(5, 1, False, wo_a_mode=True)
    a16.compile_v41_prefill_a16_aot(8, 2, False, out_raw_f32=True)
    unpacked.compile_v41_staged_ingress_aot()
    unpacked.compile_v41_mul1_unpack_aot(6, 2)
    unpacked.compile_v41_prefill_unpacked_aot(False)
    unpacked.compile_v41_prefill_unpacked_aot(True)
    unpacked.compile_v41_prefill_unpacked_aot(out_raw_f32=True)

    for ing_name in ("v41_h128_ingress_bf16", "v41_staged_ingress"):
        val = validators[ing_name]
        assert val is not None, ing_name
        val((0, 128, 752))
        for k, _, _, _ in DENSE:
            val((64, k, 752))
        with pytest.raises(ValueError, match="rows"):
            val((-1, 128, 752))
        for bad_k in (-128, 0, 1, 64, 127, 129, 192):
            with pytest.raises(ValueError, match="k"):
                val((16, bad_k, 752))

    for gemm_name in (
        "v41_prefill_a16_k5_s1_bf16",
        "v41_prefill_a16_k5_wo_a",
        "v41_prefill_a16_k8_s2_raw_f32",
    ):
        val = validators[gemm_name]
        assert val is not None, gemm_name
        val((0, 128, 128, 0, 188, 752, 1, -4))
        for k, n, _, _ in DENSE:
            val((79, k, n, 0, 188, 752, 1, -4))
        for k, n, _, _, _, _ in CROSS_FAMILY_DENSE:
            val((256, k, n, 0, 188, 752, 0, -4))
        with pytest.raises(ValueError, match="rows"):
            val((-1, 512, 512, 0, 188, 752, 1, -4))
        for bad_k in (-128, 0, 1, 64, 127, 129, 192):
            with pytest.raises(ValueError, match="k"):
                val((79, bad_k, 512, 0, 188, 752, 1, -4))
        for bad_n in (-128, 0, 1, 64, 127, 129, 192):
            with pytest.raises(ValueError, match="n"):
                val((79, 512, bad_n, 0, 188, 752, 1, -4))

    unpack_val = validators["v41_mul1_unpack_k6_s2"]
    assert unpack_val is not None
    unpack_val((4096, 8192, 0, 64, 0, 752))
    for bad_k in (-128, 0, 64, 127, 129):
        with pytest.raises(ValueError, match="k"):
            unpack_val((bad_k, 512, 0, 4, 0, 752))
    for bad_n in (-128, 0, 64, 127, 129):
        with pytest.raises(ValueError, match="n"):
            unpack_val((512, bad_n, 0, 4, 0, 752))

    for up_name in (
        "v41_prefill_unpacked_bf16",
        "v41_prefill_unpacked_f32",
        "v41_prefill_unpacked_raw_f32",
    ):
        val = validators[up_name]
        assert val is not None, up_name
        val((0, 128, 0, 0, 0, 1, 1, 128, 752))
        val((1024, 4096, 0, 64, 0, 64, 1, 8192, 752))
        with pytest.raises(ValueError, match="rows"):
            val((-1, 4096, 0, 64, 0, 64, 1, 8192, 752))
        for bad_k in (-128, 0, 64, 127, 129):
            with pytest.raises(ValueError, match="k"):
                val((1024, bad_k, 0, 64, 0, 64, 1, 8192, 752))
        with pytest.raises(ValueError, match="n_tiles"):
            val((1024, 4096, 0, -1, 0, 64, 1, 8192, 752))
        with pytest.raises(ValueError, match="group_tiles"):
            val((1024, 4096, 0, 64, 0, 0, 1, 8192, 752))
        with pytest.raises(ValueError, match="slabs"):
            val((1024, 4096, 0, 64, 0, 64, 0, 8192, 752))
        for bad_stride in (-128, 0, 64, 129):
            with pytest.raises(ValueError, match="out_stride"):
                val((1024, 4096, 0, 64, 0, 64, 1, bad_stride, 752))


def test_every_entry_point_names_its_parameters_like_its_abi_table(monkeypatch):
    """The AOT export writes a C wrapper from the parameter names of ``__call__`` and checks it against the operand and
    scalar tables, so a program where they differ runs from Python but cannot be exported. Compiles nothing."""
    import inspect

    from b12x.gemm.trellis_linear import _v41_prefill_a8, _v41_prefill_a16, _v41_prefill_unpacked, _v41_routes as routes, _v41_wo_a

    seen = {}

    def record(launch, *, name, operands, scalars, **_):
        names = list(inspect.signature(type(launch).__call__).parameters)
        assert names[0] == "self" and names[-1] == "stream", name
        seen[name] = names[1:-1]
        assert seen[name] == [o.name for o in operands] + [s.name for s in scalars], name

    for module in (_v41_wo_a, _v41_prefill_a16, _v41_prefill_unpacked, _v41_prefill_a8):
        monkeypatch.setattr(module, "compile_program", record)
    for bits in (3, 4, 5):
        _v41_wo_a.compile_v41_wo_a_decode_aot(bits, splits=8)
        _v41_prefill_a16.compile_v41_prefill_a16_aot(bits, 1, False, wo_a_mode=True)
        with pytest.raises(ValueError, match="wo_a_mode"):
            _v41_prefill_a16.compile_v41_prefill_a16_aot(bits, 1, False, wo_a_mode=True, out_raw_f32=True)
        _v41_prefill_a8.compile_v41_prefill_a8_aot(bits, 1, False, wo_a_mode=True)
    _v41_prefill_a16.compile_v41_h128_ingress_bf16_aot()
    _v41_prefill_a16.compile_v41_wo_a_ingress_bf16_aot()
    _v41_prefill_a8.compile_v41_h128_quant_a8_aot()
    _v41_prefill_a8.compile_v41_wo_a_quant_a8_aot()
    _v41_prefill_unpacked.compile_v41_staged_ingress_aot()
    _v41_prefill_unpacked.compile_v41_wo_a_staged_ingress_aot()
    for bits in (3, 4, 5, 6, 8):
        for side in (1, 2):
            _v41_prefill_unpacked.compile_v41_mul1_unpack_aot(bits, side)
            for out_f32 in (False, True):
                _v41_prefill_a16.compile_v41_prefill_a16_aot(bits, side, out_f32)
            _v41_prefill_a16.compile_v41_prefill_a16_aot(bits, side, out_raw_f32=True)
            assert "svh" not in seen[f"v41_prefill_a16_k{bits}_s{side}_raw_f32"]
    for bits, side in ((3, 1), (4, 1), (5, 1), (5, 2), (6, 1)):
        for out_f32 in (False, True):
            _v41_prefill_a8.compile_v41_prefill_a8_aot(bits, side, out_f32)
    for out_f32 in (False, True):
        _v41_prefill_unpacked.compile_v41_prefill_unpacked_aot(out_f32)
    _v41_prefill_unpacked.compile_v41_prefill_unpacked_aot(out_raw_f32=True)
    assert "svh" not in seen["v41_prefill_unpacked_raw_f32"]

    # The launch lists place their scratch by the same names, and pass as many scalars as the table has.
    launches = [launch for rows in (*EDGE_ROWS, 4096) for launch in (
        *(one for bits in (3, 4, 5) for rule in (routes.wo_a_launches, routes.wo_a_launches_a8) for one in rule(bits, rows, 188)),
        *(one for k, n, bits, side in DENSE for f32 in (False, True)
          for rule in (routes.dense_launches, routes.dense_launches_a8)
          for one in rule(k, n, bits, side, rows, 188, f32)),
        *(one for k, n, bits, side, out_f32, out_raw_f32 in CROSS_FAMILY_DENSE
          for one in routes.dense_launches(k, n, bits, side, rows, 188, out_f32, out_raw_f32)),
    )]
    assert {launch.program for launch in launches} <= set(seen)
    tensors = {"x", "frequencies", "payload", "suh", "svh", "payload_ptrs", "suh_ptrs", "svh_ptrs", "output", "counter"}
    for launch in launches:
        names = seen[launch.program]
        pointers = names[:len(names) - len(launch.scalars)]
        assert set(pointers) <= tensors | set(launch.scratch), launch
        assert not set(names[len(pointers):]) & (tensors | set(launch.scratch)), launch


def test_prefill_a16_and_unpacked_offline_sm120_zero_spills(tmp_path: Path):
    """Offline SM120 AOT export verifies header ABI and 0 spills (STACK=0, LOCAL=0, LDL/STL=0)
    across all A16 prefill (K=3/4/5/6/8 x side=1/2 x bf16/f32/raw_f32 + wo_a), V41Mul1Unpack,
    and V41PrefillUnpacked programs."""
    code = f"""
import concurrent.futures
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
describe_target(120)
from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
from b12x.gemm.trellis_linear._v41_prefill_a16 import compile_v41_prefill_a16_aot
from b12x.gemm.trellis_linear._v41_prefill_unpacked import (
    compile_v41_mul1_unpack_aot,
    compile_v41_prefill_unpacked_aot,
)

def extract_cubins(data: bytes) -> list[bytes]:
    out_imgs = []
    off = 0
    while (off := data.find(b"\\x7fELF", off)) >= 0:
        start = off
        off += 4
        if len(data) - start < 64:
            continue
        blob = memoryview(data)[start:]
        if bytes(blob[:6]) != b"\\x7fELF\\x02\\x01" or struct.unpack_from("<H", blob, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", blob, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", blob, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for i in range(shcount):
            entry = shoff + i * shsize
            kind = struct.unpack_from("<I", blob, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", blob, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for i in range(phcount):
            entry = phoff + i * phsize
            pos = struct.unpack_from("<Q", blob, entry + 8)[0]
            size = struct.unpack_from("<Q", blob, entry + 32)[0]
            end = max(end, pos + size)
        out_imgs.append(bytes(blob[:end]))
        off = start + end
    return out_imgs

cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
out_root = Path({str(tmp_path)!r})

cases = []
for bits in (3, 4, 5, 6, 8):
    for side in (1, 2):
        cases.append(("a16", bits, side, False, False, False, 15))
        cases.append(("a16", bits, side, True, False, False, 15))
        cases.append(("a16", bits, side, False, False, True, 14))
        cases.append(("unpack", bits, side, False, False, False, 9))
for bits in (3, 4, 5):
    cases.append(("a16", bits, 1, False, True, False, 15))
cases.append(("unpacked", 0, 0, False, False, False, 14))
cases.append(("unpacked", 0, 0, True, False, False, 14))
cases.append(("unpacked", 0, 0, False, False, True, 13))

def run_one(case):
    kind, bits, side, out_f32, wo_a, out_raw, nargs = case
    with exportable_compilation():
        if kind == "a16":
            prog = compile_v41_prefill_a16_aot(bits, side, out_f32, wo_a_mode=wo_a, out_raw_f32=out_raw)
        elif kind == "unpack":
            prog = compile_v41_mul1_unpack_aot(bits, side)
        else:
            prog = compile_v41_prefill_unpacked_aot(out_f32, out_raw_f32=out_raw)
    stem = prog.name
    out = out_root / stem
    out.mkdir(parents=True, exist_ok=True)
    prog.export_to_c(str(out), stem, "cuteafd_" + stem)
    hdr = validate_exported_header(prog, out / f"{{stem}}.h", "cuteafd_" + stem)
    assert hdr["argument_count"] == nargs, (stem, hdr["argument_count"], nargs)
    if out_raw:
        assert "svh" not in [o.name for o in prog.operands], stem
        assert prog.geometry["output_dtype"] == "raw_f32", stem
    cubins = extract_cubins((out / f"{{stem}}.o").read_bytes())
    assert cubins, f"{{stem}}: no embedded cubins"
    for idx, cubin in enumerate(cubins):
        cpath = out / f"{{stem}}.{{idx}}.cubin"
        cpath.write_bytes(cubin)
        res = subprocess.run([cuobjdump, "--dump-resource-usage", str(cpath)],
                             capture_output=True, text=True, check=True).stdout
        found = list(re.finditer(r"REG:(\\d+)\\s+STACK:(\\d+)\\s+SHARED:(\\d+)\\s+LOCAL:(\\d+)", res))
        assert found, (stem, idx, res)
        for m in found:
            assert int(m.group(2)) == 0, (stem, m.group(0))
            assert int(m.group(4)) == 0, (stem, m.group(0))
        sass = subprocess.run([cuobjdump, "--dump-sass", str(cpath)],
                              capture_output=True, text=True, check=True).stdout
        for sline in sass.splitlines():
            if "/*" in sline and "*/" in sline:
                assert not re.search(r"\\b(?:LDL|STL)(?:\\.[A-Z0-9]+)*\\b", sline), (stem, sline)
    return stem

workers = min(4, os.cpu_count() or 1)
with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
    done = list(ex.map(run_one, cases))
assert len(done) == len(cases)
assert not torch.cuda.is_initialized()
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def _mul1(rng, count, k, bits):
    """`count` payloads of one 1024-column block set with one repeated 128-column unit, and the units in FP64."""
    import numpy as np
    import torch

    from tests._reference.native_trellis import Reference

    payloads, units = [], []
    for _ in range(count):
        chunk = rng.integers(0, 256, k * 128 * bits // 8, dtype=np.uint8)
        unit = Reference("mul1").decode_unit(chunk.tobytes(), bits, "gate", k)
        units.append(torch.tensor(unit, device="cuda").double())
        payloads.append(torch.tensor(np.tile(chunk, 8), device="cuda"))
    return payloads, units


def _make_dense_mul1_matrix(rng, k: int, n: int, bits: int, side: int, *, num_unique_blocks: int = 11):
    """Asymmetric non-uniform [K, N] MUL1 payload + independent FP64 weight matrix oracle."""
    import numpy as np
    import torch

    from tests._reference.native_trellis import Reference

    ref = Reference("mul1")
    blk_bytes = 64 * 32 * bits
    raw_blocks = [rng.integers(0, 256, blk_bytes, dtype=np.uint8) for _ in range(num_unique_blocks)]
    dec_blocks = [ref.decode_unit(raw.tobytes(), bits, "gate", 128) for raw in raw_blocks]
    dec_t = torch.tensor(np.stack(dec_blocks, axis=0), device="cuda", dtype=torch.float64)

    kb_cnt, nb_cnt = k // 128, n // 128
    if side == 1:
        order = [raw_blocks[(kb + 3 * nb) % num_unique_blocks] for nb in range(nb_cnt) for kb in range(kb_cnt)]
    else:
        order = [raw_blocks[(kb + 3 * nb) % num_unique_blocks] for kb in range(kb_cnt) for nb in range(nb_cnt)]
    payload = torch.tensor(np.concatenate(order), device="cuda", dtype=torch.uint8)

    kb_idx = torch.arange(kb_cnt, device="cuda")[:, None]
    nb_idx = torch.arange(nb_cnt, device="cuda")[None, :]
    b_idx = (kb_idx + 3 * nb_idx) % num_unique_blocks
    w_f64 = dec_t[b_idx].permute(0, 2, 1, 3).reshape(k, n).contiguous()
    return payload, w_f64


@pytest.mark.requires_sm120(reason="V4.1 runs no dense projections on SM121")
@pytest.mark.parametrize("bits", (3, 4, 5))
def test_wo_a_routes_share_one_scratch_and_one_set_of_counters(bits):
    """One owner's buffers, sized exactly and poisoned before every call, serve every route in any order: results
    match FP64, the counters are zero after each call, and nothing is written outside the planned bytes."""
    require_b12x()
    import numpy as np
    import torch

    from b12x.gemm.trellis_linear import _v41_prefill_a16 as a16, _v41_prefill_unpacked as unpacked
    from b12x.gemm.trellis_linear import _v41_routes as routes
    from b12x.gemm.trellis_linear._v41_wo_a import compile_v41_wo_a_decode_aot

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    programs = {program.name: program for program in (
        compile_v41_wo_a_decode_aot(bits, splits=8), a16.compile_v41_wo_a_ingress_bf16_aot(),
        a16.compile_v41_prefill_a16_aot(bits, 1, False, wo_a_mode=True), unpacked.compile_v41_wo_a_staged_ingress_aot(),
        unpacked.compile_v41_mul1_unpack_aot(bits, 1), unpacked.compile_v41_prefill_unpacked_aot(False))}
    rng, gen = np.random.default_rng(898 + bits), torch.Generator("cuda").manual_seed(898 + bits)
    capacity = max(EDGE_ROWS)
    x = (torch.randn(capacity, 32768, device="cuda", generator=gen) * 0.1).bfloat16()
    angle = torch.rand(capacity, 32, device="cuda", generator=gen) * 6.28
    tensors = {"x": x, "frequencies": torch.stack((angle.cos(), angle.sin()), -1).reshape(capacity, 64)}
    payloads, units = _mul1(rng, 8, 4096, bits)
    suh, svh = (0.02 * (0.5 + torch.rand(8, width, device="cuda", generator=gen)).half() for width in (4096, 1024))
    table = lambda rows: torch.tensor([row.data_ptr() for row in rows], device="cuda")
    tensors.update(payload_ptrs=table(payloads), suh_ptrs=table(suh), svh_ptrs=table(svh))

    rotated = x.reshape(capacity, 64, 512).clone()
    a, b, c, s = rotated[..., 448::2].float(), rotated[..., 449::2].float(), angle.cos()[:, None], angle.sin()[:, None]
    rotated[..., 448::2], rotated[..., 449::2] = (a * c + b * s).bfloat16(), (b * c - a * s).bfloat16()
    index = torch.arange(128, device="cuda")
    parity = sum((index[:, None] & index[None]) >> bit & 1 for bit in range(7)) & 1
    hadamard = (1 - 2 * parity).double() / 128**0.5

    def reference(rows):
        out = []
        for g in range(8):
            y = rotated[:rows].reshape(rows, 8, 4096)[:, g].double() * suh[g].double()
            y = (y.reshape(rows, 32, 128) @ hadamard).float().bfloat16().double()
            y = (y.reshape(rows, 4096) @ units[g]) @ hadamard
            out.append(y.repeat(1, 8) * svh[g].double())
        return torch.cat(out, 1)

    guard, nbytes = 4096, routes.wo_a_scratch_bytes(bits, capacity, sms)
    backing = torch.empty(nbytes + 2 * guard, dtype=torch.uint8, device="cuda")
    counter = torch.zeros(routes.counter_words(sms), dtype=torch.int32, device="cuda")
    output = torch.empty(capacity, 8192, dtype=torch.bfloat16, device="cuda")

    def run(rows):
        backing.fill_(0xFF)
        output.fill_(float("nan"))
        for launch in routes.wo_a_launches(bits, rows, sms):
            program, bound = programs[launch.program], {**tensors, "output": output, "counter": counter}
            if launch.slice is not None:
                bound["payload"] = payloads[launch.slice]
            for name, (at, size) in launch.scratch.items():
                bound[name] = backing[guard + at:guard + at + max(size, 1)]
            program.launch(*(bound[o.name] for o in program.operands), scalars=launch.scalars)
        torch.cuda.synchronize()
        assert not counter.any(), f"counters left by {rows} rows"
        assert (backing[:guard] == 0xFF).all() and (backing[guard + nbytes:] == 0xFF).all(), f"{rows} rows"
        assert torch.isnan(output[rows:]).all(), f"{rows} rows"
        return output[:rows].clone()

    decoded = run(128)
    for rows in (*EDGE_ROWS, *reversed(EDGE_ROWS)):
        got = run(rows)
        if rows <= 128:
            assert torch.equal(got.view(torch.int16), decoded[:rows].view(torch.int16)), f"{rows} rows"
        want = reference(rows)
        error = torch.linalg.vector_norm(got.double() - want) / torch.linalg.vector_norm(want)
        assert error <= 0.003, f"{rows} rows: {float(error)}"


@pytest.mark.requires_sm120(reason="MUL1 A16 & unpacked prefill are SM120-only")
@pytest.mark.parametrize(
    "k,n,bits,side,out_f32,out_raw_f32",
    [
        # hy4_flash K6 side=2 raw_f32
        (3072, 3072, 6, 2, False, True),
        # ernie55_flash / glm5_flash K6 side=2 raw_f32
        (4096, 4096, 6, 2, False, True),
        # ergo K8 side=2 raw_f32 (exercises 128x128 SK, 256x128 SK, and unpacked K8!)
        (4096, 8192, 8, 2, False, True),
        # qwen4_moe K6 side=1 bf16 (wide + narrow K)
        (2048, 8192, 6, 1, False, False),
        (512, 2048, 6, 1, False, False),
        # K8 side=1 f32 (hy4 / ergo K8 lm_head prefill path; n=4096 exercises both A16 and unpacked K8 s=1)
        (2048, 4096, 8, 1, True, False),
    ],
)
def test_dense_prefill_routes_raw_f32_and_k8_fp64_oracle(k, n, bits, side, out_f32, out_raw_f32):
    """End-to-end dense_launches GPU verification (A16 modes 0/1 incl. Stream-K + unpacked K6/K8)
    against an independent FP64 Reference('mul1') oracle, plus post-reduce trellis_output check on raw_f32."""
    require_b12x()
    import numpy as np
    import torch

    from b12x.gemm.trellis_linear import _v41_prefill_a16 as a16, _v41_prefill_unpacked as unpacked
    from b12x.gemm.trellis_linear import _v41_routes as routes
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    programs = {
        program.name: program
        for program in (
            a16.compile_v41_h128_ingress_bf16_aot(),
            a16.compile_v41_prefill_a16_aot(bits, side, out_f32, out_raw_f32=out_raw_f32),
            unpacked.compile_v41_staged_ingress_aot(),
            unpacked.compile_v41_mul1_unpack_aot(bits, side),
            unpacked.compile_v41_prefill_unpacked_aot(out_f32, out_raw_f32=out_raw_f32),
        )
    }

    row_list = (64, 130, 320, 768, 1050)
    capacity = max(row_list)
    rng = np.random.default_rng(91200 + k + n + bits * 13 + side * 7)
    gen = torch.Generator("cuda").manual_seed(91200 + k + n + bits * 13 + side * 7)
    x = (torch.randn(capacity, k, device="cuda", generator=gen) * 0.1).bfloat16()
    suh = (0.5 + torch.rand(k, device="cuda", generator=gen)).half() * 0.05
    svh = (0.5 + torch.rand(n, device="cuda", generator=gen)).half() * 0.05
    payload, w_f64 = _make_dense_mul1_matrix(rng, k, n, bits, side)

    idx = torch.arange(128, device="cuda")
    parity = sum((idx[:, None] & idx[None]) >> bit & 1 for bit in range(7)) & 1
    h128 = (1 - 2 * parity).double() / (128.0 ** 0.5)
    x_rot_f64 = ((x.double() * suh.double()).reshape(capacity, k // 128, 128) @ h128).float().bfloat16().double()
    pre_egress_f64 = x_rot_f64.reshape(capacity, k) @ w_f64
    post_egress_f64 = (pre_egress_f64.reshape(capacity, n // 128, 128) @ h128).reshape(capacity, n) * svh.double()

    guard = 4096
    nbytes = max(
        routes.launch_scratch_bytes(
            routes.dense_launches(k, n, bits, side, r, sms, out_f32=out_f32, out_raw_f32=out_raw_f32)
        )
        for r in row_list
    )
    backing = torch.empty(nbytes + 2 * guard, dtype=torch.uint8, device="cuda")
    counter = torch.zeros(routes.counter_words(sms), dtype=torch.int32, device="cuda")
    out_dt = torch.float32 if (out_f32 or out_raw_f32) else torch.bfloat16
    output = torch.empty(capacity, n, dtype=out_dt, device="cuda")

    out_xfm = (
        compile_trellis_output_aot(features=n, max_rows=capacity, output_dtype="f32")
        if out_raw_f32
        else None
    )

    seen_a16 = False
    seen_unpacked = False
    for r in row_list:
        backing.fill_(0xFF)
        output.fill_(float("nan"))
        launches = routes.dense_launches(k, n, bits, side, r, sms, out_f32=out_f32, out_raw_f32=out_raw_f32)
        for launch in launches:
            if launch.program.startswith("v41_prefill_a16"):
                seen_a16 = True
            if launch.program.startswith("v41_prefill_unpacked"):
                seen_unpacked = True
            program = programs[launch.program]
            bound = {"x": x, "suh": suh, "payload": payload, "svh": svh, "output": output, "counter": counter}
            for name, (at, size) in launch.scratch.items():
                bound[name] = backing[guard + at : guard + at + max(size, 1)]
            program.launch(*(bound[o.name] for o in program.operands), scalars=launch.scalars)
        torch.cuda.synchronize()
        assert not counter.any(), f"counters left non-zero at rows={r}"
        assert (backing[:guard] == 0xFF).all() and (backing[guard + nbytes :] == 0xFF).all(), f"guard corrupted at rows={r}"
        if r < capacity:
            assert torch.isnan(output[r:]).all(), f"tail rows corrupted at rows={r}"
        got = output[:r]
        assert torch.isfinite(got).all() and got.abs().max() > 0

        want = pre_egress_f64[:r] if out_raw_f32 else post_egress_f64[:r]
        rel = float(torch.linalg.vector_norm(got.double() - want) / torch.linalg.vector_norm(want))
        tol = 0.004 if out_dt == torch.bfloat16 else 0.0025
        assert rel <= tol, f"({k},{n},K={bits},s={side},f32={out_f32},raw={out_raw_f32}) rows={r}: rel={rel:.6e}"

        if out_raw_f32 and r in (64, 768, 1050):
            post_out = torch.empty(capacity, n, dtype=torch.float32, device="cuda")
            post_out.fill_(float("nan"))
            out_xfm.launch(output, svh, post_out, scalars=(r, 4 * sms))
            torch.cuda.synchronize()
            rel_post = float(
                torch.linalg.vector_norm(post_out[:r].double() - post_egress_f64[:r])
                / torch.linalg.vector_norm(post_egress_f64[:r])
            )
            assert rel_post <= 0.0025, f"raw_f32+trellis_output rows={r}: rel={rel_post:.6e}"

    assert seen_a16
    if n >= 3072:
        assert seen_unpacked
