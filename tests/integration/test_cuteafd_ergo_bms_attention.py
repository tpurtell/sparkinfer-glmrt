"""Private Ergo paged attention ABI, CPU oracle and opt-in SM120 device checks."""
import hashlib
import inspect
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from b12x.attention._shared import kv_int_quant as q
from b12x.integration.cuteafd import ergo_bms_attention as reader
from tests.integration.test_cuteafd_ergo_bms_seal import CASES, _inputs, _bytes, oracle


@pytest.mark.parametrize("fmt", ["i4", "i8:i4", "i4mr", "i8:i4mr", "i8_i4m", "i8", "bf16", "fp8"])
def test_wrong_format(fmt):
    with pytest.raises(ValueError, match="i4m or i8:i4m"):
        reader.compile_ergo_bms_attention_aot(kv_cache=fmt)


def test_exact_rows():
    for pair in ((1, 1), (64, 1), (65, 2), (2752, 43)):
        reader._validate(1024, (*pair, 64 * 1024))
    for pair in ((True, 1), (1, False), (1, 0), (1, -1), (2**31, 1), (0, 1), (1, 2**31)):
        with pytest.raises(ValueError):
            reader._validate(1024, (*pair, 64 * 1024))


def _cpu_reader(monkeypatch, kernel, staged, pos, packed):
    # Substitute only pointer and CTA primitives. Execute both CuTe helper
    # bodies, including the actual per-lane K/V addressing and tail predicate.
    class Address(int):
        def toint(self):
            return int(self)

    opened = inspect.unwrap(type(kernel)._open_page)
    replace = inspect.unwrap(type(kernel)._replace_open)
    stage, launch = Address(1 << 40), Address(1 << 41)
    size = kernel.channels * 2
    start = 8192 if packed else 0
    offset = pos % 64
    row = start + offset if packed else 0
    slot_stride = 2 * 64 * kernel.channels
    base = launch + start * size if packed else stage + 2 * slot_stride * 2
    slots = {row: -1 if packed else 2}
    monkeypatch.setattr(reader, "_view", lambda x: x)
    monkeypatch.setattr(reader, "Int64", int)
    monkeypatch.setattr(reader, "Int32", int)
    monkeypatch.setattr(reader, "cutlass", SimpleNamespace(range=lambda n, **kw: range(n)))
    monkeypatch.setattr(reader, "cute", SimpleNamespace(
        AddressSpace=SimpleNamespace(gmem=0), arch=SimpleNamespace(sync_threads=lambda: None),
        make_layout=lambda x: x, make_ptr=lambda t, addr, space, **kw: addr,
        make_tensor=lambda addr, layout: {base: staged.flatten()}[addr]))
    address = opened(kernel, stage, slots, launch, row, pos, slot_stride)
    assert address == base

    def apply(kv, history):
        result = [t.clone() for t in kv]
        for plane, dst in enumerate(result):
            if plane == 0 and not kernel.k_is_bms:
                continue
            for head in range(8):
                tile = dst[:, head]
                for lane in range(128):
                    replace(kernel, tile, address, head, lane, pos, history, plane == 0)
        return result
    return apply


def _attention(query, k, v):
    scores = torch.einsum("hgd,thd->hgt", query.float().view(8, 8, 128), k.float()) / math.sqrt(128)
    return torch.einsum("hgt,thd->hgd", scores.softmax(-1), v.float())


@pytest.fixture(scope="module")
def projection():
    path = os.getenv("ERGO_BMS_PROJECTION")
    if not path:
        pytest.skip("needs sealed Ergo layer-zero BF16 projection")
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == (
        "2650d8109b2a61694067aa1d75a222045542bb8fc603e27c997bc2b1229a1bd3")
    return load_file(path, device="cpu")


@pytest.mark.parametrize("fmt,channels,record,header,stride", CASES)
def test_pinned_reader(monkeypatch, oracle, projection, fmt, channels, record, header, stride):
    data = projection
    kernel = reader._ErgoFullReader(fmt)
    assert kernel.channels == channels and kernel.record_bytes == record
    assert kernel.page_stride_bytes == stride and kernel.page_layout.header_bytes == header
    assert kernel.tile_m == 16 and kernel.tokens == 1 and kernel.group == 8
    assert kernel.direct and kernel.paged and not kernel.sink and not kernel.pipe_v_in_qk_warps
    layout, _, _ = _inputs(oracle, fmt)
    tag = fmt.replace(":", "_")
    pinned = torch.frombuffer(bytearray(oracle[tag + ".page"]), dtype=torch.uint8)
    for plane, t in zip(("k", "v"), q.unpack_gqa_bms_page_torch(pinned, layout), strict=True):
        assert _bytes(t) == oracle[f"{tag}.page.{plane}"]

    k = data["k"]
    v = data["qkv"].view(65, 80, 128)[:, 72:]
    direct = q.gqa_record_layout(8, 128, 128, "i4" if kernel.k_is_bms else "i8", "i4")
    plain = q.unpack_gqa_record_torch(q.pack_gqa_record_torch(k, v, direct), direct)
    sealed = q.unpack_gqa_bms_page_torch(q.seal_gqa_bms_page_torch(k[:64], v[:64], layout), layout)
    assert all(t.dtype == torch.bfloat16 for t in (k, v, *plain, *sealed))
    staged = torch.cat((k, v), dim=1) if kernel.k_is_bms else v
    for pos in (0, 15, 16, 62, 63, 64):
        start = pos // 64 * 64
        n = pos + 1 - start
        cur = slice(start, pos+1)
        ref = [t[cur] for t in (k if kernel.k_is_bms else plain[0], v)]
        expected = [torch.cat((old[:start], now)) for old, now in zip(sealed, ref)]
        query = data["q"][pos]
        target = _attention(query, *expected)
        wrong = [torch.cat((old[:start], t[cur])) for old, t in zip(sealed, plain)]
        assert not torch.equal(target, _attention(query, *wrong))
        for packed in (False, True):
            with monkeypatch.context() as patch:
                apply = _cpu_reader(patch, kernel, staged[cur], pos, packed)
                previous = apply(sealed, True)
                # Even a pre-sealed interior page must use its original mirror
                # when queried from within that same page.
                base = sealed if packed and not start else [t[start:] for t in plain]
                result = apply(base, False)
            actual = []
            for old, now, before, history in zip(previous, result, base, sealed):
                assert torch.equal(now[n:], before[n:]) and torch.equal(old, history)
                actual.append(torch.cat((old[:start], now[:n])))
            assert all(torch.equal(a, b) for a, b in zip(actual, expected))
            assert torch.equal(target, _attention(query, *actual))
        print(fmt, pos, hashlib.sha256(_bytes(target)).hexdigest())


def test_page_ownership():
    from dataclasses import replace
    from b12x.integration.cuteafd.ergo_bms_reader_plan import ReaderRow, validate_reader_plan

    resume = ReaderRow(63, (65536, 1), 65536*64 + 63, 2)
    next_page = ReaderRow(64, (65536, 1), 64, 0)
    packed = tuple(ReaderRow(i, (3, 1), 192+i, -1) for i in range(64))
    plan = dict(pages=65537, slots=3, sealed=frozenset({65536, 3}),
                restored={2: (65536, 63)}, prefill=True)
    validate_reader_plan((resume, *packed, next_page), **plan)
    validate_reader_plan((resume,), **dict(plan, prefill=False, sealed=frozenset()))
    for rows in ((replace(resume, staging_slot=-1),), (resume, replace(next_page, staging_slot=2)),
                 (resume, replace(next_page, pages=(4, 1))), (resume, replace(next_page, pages=(1, 1))),
                 (resume, replace(next_page, write_slot=65)), (resume, *packed[:-1]),
                 (resume, *packed[:16], next_page, *packed[16:]), (resume, replace(next_page, staging_slot=3)),
                 (resume, replace(next_page, staging_slot=-2)), (resume, resume)):
        with pytest.raises(ValueError):
            validate_reader_plan(rows, **plan)
    with pytest.raises(ValueError):
        validate_reader_plan((resume,), **dict(plan, restored={}))
    with pytest.raises(ValueError):
        validate_reader_plan(packed, **dict(plan, prefill=False))


def test_staged_attention_contract():
    class Staged(reader.MimoGqaAttention):
        staged_open_page = True

    params = dict(heads=64, kv_heads=8, head=128, tokens=1, window=0, paged=True,
                  sink=False, direct=True, softmax_scale=128**-0.5, kv_int="i4m")
    for change in (dict(tokens=2), dict(paged=False), dict(direct=False), dict(kv_int="i8")):
        with pytest.raises(ValueError, match="staged open pages"):
            Staged(**(params | change))


def _offline_reader(fmt, channels, record, header, stride):
    p = reader.compile_ergo_bms_attention_aot(kv_cache=fmt)
    assert p.name == "ergo_attention_gqa_h64_full_" + fmt.replace(":", "_")
    assert not p.scratch and "staging_slot_stride" not in p.geometry
    assert dict(mode="attention", record_bytes=record, header_bytes=header,
                page_stride_bytes=stride, staging_channels=channels,
                launch_rows_stride=channels).items() <= p.geometry.items()
    assert [op.name for op in p.operands] == [
        "q", "kv", "positions", "page_table", "out", "staging", "staging_slots", "launch_rows"]
    assert [op.align for op in p.operands] == [16, 16, 8, 4, 16, 16, 4, 16]
    assert p.abi["scalars"] == [("rows", "int32"), ("table_stride", "int32"),
                                 ("staging_slot_stride", "int64")]
    for layers in (1, 2, 16, 65536):
        p.validate_scalars((65, 2, layers * 64 * channels))
    for bad in (True, 0, 64 * channels - 8, 64 * channels + 1):
        with pytest.raises(ValueError):
            p.validate_scalars((1, 2, bad))
    assert not torch.cuda.is_initialized()


def test_offline_reader():
    from tests._lib.offline_child import described_target_process
    with described_target_process("sm120") as pool:
        for case in CASES:
            pool.submit(_offline_reader, *case).result()


def _reader_inputs(data, fmt, record, stride):
    # Two overlapping windows of the pinned projection. History is sealed,
    # whereas the current page retains original BF16 values for BMS planes.
    k = data["k"]
    v = data["qkv"].view(65, 80, 128)[:, 72:]
    mixed = fmt == "i8:i4m"
    layout = q.gqa_record_layout(8, 128, 128, "i8" if mixed else "i4m", "i4m")
    history = q.seal_gqa_bms_page_torch(k[:64], v[:64], layout)
    old = q.unpack_gqa_bms_page_torch(history, layout)
    direct = q.gqa_record_layout(8, 128, 128, "i8" if mixed else "i4", "i4")
    records = q.pack_gqa_record_torch(k[1:], v[1:], direct)
    current = torch.empty(stride, dtype=torch.uint8)
    current[:64 * record] = records.flatten()
    current[64 * record:].zero_()
    mirror = (v[1:] if mixed else torch.cat((k[1:], v[1:]), dim=1)).reshape(64, -1)
    keys = q.unpack_gqa_record_torch(records, direct)[0] if mixed else k[1:]
    query = data["q"][1:]
    expected = torch.stack([
        _attention(query[i], torch.cat((old[0], keys[:i+1])), torch.cat((old[1], v[1:i+2])))
        for i in range(64)
    ]).reshape_as(query)
    return query, history, current, mirror, expected


@pytest.mark.parametrize("fmt,channels,record,header,stride", CASES)
def test_reader_reference(projection, fmt, channels, record, header, stride):
    query, history, current, mirror, expected = _reader_inputs(projection, fmt, record, stride)
    assert history.numel() == current.numel() == stride and mirror.shape == (64, channels)
    assert query.shape == expected.shape == (64, 64, 128)
    assert expected.isfinite().all() and expected.norm() > 0


@pytest.mark.skipif(os.environ.get("ERGO_BMS_DEVICE_TEST") != "1", reason="requires separate SM120 qualification")
@pytest.mark.parametrize("fmt,channels,record,header,stride", CASES)
def test_device_reader(projection, fmt, channels, record, header, stride):
    from b12x._lib.runtime_control import kernel_resolution_guard
    assert torch.cuda.get_device_capability() == (12, 0)
    program = reader.compile_ergo_bms_attention_aot(kv_cache=fmt)
    query, history, current, mirror, expected = _reader_inputs(projection, fmt, record, stride)
    pid = (1 << 31) // stride + 2
    pool = torch.empty((pid + 2, stride), dtype=torch.uint8, device="cuda")
    pool[pid].copy_(history.flatten())
    pool[pid + 1].copy_(current)
    table = torch.tensor([[pid, pid + 1]], dtype=torch.int32, device="cuda").repeat(64, 1)
    positions = torch.arange(64, 128, device="cuda")
    query = query.contiguous().cuda()
    out = torch.empty_like(query)
    stage = torch.full((3, 2, 64, channels), float("nan"), dtype=torch.bfloat16, device="cuda")
    slots = torch.empty(64, dtype=torch.int32, device="cuda")
    launch = torch.empty_like(mirror, device="cuda")
    with kernel_resolution_guard("Ergo full BMS paged attention"):
        for packed in (False, True):
            stage.fill_(float("nan"))
            launch.fill_(float("nan"))
            slots.fill_(-1 if packed else 2)
            (launch if packed else stage[2, 1]).copy_(mirror)
            # Packed pages must contain all 64 rows. Partial tails stay in staging.
            for n in ((64,) if packed else (1, 3, 64)):
                out.fill_(float("nan"))
                program.launch(query, pool, positions, table, out, stage[0, 1], slots, launch,
                               scalars=(n, 2, 2 * 64 * channels))
                actual = out[:n].float().cpu()
                assert out[n:].isnan().all()
                similarity = torch.nn.functional.cosine_similarity(actual.flatten(1), expected[:n].flatten(1))
                assert (similarity >= 0.9999).all()
                if packed:
                    assert torch.equal(actual, persistent[:n])
                elif n == 64:
                    persistent = actual
