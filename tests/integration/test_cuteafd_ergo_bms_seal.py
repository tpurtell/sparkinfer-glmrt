"""Private Ergo D128 sealer contract. Use the pinned CuteAFD ergo_bms_oracle.py vectors."""
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from b12x.attention._shared import kv_int_quant as q
from b12x.integration.cuteafd.ergo_attention import _kv_params
from b12x.integration.cuteafd.ergo_bms_seal import compile_ergo_bms_seal_aot, ergo_bms_seal_programs

ORACLE = "e24444f7606bc160b19830ac2b301251ccc009fa10220641eff06c2fdba46c23"
CASES = [("i4m", 2048, 1104, 1056, 74880), ("i8:i4m", 1024, 1632, 528, 106560)]


@pytest.mark.parametrize("fmt", ["i4", "i8:i4", "i4mr", "i8:i4mr", "i4m", "i8:i4m", "i8_i4m"])
def test_qualification_only(fmt):
    for kind in ("swa", "full"):
        for heads in (32, 64):
            with pytest.raises(ValueError):
                _kv_params(heads, kind, fmt)
    if fmt not in ("i4m", "i8:i4m"):
        with pytest.raises(ValueError):
            compile_ergo_bms_seal_aot(kv_cache=fmt, from_launch_rows=False)
    with pytest.raises(ValueError):
        compile_ergo_bms_seal_aot(kv_cache=fmt, from_launch_rows=1)


@pytest.fixture(scope="module")
def oracle():
    if "ERGO_BMS_ORACLE" not in os.environ:
        pytest.skip("needs pinned Ergo K1 vectors")
    root = Path(os.environ["ERGO_BMS_ORACLE"])
    raw = (root / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ORACLE
    files = {}
    for name, seal in json.loads(raw)["sha256"].items():
        if name.endswith(".py"):
            src = Path(__file__).resolve().parents[2] / name
            assert hashlib.sha256(src.read_bytes()).hexdigest() == seal
        else:
            data = (root / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == seal
            files[name] = data
    return files


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _inputs(oracle, fmt):
    k, v = [torch.frombuffer(bytearray(oracle[n]), dtype=torch.bfloat16).reshape(64, 8, 128)
            for n in ("k", "v")]
    mixed = fmt == "i8:i4m"
    layout = q.gqa_record_layout(8, 128, 128, "i8" if mixed else "i4m", "i4m")
    k1 = q.gqa_record_layout(8, 128, 128, "i8" if mixed else "i4", "i4")
    plain = q.pack_gqa_record_torch(k, v, k1)
    tag = fmt.replace(":", "_")
    assert _bytes(plain) == oracle[tag + ".row"]
    for plane, decoded in zip(("k", "v"), q.unpack_gqa_record_torch(plain, k1), strict=True):
        assert _bytes(decoded) == oracle[f"{tag}.row.{plane}"]
    staged = v if mixed else torch.cat((k, v), dim=1)
    return layout, plain, staged.flatten(1)


def _open_page(layout, plain, stride):
    # Poison every writable byte. Only direct K8 fields survive from the post.
    page = torch.full((stride,), 0xA5, dtype=torch.uint8)
    if layout.k_fmt == "i8":
        records = page[:plain.numel()].view_as(plain)
        for field in ("payload", "scales", "zps"):
            start = getattr(layout, f"k_{field}_offset")
            end = start + getattr(layout, f"k_{field}_bytes")
            records[:, start:end] = plain[:, start:end]
    return page


def _cpu_blocks(layout, rows, page):
    """Assemble in 16-token blocks from actual staged planes, without calling the page oracle."""
    header = q.sealkv_i4_gqa_header_layout(layout)
    records = page[:64 * layout.record_bytes].view(64, -1)
    headers = page[records.numel():].view(4, -1)
    if layout.pad_bytes:
        records[:, -layout.pad_bytes:].zero_()
    planes = ("k", "v") if layout.k_fmt == "i4m" else ("v",)
    for block, batch in enumerate(rows.split(16)):
        for name, src in zip(planes, batch.split(1024, dim=1), strict=True):
            x = q.sanitize_f32_for_kv_quant_torch(src.view(16, 8, 128))
            plane = getattr(header, name + "_plane")
            offset = getattr(header, name + "_header_offset")
            packed = q.pack_sealkv_i4_plane_torch(q.bms_mean16_torch(x, dim=0), plane)
            headers[block, offset:offset+packed.numel()].copy_(packed)
            residual = x - q.unpack_sealkv_i4_plane_torch(packed, plane)
            spans = {k: getattr(layout, f"{name}_{k}") for k in (
                "payload_offset", "payload_bytes", "scales_offset", "scales_bytes", "zps_offset", "zps_bytes")}
            q._pack_gqa_plane_into_torch(residual, records[16*block:16*(block+1)],
                                         fmt="i4", kv_heads=8, head_dim=128, **spans)


def _program(fmt, rows, channels, record, header, stride):
    programs = ergo_bms_seal_programs()
    assert len(programs) == 4
    name = "ergo_bms_seal" + ("_from" if rows else "") + "_kv_" + fmt.replace(":", "_")
    p = programs[name]()
    assert p.name == name and not p.scratch
    mode = "launch_rows" if rows else "staging"
    assert p.geometry == dict(kv_heads=8, k_dim=128, v_dim=128, kv_format=fmt, kv_cache=fmt,
                              bms_version=1, kv_bms_page_version=1, page_rows=64, block_rows=16,
                              record_bytes=record, header_bytes=header, page_stride_bytes=stride,
                              staging_channels=channels, staging_row_bytes=2*channels, mode=mode)
    assert p.abi["pointers"] == [
        (mode, "bfloat16", f"[rows,{channels}]" if rows else f"[staging_slots,64,{channels}]", "in"),
        ("kv_cache", "uint8", f"[pages,{stride}]", "inout"),
        ("token_starts" if rows else "source_slots", "int32", "[count]", "in"),
        ("page_ids", "int32", "[count]", "in")]
    assert [o.align for o in p.operands] == [16, 16, 4, 4]
    assert p.abi["scalars"] == ([] if rows else [("staging_slot_stride", "int64")]) + [
        ("num_pages", "int64"), ("count", "int32")]
    return p


def _buffers(oracle, fmt, channels, stride, rows, device):
    layout, plain, staged = _inputs(oracle, fmt)
    # Three packed waves, or slot 2 at full-history layer 15 out of 16.
    slot_stride = 16 * 64 * channels
    index = 8256 - 64 if rows else 2
    source = torch.empty((8256 if rows else 3 * 16 * 64, channels), dtype=torch.bfloat16, device=device)
    if not rows:
        source = source[15*64:]
    start = index if rows else index * 16 * 64
    source[start:start+64].copy_(staged)
    pid = (1 << 31) // stride + 2
    assert pid * stride > 1 << 31
    # Back the first rejected page with a canary, outside the advertised capacity.
    backing = torch.empty((pid + 3, stride), dtype=torch.uint8, device=device)
    backing[-1].fill_(0x69)
    pool = backing[:-1]
    pool[0].fill_(0x5A)
    pool[pid-1:pid+2].fill_(0x3C)
    pool[pid].copy_(_open_page(layout, plain, stride))
    src_ids = torch.tensor([index, -1, index, index], dtype=torch.int32, device=device)
    page_ids = torch.tensor([pid, pid+1, -1, len(pool)], dtype=torch.int32, device=device)
    return layout, (source, pool, src_ids, page_ids), backing[-1], (() if rows else (slot_stride,)) + (len(pool), 4)


def _check(oracle, fmt, layout, pool, guard):
    assert (guard == 0x69).all()
    page = pool[-2].cpu()
    assert (pool[0] == 0x5A).all() and (pool[-1] == 0x3C).all() and (pool[-3] == 0x3C).all()
    tag = fmt.replace(":", "_")
    assert _bytes(page) == oracle[tag + ".page"]
    for plane, decoded in zip(("k", "v"), q.unpack_gqa_bms_page_torch(page, layout), strict=True):
        assert _bytes(decoded) == oracle[f"{tag}.page.{plane}"]


def _offline_contract(fmt, rows, channels, record, header, stride, scalars):
    p = _program(fmt, rows, channels, record, header, stride)
    p.validate_scalars(scalars)
    p.validate_scalars((0, 0) if rows else (0, 0, 0))
    with pytest.raises(ValueError):
        p.validate_scalars((*scalars[:-1], -1))
    if not rows:
        for bad in (0, 64*channels - 8, 64*channels + 1):
            with pytest.raises(ValueError):
                p.validate_scalars((bad, *scalars[1:]))
    assert not torch.cuda.is_initialized()
    return p.name


@pytest.fixture(scope="module")
def compiler(oracle):
    from tests._lib.offline_child import described_target_process
    with described_target_process("sm120") as executor:
        yield executor


@pytest.mark.parametrize("fmt,channels,record,header,stride", CASES)
@pytest.mark.parametrize("rows", [False, True])
def test_pinned_cpu_layout(oracle, compiler, fmt, channels, record, header, stride, rows):
    """Check the byte layout and ABI on CPU. The device kernel is not launched."""
    layout, (source, pool, indices, pages), guard, scalars = _buffers(oracle, fmt, channels, stride, rows, "cpu")
    name = compiler.submit(_offline_contract, fmt, rows, channels, record, header, stride, scalars).result()
    for idx, pid in zip(indices.tolist(), pages.tolist(), strict=True):
        if idx < 0 or not 0 <= pid < len(pool):
            continue
        start = idx if rows else idx * scalars[0] // channels
        _cpu_blocks(layout, source[start:start+64], pool[pid])
    _check(oracle, fmt, layout, pool, guard)
    print(name, "CPU exact", hashlib.sha256(_bytes(pool[-2])).hexdigest(), "byte offset", pages[0].item()*stride)


@pytest.mark.skipif(os.environ.get("ERGO_BMS_DEVICE_TEST") != "1", reason="requires separate SM120 qualification")
@pytest.mark.parametrize("fmt,channels,record,header,stride", CASES)
@pytest.mark.parametrize("rows", [False, True])
def test_device_seal(oracle, fmt, channels, record, header, stride, rows):
    from b12x._lib.runtime_control import kernel_resolution_guard
    assert torch.cuda.get_device_capability() == (12, 0)
    p = _program(fmt, rows, channels, record, header, stride)
    layout, args, guard, scalars = _buffers(oracle, fmt, channels, stride, rows, "cuda")
    source, pool, _, _ = args
    original = pool[-2].clone()
    with kernel_resolution_guard("Ergo TP1 BMS seal"):
        for count in (0, 1, 4):
            pool[-2].copy_(original)
            p.launch(*args, scalars=(*scalars[:-1], count))
            if count:
                _check(oracle, fmt, layout, pool, guard)
            else:
                assert torch.equal(original, pool[-2])
            assert _bytes(source[-64:]) == _bytes(_inputs(oracle, fmt)[2])
