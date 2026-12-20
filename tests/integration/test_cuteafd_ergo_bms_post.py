"""Private full-only Ergo post contract. Device evidence requires a separate opt-in."""
import hashlib
import os
from pathlib import Path

import pytest
import torch

from b12x.attention._shared import kv_int_quant as q
from b12x.integration.cuteafd.ergo_attention import compile_ergo_qkv_post_aot
from b12x.integration.cuteafd.ergo_bms_post import compile_ergo_bms_post_aot
from b12x.integration.cuteafd.ergo_bms_seal import compile_ergo_bms_seal_aot
from tests._lib.offline_child import described_target_process
from tests.integration.test_cuteafd_ergo_bms_seal import CASES, _bytes, oracle


@pytest.mark.parametrize("fmt", ["i4", "i8:i4", "i4mr", "i8:i4mr", "i8_i4m", "i8", "fp8", "bf16"])
def test_refuse_unqualified_post(fmt):
    with pytest.raises(ValueError, match="i4m or i8:i4m"):
        compile_ergo_bms_post_aot(kv_cache=fmt)


def _abi(fmt, channels):
    p = compile_ergo_bms_post_aot(kv_cache=fmt)
    assert p.name == "ergo_attention_qkv_post_h64_full_" + fmt.replace(":", "_")
    assert not p.scratch and "live_rows" not in p.geometry
    for rows in (False, True):
        seal = compile_ergo_bms_seal_aot(kv_cache=fmt, from_launch_rows=rows)
        assert dict(seal.geometry, mode="post").items() <= p.geometry.items()
    assert p.geometry["rms_norm_eps"] == 1e-12
    assert [op.name for op in p.operands] == [
        "qkv", "q_weight", "k_weight", "positions", "cos", "sin", "slots", "query", "cache",
        "staging", "staging_slots", "launch_rows"]
    assert [op.align for op in p.operands] == [16, 16, 16, 8, 16, 16, 8, 16, 16, 16, 4, 16]
    assert p.abi["scalars"] == [("rows", "int32"), ("staging_slot_stride", "int64"),
                                 ("launch_rows_stride", "int64")]
    stride = 2 * 64 * channels
    p.validate_scalars((1, 64 * channels, 0))
    for rows in (1, 63, 64):
        p.validate_scalars((rows, stride, 0))
    for rows in (1, 64, 65, 2752):
        p.validate_scalars((rows, stride, channels))
    for args in ((0, stride, channels), (True, stride, 0), (65, stride, 0), (1 << 31, stride, channels),
                 (1, 64*channels - 8, 0), (1, stride-1, 0), (1, stride, channels+8), (1, stride, -1)):
        with pytest.raises(ValueError):
            p.validate_scalars(args)
    assert not torch.cuda.is_initialized()


def test_offline_post():
    with described_target_process("sm120") as pool:
        for fmt, channels, *_ in CASES:
            pool.submit(_abi, fmt, channels).result()


def _records(fmt, k, v):
    plain = q.gqa_record_layout(8, 128, 128, "i4" if fmt == "i4m" else "i8", "i4")
    return q.pack_gqa_record_torch(k, v, plain), (torch.cat((k, v), dim=1) if fmt == "i4m" else v).flatten(1)


def _expected(fmt, k, v, prefill, record, stride, n=3):
    """Resume row 63, then start a fresh physical page. Leave adjacent data poisoned."""
    packed, mirror = _records(fmt, k, v)
    page = torch.full((2, stride), 0xA5, dtype=torch.uint8)
    page[0, 63*record:64*record] = packed[0]
    if n > 1:
        page[1, :record] = packed[1]
        page[1, 64*record:].zero_()
    stage = torch.full((3, 16, 64, mirror.shape[1]), 0x5A, dtype=torch.uint16)
    launch = torch.full((3, mirror.shape[1]), 0x3C, dtype=torch.uint16)
    bits = mirror.view(torch.uint16)
    stage[2, 15, 63] = bits[0]
    if prefill:
        # Interior rows do not mirror to staging. A negative slot never writes.
        launch[:min(n, 2)] = bits[:min(n, 2)]
    elif n > 1:
        stage[1, 15, 0] = bits[1]
    return page, stage, launch


@pytest.mark.parametrize("fmt,channels,record,header,stride", CASES)
def test_pinned_open_boundary(oracle, fmt, channels, record, header, stride):
    k, v = [torch.frombuffer(bytearray(oracle[x]), dtype=torch.bfloat16).reshape(64, 8, 128) for x in ("k", "v")]
    raw = oracle[fmt.replace(":", "_") + ".row"]
    assert _bytes(_records(fmt, k, v)[0]) == raw
    for prefill in (True, False):
        pages, stage, launch = _expected(fmt, k, v, prefill, record, stride)
        assert _bytes(pages[0, 63*record:]) == raw[:record] + b"\xa5" * (4*header)
        assert _bytes(pages[1, :record]) == raw[record:2*record]
        assert not pages[1, 64*record:].any()
        for i in (0, 1):
            expected = (_bytes(k[i]) if channels == 2048 else b"") + _bytes(v[i])
            if prefill:
                assert _bytes(launch[i]) == expected
            if not prefill or i == 0:
                assert _bytes(stage[2-i, 15, (63+i) % 64]) == expected
        assert (launch[2 if prefill else 0:] == 0x3C).all()
        if prefill:
            assert (stage[1] == 0x5A).all()


@pytest.mark.skipif(os.environ.get("ERGO_BMS_DEVICE_TEST") != "1", reason="requires separate SM120 qualification")
@pytest.mark.parametrize("fmt,channels,record,header,stride", CASES)
def test_device_post(fmt, channels, record, header, stride):
    """Use the existing full BF16 post as the device RMS/NoPE reference for the same fused QKV."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from safetensors.torch import load_file
    assert torch.cuda.get_device_capability() == (12, 0)
    path = Path(os.environ["ERGO_BMS_PROJECTION"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "2650d8109b2a61694067aa1d75a222045542bb8fc603e27c997bc2b1229a1bd3")
    data = load_file(path, device="cuda")
    n = 3
    base = (data["qkv"][:n], data["q_weight"], data["k_weight"],
            torch.arange(63, 63+n, device="cuda"), None, None)
    ref = compile_ergo_qkv_post_aot(heads=64, kind="full", kv_cache="bf16")
    post = compile_ergo_bms_post_aot(kv_cache=fmt)
    query = torch.empty((n, 64, 128), dtype=torch.bfloat16, device="cuda")
    kv = torch.empty((n, 16, 128), dtype=torch.bfloat16, device="cuda")
    ref.launch(*base, torch.arange(n, device="cuda"), query, kv, scalars=(n,))
    k, v = kv.cpu().chunk(2, dim=1)
    pid = (1 << 31) // stride + 2
    pool = torch.empty((pid+3, stride), dtype=torch.uint8, device="cuda")
    slots = torch.tensor([64*pid+63, 64*(pid+1), -1], device="cuda")
    with kernel_resolution_guard("Ergo full BMS post"):
        for n, prefill in ((1, False), (3, False), (1, True), (3, True)):
            expected, stage, launch = _expected(fmt, k, v, prefill, record, stride, n)
            result = torch.full_like(query, float("nan"))
            buf = torch.full_like(stage, 0x5A, device="cuda").view(torch.bfloat16)
            rows = torch.full_like(launch, 0x3C, device="cuda").view(torch.bfloat16)
            stage_slots = torch.tensor([2, -1 if prefill else 1, 0], dtype=torch.int32, device="cuda")
            pool[pid-1:].fill_(0xA5)
            pool[0].fill_(0x5A)
            post.launch(*base, slots, result, pool, buf[0, 15:], stage_slots, rows,
                        scalars=(n, 16*64*channels, channels if prefill else 0))
            assert _bytes(result[:n]) == _bytes(query[:n])
            assert result[n:].isnan().all()
            assert _bytes(pool[pid:pid+2]) == _bytes(expected)
            assert (pool[0] == 0x5A).all() and (pool[pid-1] == 0xA5).all() and (pool[-1] == 0xA5).all()
            assert _bytes(buf) == _bytes(stage) and _bytes(rows) == _bytes(launch)
