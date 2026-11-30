"""Packed Kimi/ Kimi K3.1 rank-norm ABI and exact K2 record writer qualification."""
from dataclasses import replace

import pytest
import torch

from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
from b12x.attention._shared.mla.reference import pack_mla_kv_cache_reference
from b12x.integration.cuteafd import kimi_mla, kimi_split
from tests.attention.test_kv_int_quant import _make_adversarial_groups
from tests.conftest import require_b12x


FORMATS = (("bf16", 1152), ("fp8", 656), ("i8:bf16", 672), ("i8:i8", 608),
           ("i4:bf16", 416), ("i4:i8", 352))


@pytest.mark.parametrize("kv_cache,record_bytes", FORMATS)
@pytest.mark.parametrize("heads,eps", [(48, 1e-6), (96, 1e-5)])
def test_packed_rank_norm_cache_abi(monkeypatch, kv_cache, record_bytes, heads, eps):
    monkeypatch.setattr(kimi_mla, "compile_program", lambda launch, **kw: (launch, kw))
    g = kimi_mla.KimiMlaGeometry(heads=heads, norm_eps=eps, kv_cache=kv_cache)
    launch, abi = kimi_mla.compile_kimi_mla_packed_rank_norm_aot(g, max_rows=4096)
    assert launch.g == replace(g, heads=96)
    assert g.record_bytes == record_bytes
    assert abi["key"] == (eps, kv_cache, 4096)
    assert abi["geometry"]["kv_cache"] == kv_cache
    assert abi["geometry"]["norm_eps"] == eps
    assert [o.name for o in abi["operands"]] == ["qkv", "q_norm", "kv_norm", "slots", "q_resid", "cache"]
    cache = abi["operands"][-1]
    assert cache == kimi_mla.kimi_mla_packed_rank_norm_cache_operand(g)
    assert cache.dtype == (torch.bfloat16 if kv_cache == "bf16" else torch.uint8)
    width = 576 if kv_cache == "bf16" else record_bytes
    assert cache.shape == f"[pages,64,{width}]"
    assert cache.role == "inout" and cache.align == 16
    assert abi["operands"][3].dtype == torch.int64


def _rank_inputs(device, rows):
    # Use the established K2 edge-group generator, including constants, zeros,
    # ties and subnormal ranges, before normalizing. The remaining rows are
    # the normal deterministic rank-norm probe distribution.
    gen = torch.Generator().manual_seed(273)
    qkv = torch.randn(rows, 2112, generator=gen).bfloat16().to(device)
    groups = _make_adversarial_groups(device, 8)
    assert torch.isfinite(groups).all()
    qkv[0, 1536:2048] = groups.flatten()
    qkv[1, 1536:2048].zero_()
    q_norm = torch.randn(1536, generator=gen).bfloat16().to(device)
    kv_norm = torch.randn(512, generator=gen).bfloat16().to(device)
    return qkv, q_norm, kv_norm


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8)


@pytest.mark.parametrize("kv_cache,record_bytes", FORMATS)
@pytest.mark.parametrize("heads,eps", [(48, 1e-6), (96, 1e-5)])
def test_packed_rank_norm_exact_records_big_pid(kv_cache, record_bytes, heads, eps):
    """Actual AOT ABI, page 63→64, masked slot, byte offsets >2GiB and exact K1/K2 packing.

    Only four pages of each large pool are initialized and inspected; the high
    physical page crosses the signed-32-bit byte boundary. No model download.
    """
    device = require_b12x()
    rows = 8
    g = kimi_mla.KimiMlaGeometry(heads=heads, norm_eps=eps, kv_cache=kv_cache)
    packed = kimi_mla.compile_kimi_mla_packed_rank_norm_aot(g, max_rows=4096)
    split = kimi_split.compile_kimi_mla_rank_norm_aot(g, max_rows=4096, kv_stride=640)
    bf16_program = kimi_mla.compile_kimi_mla_packed_rank_norm_aot(replace(g, kv_cache="bf16"), max_rows=4096)
    qkv, q_norm, kv_norm = _rank_inputs(device, rows)
    qa = qkv[:, :1536].contiguous()
    kva = torch.full((rows, 640), -19.5, dtype=torch.bfloat16, device=device)
    kva[:, :576] = qkv[:, 1536:]
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    width = 576 if kv_cache == "bf16" else record_bytes
    sentinel = -123.0 if kv_cache == "bf16" else 173
    high_page = (2**31 - 1) // (64 * record_bytes) + 2
    pages = [0, 1, high_page, high_page + 1]
    assert high_page * 64 * record_bytes > 2**31 - 1
    logical_slots = [0, 63, 64, 128, 191, 192, -1, 129]
    physical_slots = [pages[s // 64] * 64 + s % 64 if s >= 0 else -1 for s in logical_slots]
    slots = torch.tensor(physical_slots, dtype=torch.int64, device=device)
    oracle_slots = torch.tensor(logical_slots, dtype=torch.int64, device=device)
    cache_a = torch.empty((high_page + 2, 64, width), dtype=dtype, device=device)
    cache_b = torch.empty_like(cache_a)
    assert cache_a.stride(0) * cache_a.element_size() == 64 * record_bytes
    for page in pages:
        cache_a[page].fill_(sentinel)
        cache_b[page].fill_(sentinel)
    bf16_cache = torch.full((4, 64, 576), -123.0, dtype=torch.bfloat16, device=device)
    expected = torch.full((4, 64, width), sentinel, dtype=dtype)
    res_a, res_b, res_ref = (torch.empty((rows, 1536), dtype=torch.bfloat16, device=device) for _ in range(3))
    scratch = torch.empty(split.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device=device)
    packed.launch(qkv, q_norm, kv_norm, slots, res_a, cache_a, scalars=(rows,))
    split.launch(qa, kva, q_norm, kv_norm, slots, res_b, cache_b, scratch, scalars=(rows,))
    bf16_program.launch(qkv, q_norm, kv_norm, oracle_slots, res_ref, bf16_cache, scalars=(rows,))
    torch.cuda.synchronize()
    assert torch.equal(_bytes(res_a), _bytes(res_b))
    assert torch.equal(_bytes(res_a), _bytes(res_ref))
    # Reuse the native BF16 normalization result to preserve the exact Kimi
    # reduction/rounding order; an independent shared K1 Torch packer supplies
    # the expected payload, scale/zero-point metadata and padded bytes.
    valid = [s for s in logical_slots if s >= 0]
    norm = bf16_cache.view(-1, 576)[valid].cpu()
    if kv_cache == "bf16":
        records = norm
    elif kv_cache == "fp8":
        records = pack_mla_kv_cache_reference(norm[:, :512], norm[:, 512:]).squeeze(1)
    else:
        records = pack_mla_record_torch(norm[:, :512], norm[:, 512:], parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64))
    expected.view(-1, width)[valid] = records
    for logical_page, physical_page in enumerate(pages):
        a = _bytes(cache_a[physical_page]).cpu()
        b = _bytes(cache_b[physical_page]).cpu()
        want = _bytes(expected[logical_page])
        assert torch.equal(a, b), (kv_cache, physical_page, "split writer mismatch")
        assert torch.equal(a, want), (kv_cache, physical_page, "reference record/padding mismatch")
    # Re-poison the pages and residuals before the smaller live launch so a
    # kernel that accidentally writes any of the seven inactive rows fails.
    for page in pages:
        cache_a[page].fill_(sentinel)
    res_a.fill_(-77)
    expected.fill_(sentinel)
    expected.view(-1, width)[logical_slots[0]] = records[0]
    packed.launch(qkv, q_norm, kv_norm, slots, res_a, cache_a, scalars=(1,))
    torch.cuda.synchronize()
    assert torch.equal(_bytes(res_a[:1]), _bytes(res_ref[:1]))
    assert (res_a[1:] == -77).all()
    for logical_page, physical_page in enumerate(pages):
        assert torch.equal(_bytes(cache_a[physical_page]).cpu(), _bytes(expected[logical_page]))
