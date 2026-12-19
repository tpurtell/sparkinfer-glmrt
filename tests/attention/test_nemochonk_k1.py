"""Private NemoChonk NoPE writer and reader against frozen K1 records."""
import pytest
import torch

from b12x.attention._shared.gqa_int_cache import integer_record_layout
from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
from b12x.integration.cuteafd._nemochonk_k1 import _compile_rows
from ..conftest import require_b12x
from .test_kv_int_quant import _make_adversarial_groups


@pytest.mark.parametrize("fmt", ("fp8", "bf16", "i8:i4m", "i4m", "i4mr", "i8:i4mr"))
def test_plain_only(fmt):
    with pytest.raises(ValueError, match="plain K1"):
        _compile_rows(fmt, gather=False, live_rows=False)


@pytest.mark.parametrize("fmt,row_bytes", (("i8", 544), ("i8:i4", 416), ("i4", 288)))
@pytest.mark.parametrize("slot_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("live_rows", (False, True))
def test_paged_k1(fmt, row_bytes, slot_dtype, live_rows):
    device = require_b12x()
    layout = integer_record_layout(1, 256, 256, fmt)
    assert layout.record_bytes == row_bytes
    # Nonconsecutive physical pages, a masked slot and an inactive positive slot.
    slots = torch.tensor([127, 0, 63, 64, -1, 17, 65, 16], dtype=slot_dtype, device=device)
    rows = slots.numel()
    count = rows - int(live_rows)
    k = _make_adversarial_groups(device, rows * 4).reshape(rows, 1, 256).contiguous()
    v = k.flip(0).contiguous()
    records = pack_gqa_record_torch(k, v, layout)
    ek, ev = unpack_gqa_record_torch(records, layout)
    cache = torch.full((128, row_bytes), 0xA5, dtype=torch.uint8, device=device)
    expected = cache.clone()
    active = (slots >= 0) & (torch.arange(rows, device=device) < count)
    expected[slots[active].long()] = records[active]
    extra = (torch.tensor([count], dtype=torch.int32, device=device),) if live_rows else ()
    write, gather = (
        _compile_rows(fmt, gather=probe, live_rows=live_rows, slot_dtype=slot_dtype)
        for probe in (False, True)
    )
    write.launch(k, v, cache, slots, *extra, scalars=(rows,))
    assert torch.equal(cache, expected)
    ko, vo = torch.full_like(k, 7), torch.full_like(v, 7)
    gather.launch(ko, vo, cache, slots, *extra, scalars=(rows,))
    for got, ref in ((ko, ek), (vo, ev)):
        assert torch.equal(got[active].view(torch.uint16), ref[active].view(torch.uint16))
        assert (got[slots < 0] == 0).all()
        assert (got[count:] == 7).all()


@pytest.mark.parametrize("fmt,row_bytes,pad", (("i8", 544, 8), ("i8:i4", 416, 10), ("i4", 288, 12)))
def test_nemochonk_k1_reference_page(fmt, row_bytes, pad):
    layout = integer_record_layout(1, 256, 256, fmt)
    k = _make_adversarial_groups(torch.device("cpu"), 64 * 4).reshape(64, 1, 256)
    records = pack_gqa_record_torch(k, k.flip(0), layout)
    assert records.shape == (64, row_bytes)
    assert layout.pad_bytes == pad
    assert (records[:, -pad:] == 0).all()
    for plane in unpack_gqa_record_torch(records, layout):
        assert plane.shape == k.shape and plane.dtype == torch.bfloat16
        assert torch.isfinite(plane).all() and plane.count_nonzero() > 0


@pytest.mark.parametrize("fmt", ("i8", "i8:i4", "i4"))
def test_mqa_stays_private(fmt):
    from b12x.integration.cuteafd.nemochonk_attn import (
        _compile_sparse_mqa, compile_nemochonk_sparse_mqa_aot,
    )

    with pytest.raises(ValueError, match="kv_format"):
        compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=128, kv_format=fmt)
    with pytest.raises(ValueError, match="64-token"):
        _compile_sparse_mqa(num_q_heads=16, max_rows=128, kv_format=fmt, page_size=32)


@pytest.mark.parametrize("heads", (8, 16, 32))
@pytest.mark.parametrize("mode", ("decode", "prefill"))
@torch.inference_mode()
def test_sparse_k1(heads, mode):
    from b12x.integration.cuteafd.nemochonk_attn import (
        _compile_sparse_mqa, compile_nemochonk_sparse_mqa_aot,
    )
    from .test_sparse_mqa import _assert_mqa_row_parity, _populate_paged_kv

    device = require_b12x()
    rows, width = 128, 2048
    source, table, _, _ = _populate_paged_kv(
        num_reqs=64, seq_lens=[2304] + [128] * 63, kv_format="bf16",
    )
    pages = len(source)
    k, v = (t.contiguous() for t in source.view(-1, 1, 512).chunk(2, dim=-1))
    q = torch.randn(rows, heads, 256, dtype=torch.bfloat16, device=device) * 2.5
    req = torch.arange(rows, dtype=torch.int32, device=device) % 64
    lengths = torch.tensor([15, 16, 17, 63, 64, 65, 128, 0] * 16, dtype=torch.int32, device=device)
    lengths[::64] = 2304
    idx = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    idx[:, :128] = torch.randperm(128, device=device, dtype=torch.int32)
    idx[::64] = torch.randperm(2304, device=device, dtype=torch.int32)[:width]
    original_idx = idx.clone()
    caps = dict(num_q_heads=heads, max_rows=rows, mode=mode, store_lse=True)
    bf16 = compile_nemochonk_sparse_mqa_aot(kv_format="bf16", **caps)
    nbytes = bf16.scratch_bytes(rows)["scratch"]
    scratch = torch.empty(max(nbytes, 16), dtype=torch.uint8, device=device)
    live = torch.empty(1, dtype=torch.int32, device=device)

    def run(program, cache, count, masked=False, single=False):
        out = torch.full_like(q, 7)
        lse = torch.full(q.shape[:2], 7., dtype=torch.float32, device=device)
        extra = (live.fill_(1 if single else count),) if masked else ()
        for r in range(rows if single else 1):
            m = 1 if single else rows
            program.launch(
                q[r:], cache, table, req[r:], idx[r:], lengths[r:], out[r:], lse[r:], scratch, *extra,
                scalars=(m, pages, *table.shape, width, 1 / 16),
            )
        assert (out[count:] == 7).all() and (lse[count:] == 7).all()
        return out[:count], lse[:count]

    slots = torch.arange(k.shape[0], dtype=torch.int32, device=device)
    for fmt in ("i8:i4", "i8", "i4"):
        layout = integer_record_layout(1, 256, 256, fmt)
        records = pack_gqa_record_torch(k, v, layout)
        cache = torch.empty_like(records)
        writer = _compile_rows(fmt, gather=False, live_rows=False)
        writer.launch(k, v, cache, slots, scalars=(len(slots),))
        assert torch.equal(cache, records)
        decoded = torch.cat(unpack_gqa_record_torch(records, layout), dim=-1).view(pages, 64, 512)
        expected, expected_lse = run(bf16, decoded, rows)
        # Independent FP32 oracle on the selected logical positions and permuted pages.
        pos = idx.clamp_min(0).long()
        physical = table[req.long()[:, None], pos // 64].long()
        keys, values = decoded[physical, pos % 64].chunk(2, dim=-1)
        valid = (idx >= 0) & (idx < lengths[:, None])
        scores = (q.float() @ keys.float().transpose(1, 2)) / 16
        scores.masked_fill_(~valid[:, None], -torch.inf)
        ref = scores.softmax(-1).nan_to_num() @ values.float()
        _assert_mqa_row_parity(expected, ref)
        ref_lse = scores.logsumexp(-1).masked_fill(~valid.any(1)[:, None], torch.inf)
        torch.testing.assert_close(expected_lse, ref_lse, rtol=0, atol=1e-4)
        for masked in (False, True):
            program = _compile_sparse_mqa(kv_format=fmt, live_rows=masked, **caps)
            assert program.geometry["row_bytes"] == writer.geometry["row_bytes"]
            assert program.scratch_bytes(rows)["scratch"] == nbytes
            for count, single in [(rows, False), (rows, True)] + ([(1, False), (65, False)] if masked else []):
                out, lse = run(program, cache, count, masked, single)
                assert torch.equal(out.view(torch.int16), expected[:count].view(torch.int16))
                assert torch.equal(lse.view(torch.int32), expected_lse[:count].view(torch.int32))
        assert torch.equal(idx, original_idx)
        assert torch.equal(cache, records)
