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
