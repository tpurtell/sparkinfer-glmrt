"""Private NoPE MQA BMS programs at page, acceptance and mask boundaries."""
import pytest
import torch

from b12x.attention._shared.gqa_int_cache import integer_record_layout
from b12x.attention._shared.kv_int_quant import (
    gqa_bms_page_layout, pack_gqa_record_torch, seal_gqa_bms_page_torch, unpack_gqa_bms_page_torch,
)
from b12x.integration.cuteafd._nemochonk_k1 import _compile_bms_writers, _compile_rows
from b12x.integration.cuteafd.nemochonk_attn import (
    _compile_sparse_mqa, compile_nemochonk_sparse_mqa_aot,
)
from ..conftest import require_b12x
from .test_gqa_bms_sealkv_i4 import _make_bms_test_kv
from .test_sparse_mqa import _assert_mqa_row_parity


@pytest.mark.parametrize("fmt", ("i4m", "i8:i4m"))
def test_bms_private(fmt):
    args = dict(num_q_heads=16, kv_format=fmt)
    with pytest.raises(ValueError, match="kv_format"):
        compile_nemochonk_sparse_mqa_aot(max_rows=64, **args)
    with pytest.raises(ValueError, match="64 rows"):
        _compile_sparse_mqa(max_rows=65, **args)
    with pytest.raises(ValueError, match="unsupported"):
        _compile_sparse_mqa(max_rows=64, num_q_heads=16, kv_format=fmt + "r")


@pytest.mark.parametrize("fmt,stride", (("i4m", 19584), ("i8:i4m", 27200)))
@torch.inference_mode()
def test_bms_pages(fmt, stride):
    device = require_b12x()
    layout = integer_record_layout(1, 256, 256, fmt)
    page = gqa_bms_page_layout(layout)
    write, seal, direct = _compile_bms_writers(fmt)
    probe = _compile_rows(fmt, gather=True, live_rows=True, slot_dtype=torch.int64)
    assert page.page_stride_bytes == probe.geometry["page_bytes"] == stride
    assert all(p.geometry["page_stride_bytes"] == stride for p in (write, seal, direct))
    pid = (1 << 31) // stride + 1
    pages = pid + 2
    pool = torch.empty((pages, stride), dtype=torch.uint8, device=device)
    pool[pid:].fill_(0xA5)
    pool[0].fill_(0xA5)
    k, v = _make_bms_test_kv(67, 1, 256, 256, device=device, include_adversarial=True)
    records = pack_gqa_record_torch(k, v, layout)
    centered = torch.cat((k, v), -1) if fmt == "i4m" else v
    stage = torch.full((2, 64, centered.size(-1)), 7, dtype=torch.bfloat16, device=device)
    slots = torch.arange(67, dtype=torch.int64, device=device) + pid * 64
    slots[64:] = torch.tensor([0, -1, (pid+1)*64], device=device)
    staging_ids = torch.ones_like(slots, dtype=torch.int32)
    live = torch.tensor([66], dtype=torch.int32, device=device)

    def check_probe():
        ko, vo = torch.full_like(k, 7), torch.full_like(v, 7)
        probe.launch(ko, vo, pool, slots, live, scalars=(67,))
        refs = [unpack_gqa_bms_page_torch(pool[i], layout) for i in (pid, 0)]
        for j, out in enumerate((ko, vo)):
            expected = torch.cat((refs[0][j], refs[1][j][:1]))
            assert torch.equal(out[:65].view(torch.int16), expected.view(torch.int16))
            assert (out[65] == 0).all() and (out[66] == 7).all()

    # Complete the first page in pieces. Until commit even row 63 is open.
    start = 0
    for end in (15, 16, 17, 63, 64):
        sl = slice(start, end)
        write.launch(k[sl], v[sl], pool, stage, slots[sl], staging_ids[sl],
                     scalars=(stage.stride(0), pages, end-start))
        split = end * layout.record_bytes
        assert torch.equal(pool[pid, :split], records[:end].flatten())
        assert (pool[pid, split:page.headers_offset] == 0xA5).all()
        assert (pool[pid, page.headers_offset:] == 0).all()
        assert torch.equal(stage[1, :end].view(torch.int16), centered[:end, 0].view(torch.int16))
        assert (stage[1, end:] == 7).all()
        start = end
    assert (pool[0] == 0xA5).all()
    # Check complete open page before committing, including a masked row.
    slots[64] = -1
    live.fill_(65)
    ko, vo = torch.full_like(k, 7), torch.full_like(v, 7)
    probe.launch(ko, vo, pool, slots, live, scalars=(67,))
    for got, expected in zip((ko, vo), unpack_gqa_bms_page_torch(pool[pid], layout)):
        assert torch.equal(got[:64].view(torch.int16), expected.view(torch.int16))
        assert (got[64] == 0).all() and (got[65:] == 7).all()
    slots[64] = 0
    live.fill_(66)
    src = torch.tensor([1, -1], dtype=torch.int32, device=device)
    dst = torch.tensor([pid, pid+1], dtype=torch.int32, device=device)
    seal.launch(stage, pool, src, dst, scalars=(stage.stride(0), pages, 2))
    sealed = seal_gqa_bms_page_torch(k[:64], v[:64], layout)
    assert torch.equal(pool[pid], sealed)
    # Reuse staging for token 65. A masked slot cannot alter staging.
    write.launch(k[64:], v[64:], pool, stage, slots[64:], staging_ids[64:],
                 scalars=(stage.stride(0), pages, 2))
    assert torch.equal(stage[1, 0], centered[64, 0])
    assert (stage[0] == 7).all()
    assert torch.equal(pool[0, :layout.record_bytes], records[64])
    assert (pool[0, layout.record_bytes:page.headers_offset] == 0xA5).all()
    assert (pool[0, page.headers_offset:] == 0).all()
    assert (pool[pid+1] == 0xA5).all()
    check_probe()
    # Direct prefill preserves the open i8 K plane and needs no staging.
    slots[:64] += 64
    staging_ids.fill_(-1)
    write.launch(k, v, pool, stage, slots, staging_ids, scalars=(0, pages, 64))
    direct.launch(centered.flatten(1), pool, src.fill_(0), dst[1:], scalars=(pages, 1))
    assert torch.equal(pool[pid+1], sealed)
    check_probe()


@pytest.mark.parametrize("heads", (8, 16, 32))
@pytest.mark.parametrize("mode", ("decode", "prefill"))
@torch.inference_mode()
def test_sparse_bms(heads, mode):
    device = require_b12x()
    rows, width = 64, 2048
    k, v = _make_bms_test_kv(128, 1, 256, 256, device=device)
    q = torch.randn(rows, heads, 256, dtype=torch.bfloat16, device=device)
    req = torch.full((rows,), 0, dtype=torch.int32, device=device)
    lengths = torch.tensor([15, 16, 17, 63, 64, 65, 81, 0] * 8, dtype=torch.int32, device=device)
    idx = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    # Spread active positions across all splits, mixing sealed and open reads.
    idx[:, ::16] = torch.randperm(128, device=device, dtype=torch.int32)
    original_idx = idx.clone()
    caps = dict(num_q_heads=heads, max_rows=rows, mode=mode, store_lse=True)
    bf16 = compile_nemochonk_sparse_mqa_aot(kv_format="bf16", **caps)
    nbytes = bf16.scratch_bytes(rows)["scratch"]
    scratch = torch.empty(max(nbytes, 16), dtype=torch.uint8, device=device)
    live = torch.tensor([63], dtype=torch.int32, device=device)

    def run(program, cache, first_pid, masked=False, single=False):
        table = torch.tensor([[first_pid, 0]], dtype=torch.int32, device=device)
        out = torch.full_like(q, 7)
        lse = torch.full(q.shape[:2], 7., dtype=torch.float32, device=device)
        count = rows - int(masked)
        extra = (live.fill_(1 if single else count),) if masked else ()
        for r in range(count if single else 1):
            program.launch(
                q[r:], cache, table, req[r:], idx[r:], lengths[r:], out[r:], lse[r:], scratch, *extra,
                scalars=(1 if single else rows, len(cache), 1, 2, width, 1 / 16),
            )
        assert (out[count:] == 7).all() and (lse[count:] == 7).all()
        return out[:count], lse[:count]

    for fmt in ("i4m", "i8:i4m"):
        layout = integer_record_layout(1, 256, 256, fmt)
        page = gqa_bms_page_layout(layout)
        pid = (1 << 31) // page.page_stride_bytes + 1
        cache = torch.empty((pid+1, page.page_stride_bytes), dtype=torch.uint8, device=device)
        sealed = seal_gqa_bms_page_torch(k[:64], v[:64], layout)
        opened = torch.full_like(sealed, 0xA5)
        opened[:17 * layout.record_bytes] = pack_gqa_record_torch(k[64:81], v[64:81], layout).flatten()
        opened[page.headers_offset:].zero_()
        cache[pid], cache[0] = sealed, opened
        decoded = torch.stack([
            torch.cat(unpack_gqa_bms_page_torch(raw, layout), dim=-1).view(64, 512)
            for raw in (opened, sealed)
        ])
        expected, expected_lse = run(bf16, decoded, 1)
        pos = idx.clamp_min(0).long()
        keys, values = decoded[1 - pos // 64, pos % 64].chunk(2, dim=-1)
        valid = (idx >= 0) & (idx < lengths[:, None])
        scores = (q.float() @ keys.float().transpose(1, 2)) / 16
        scores.masked_fill_(~valid[:, None], -torch.inf)
        ref = scores.softmax(-1).nan_to_num() @ values.float()
        _assert_mqa_row_parity(expected, ref)
        ref_lse = scores.logsumexp(-1).masked_fill(~valid.any(1)[:, None], torch.inf)
        torch.testing.assert_close(expected_lse, ref_lse, rtol=0, atol=1e-4)
        for masked in (False, True):
            program = _compile_sparse_mqa(kv_format=fmt, live_rows=masked, **caps)
            assert program.geometry["page_bytes"] == page.page_stride_bytes
            assert program.scratch_bytes(rows)["scratch"] == nbytes
            for single in (False, True):
                out, lse = run(program, cache, pid, masked, single)
                assert torch.equal(out.view(torch.int16), expected[:len(out)].view(torch.int16))
                assert torch.equal(lse.view(torch.int32), expected_lse[:len(out)].view(torch.int32))
        assert torch.equal(idx, original_idx)
        assert torch.equal(cache[pid], sealed) and torch.equal(cache[0], opened)
        del cache
