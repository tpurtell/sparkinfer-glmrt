"""BMS page bytes, physical page addressing, native attention and graph replays."""

import pytest
import torch

from b12x.attention._shared import kv_int_quant as k1
from b12x.attention._shared.mla.bms import mla_bms_page_stride
from b12x.integration.cuteafd.mla_bms import (
    compile_mla_bms_open_write_aot,
    compile_mla_bms_seal_aot,
    compile_mla_bms_seal_from_launch_rows_aot,
)
from tests.attention.test_kv_int_quant import _make_adversarial_groups


def _seal_oracle(latent, rope, layout):
    blocks = k1.sanitize_f32_for_kv_quant_torch(latent).view(4, 16, 512)
    sums = blocks * 0.0625
    for _ in range(4):
        sums = sums[:, ::2] + sums[:, 1::2]
    mean = sums.squeeze(1)
    maximum = mean.abs().amax(dim=1, keepdim=True)
    raw = k1._div_rn_f32_torch(maximum, 7)
    scales = k1.f32_to_fp16_rp_torch(raw.clamp(k1.KV_FP16_MIN_SUBNORMAL, k1.KV_FP16_MAX))
    scales = torch.where(maximum == 0, 0, scales)
    divisor = torch.where(maximum == 0, 1, scales.float())
    signed = (mean / divisor).clamp(-7, 7).round().to(torch.int32)
    mu = signed.float() * scales.float()
    residual = (blocks - mu[:, None]).reshape(64, 512)
    records = k1.pack_mla_record_torch(residual, rope, layout)
    headers = torch.zeros((4, 272), device=latent.device, dtype=torch.uint8)
    headers[:, :256] = ((signed[:, ::2] & 15) | ((signed[:, 1::2] & 15) << 4)).to(torch.uint8)
    headers[:, 256:258] = scales.contiguous().view(torch.uint8)
    return records, headers, mu


@pytest.mark.parametrize("rope_fmt", (None, "bf16", "i8"))
def test_reference_matches_shared_codec(rope_fmt):
    groups = _make_adversarial_groups(torch.device("cpu"), 64 * 8)
    latent = groups.reshape(64, 512)
    rope = groups[:64] if rope_fmt is not None else None
    records, headers, _ = _seal_oracle(latent, rope, k1.mla_record_layout("i4", rope_fmt))
    expected = k1.seal_mla_bms_page_torch(latent, rope, k1.mla_record_layout("i4m", rope_fmt))
    assert torch.equal(torch.cat((records.flatten(), headers.flatten())), expected)


def test_reference_extreme_and_zero_headers():
    # The established K1 adversarial set includes both BF16 extrema in group 8,
    # plus constant zeros and NaNs. Repeat these actual inputs along token rows.
    groups = _make_adversarial_groups(torch.device("cpu"), 14)
    latent = groups[[8, 8, 8, 8, 8, 8, 8, 8]].reshape(1, 512).repeat(64, 1)
    latent[16:32] = groups[0].repeat(8)
    _, headers, mean = _seal_oracle(latent, None, k1.mla_record_layout("i4", None))
    assert headers[0, 0].item() == 0x79
    assert headers[0, 256:258].tolist() == [255, 123]
    assert torch.count_nonzero(headers[1]) == 0
    assert not torch.signbit(mean[1]).any()


def _assert_records_equal(actual, expected, layout, *, origin):
    mismatch = (actual != expected).nonzero()
    if not mismatch.numel():
        return
    row, offset = mismatch[0].tolist()
    regions = ("latent_payload", "rope_payload", "latent_scales", "rope_meta_gap",
               "rope_meta", "latent_zps")
    field = next((name for name in regions
                  if getattr(layout, name + "_offset") <= offset <
                  getattr(layout, name + "_offset") + getattr(layout, name + "_bytes")), "padding")
    pytest.fail(f"{origin}: {len(mismatch)} differing bytes; first row={row} byte={offset} "
                f"page_offset={row * layout.record_bytes + offset} field={field} "
                f"actual=0x{actual[row, offset].item():02x} expected=0x{expected[row, offset].item():02x}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rope_fmt,high_pid", [(None, False), ("bf16", False), ("i8", True)])
def test_native_open_seal_and_page_reuse(rope_fmt, high_pid):
    device = torch.device("cuda")
    lay = k1.mla_record_layout("i4", rope_fmt)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    page = (1 << 32) // stride + 1 if high_pid else 2
    pool = torch.empty((page + 1, stride), dtype=torch.uint8, device=device)
    pool[page].fill_(255)
    groups = _make_adversarial_groups(device, 64 * 8)
    latent = groups.reshape(64, 512)
    rope = groups[:64].contiguous() if rope_fmt is not None else None
    staging = torch.empty((3, 64, 512), device=device, dtype=torch.bfloat16)
    slots = torch.arange(page * 64, page * 64 + 64, device=device, dtype=torch.int64)
    source = torch.full((64,), 1, device=device, dtype=torch.int32)
    pids = torch.tensor([page], device=device, dtype=torch.int32)
    writer = compile_mla_bms_open_write_aot(rope_fmt)
    seal = compile_mla_bms_seal_aot(rope_fmt)
    seal_launch = compile_mla_bms_seal_from_launch_rows_aot(rope_fmt)
    num_pages = page + 1
    writer.launch(latent, rope, pool, staging, slots, source, scalars=(64 * 512, num_pages, 64))
    token_bytes = 64 * lay.record_bytes
    oracle = k1.pack_mla_record_torch(latent, rope, lay)
    if rope_fmt == "bf16":
        native = torch.empty((1, 64, lay.record_bytes), dtype=torch.uint8, device=device)
        k1.pack_mla_int_kv(latent, rope, native, torch.arange(64, device=device), lay)
        _assert_records_equal(native[0], oracle, lay, origin="K1 writer vs Torch")
    _assert_records_equal(pool[page, :token_bytes].view(64, -1), oracle, lay, origin="BMS open vs Torch")
    assert torch.count_nonzero(pool[page, token_bytes:]) == 0
    assert torch.equal(staging[1].view(torch.int16), latent.view(torch.int16))
    seal.launch(staging, pool, source, pids, scalars=(64 * 512, num_pages, 1))
    records, headers, _ = _seal_oracle(latent, rope, lay)
    expected = torch.cat((records.flatten(), headers.flatten()))
    assert torch.equal(expected, k1.seal_mla_bms_page_torch(latent, rope, k1.mla_record_layout("i4m", rope_fmt)))
    assert torch.equal(pool[page], expected)
    # Option (a) BmsLaunchRows seal produces byte-identical pages (RFC #402 G2) with staging=None on open_write.
    pool[page].fill_(255)
    no_stage = torch.full((64,), -1, device=device, dtype=torch.int32)
    writer.launch(latent, rope, pool, None, slots, no_stage, scalars=(0, num_pages, 64))
    assert torch.count_nonzero(pool[page, token_bytes:]) == 0
    starts = torch.tensor([0], device=device, dtype=torch.int32)
    seal_launch.launch(latent, pool, starts, pids, scalars=(num_pages, 1))
    assert torch.equal(pool[page], expected)
    # Row zero of the next owner also resets a previously sealed physical page.
    writer.launch(latent, rope, pool, staging, slots, source, scalars=(64 * 512, num_pages, 1))
    assert torch.count_nonzero(pool[page, token_bytes:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode,rows", [("decode", 1), ("verify", 8), ("extend", 8)])
def test_native_fold_and_replay(mode, rows):
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
    from tests.integration.test_cuteafd_kimi_int_extend_range import _inputs
    from tests.integration.test_cuteafd_mla_k2_int_bf16 import _rel_rmse

    fmt = "i4:i8"
    q, k1_cache, table, lengths, cu = _inputs(fmt, "control")
    q, cu = q[:rows], cu.clone()
    cu[-1] = rows
    lay = k1.mla_record_layout("i4", "i8")
    geom = KimiMlaGeometry(kv_cache=fmt)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    pages = k1_cache.shape[0]
    token_bytes = 64 * lay.record_bytes
    pool = torch.zeros((pages, stride), device=q.device, dtype=torch.uint8)
    pool[:, :token_bytes] = k1_cache.reshape(pages, -1)
    out = torch.empty_like(q[..., :512].contiguous())
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
    k1_reader, bms_reader = [
        compile_kimi_dense_mla_aot(geom, max_rows=8, max_context=256, mode=mode, bms=bms)
        for bms in (False, True)
    ]
    scratch = torch.empty(max(16, bms_reader.scratch["scratch"](8)), dtype=torch.uint8, device=q.device)
    def run(program, cache):
        program.launch(q, cache, table, lengths, cu, out, lse, scratch, scalars=(rows, 1, 4, program.geometry["num_splits"]))
    run(k1_reader, k1_cache)
    expected, expected_lse = out.clone(), lse.clone()
    run(bms_reader, pool)
    assert torch.equal(out, expected) and torch.equal(lse, expected_lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(bms_reader, pool)

    # Replay the same captured attention after sealing each of three complete
    # logical pages, keeping the current partial page in its original open state.
    logical = table[0].tolist()
    full_kv = []
    for rec in k1_cache:
        c, r = k1.unpack_mla_record_torch(rec, lay)
        full_kv.append(torch.cat((c, r), dim=1).float())
    for pid in logical[:3]:
        c, r = k1.unpack_mla_record_torch(k1_cache[pid], lay)
        rec, hdr, mean = _seal_oracle(c, r, lay)
        pool[pid] = torch.cat((rec.flatten(), hdr.flatten()))
        residual, rope = k1.unpack_mla_record_torch(rec, lay)
        full_kv[pid] = torch.cat((residual.float() + mean.repeat_interleave(16, dim=0), rope.float()), dim=1)
        run(bms_reader, pool)
        eager, eager_lse = out.clone(), lse.clone()
        graph.replay()
        assert torch.equal(out, eager) and torch.equal(lse, eager_lse)
        kv = torch.cat([full_kv[p] for p in logical])[:int(lengths.item())]
        for t in range(rows):
            visible = kv[:len(kv) - rows + t + 1]
            score = (q[t].float() @ visible.T) * geom.softmax_scale
            oracle = score.softmax(dim=-1) @ visible[:, :512]
            assert _rel_rmse(out[t].float(), oracle) < 0.008


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fold_physical_page_past_four_gib():
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
    from tests.integration.test_cuteafd_kimi_int_extend_range import _inputs

    fmt = "i4:i8"
    q, records, _, _, _ = _inputs(fmt, "control")
    q = q[:1]
    lay = k1.mla_record_layout("i4", "i8")
    stride = mla_bms_page_stride(64, lay.record_bytes)
    high = (1 << 32) // stride + 1
    cache = torch.empty((high + 1, stride), device=q.device, dtype=torch.uint8)
    latent, rope = k1.unpack_mla_record_torch(records[0], lay)
    rec, hdr, _ = _seal_oracle(latent, rope, lay)
    cache[0] = torch.cat((rec.flatten(), hdr.flatten()))
    cache[high].copy_(cache[0])
    geom = KimiMlaGeometry(kv_cache=fmt)
    table = torch.tensor([0], device=q.device, dtype=torch.int32)
    lengths = torch.tensor([64], device=q.device, dtype=torch.int32)
    cu = torch.tensor([0, 1], device=q.device, dtype=torch.int32)
    output = torch.empty((1, geom.heads, 512), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((1, geom.heads), device=q.device)
    for mode in ("decode", "extend"):
        prog = compile_kimi_dense_mla_aot(geom, max_rows=1, max_context=64, mode=mode, bms=True)
        scratch = torch.empty(max(16, prog.scratch_bytes(1)["scratch"]), dtype=torch.uint8, device=q.device)
        table.fill_(0)
        prog.launch(q, cache, table, lengths, cu, output, lse, scratch, scalars=(1, 1, 1, 1))
        expected, expected_lse = output.clone(), lse.clone()
        assert torch.isfinite(expected).all() and expected.abs().max() > 0
        table.fill_(high)
        prog.launch(q, cache, table, lengths, cu, output, lse, scratch, scalars=(1, 1, 1, 1))
        assert torch.equal(expected, output) and torch.equal(expected_lse, lse)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_spec_decode_invariance_and_frozen_resolution():
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
    from tests.integration.test_cuteafd_kimi_int_extend_range import _inputs

    fmt = "i4:i8"
    q_base, k1_cache, table, lengths, _ = _inputs(fmt, "control")
    lay = k1.mla_record_layout("i4", "i8")
    geom = KimiMlaGeometry(kv_cache=fmt)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    pages = k1_cache.shape[0]
    token_bytes = 64 * lay.record_bytes
    pool = torch.zeros((pages, stride), device=q_base.device, dtype=torch.uint8)
    pool[:, :token_bytes] = k1_cache.reshape(pages, -1)
    for pid in table[0].tolist()[:3]:
        c, r = k1.unpack_mla_record_torch(k1_cache[pid], lay)
        rec, hdr, _ = _seal_oracle(c, r, lay)
        pool[pid] = torch.cat((rec.flatten(), hdr.flatten()))
    q64 = q_base.repeat(8, 1, 1)[:64].contiguous()
    p_dec = compile_kimi_dense_mla_aot(geom, max_rows=1, max_context=256, mode="decode", bms=True)
    p_ver = compile_kimi_dense_mla_aot(geom, max_rows=64, max_context=256, mode="verify", bms=True)
    scratch = torch.empty(max(16, p_ver.scratch_bytes(64)["scratch"]), dtype=torch.uint8, device=q64.device)
    ref_out = torch.empty((1, geom.heads, 512), dtype=torch.bfloat16, device=q64.device)
    ref_lse = torch.empty((1, geom.heads), device=q64.device)
    cu1 = torch.tensor([0, 1], dtype=torch.int32, device=q64.device)
    p_dec.launch(q64[-1:], pool, table, lengths, cu1, ref_out, ref_lse, scratch,
                 scalars=(1, 1, pages, p_dec.geometry["num_splits"]))
    with kernel_resolution_guard("bms_spec_decode_invariance"):
        for rows in (1, 2, 4, 8, 16, 32, 64):
            cu = torch.tensor([0, rows], dtype=torch.int32, device=q64.device)
            out = torch.empty((rows, geom.heads, 512), dtype=torch.bfloat16, device=q64.device)
            lse = torch.empty((rows, geom.heads), device=q64.device)
            p_ver.launch(q64[-rows:], pool, table, lengths, cu, out, lse, scratch,
                         scalars=(rows, 1, pages, p_ver.geometry["num_splits"]))
            assert torch.equal(out[-1:], ref_out) and torch.equal(lse[-1:], ref_lse)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ("i4:i8", "i4:bf16"))
def test_odd_chunks_partial_tail_and_bf16_rope(fmt):
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
    from tests.integration.test_cuteafd_kimi_int_extend_range import _inputs
    from tests.integration.test_cuteafd_mla_k2_int_bf16 import _rel_rmse

    rope_fmt = fmt.split(":")[1]
    q_base, k1_cache, table, _, _ = _inputs(fmt, "control")
    lay = k1.mla_record_layout("i4", rope_fmt)
    geom = KimiMlaGeometry(kv_cache=fmt)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    pages = 3
    token_bytes = 64 * lay.record_bytes
    pool = torch.zeros((pages, stride), device=q_base.device, dtype=torch.uint8)
    pool[:, :token_bytes] = k1_cache[:pages].reshape(pages, -1)
    tbl3 = torch.arange(pages, device=q_base.device, dtype=torch.int32).view(1, pages)
    # Odd chunk count with partial tail (175 = 2*64 + 47) exercises 3-slot ring buffer + odd-chunk Q*mu pairing.
    n_tail = 175
    lengths = torch.tensor([n_tail], device=q_base.device, dtype=torch.int32)
    rows = 4
    q = q_base[:rows].contiguous()
    cu = torch.tensor([0, rows], device=q_base.device, dtype=torch.int32)
    out = torch.empty((rows, geom.heads, 512), dtype=torch.bfloat16, device=q_base.device)
    lse = torch.empty((rows, geom.heads), device=q_base.device, dtype=torch.float32)

    for mode in ("decode", "extend"):
        m_rows = 1 if mode == "decode" else rows
        qm = q[:m_rows].contiguous()
        cum = torch.tensor([0, m_rows], device=q_base.device, dtype=torch.int32)
        om = out[:m_rows]
        lm = lse[:m_rows]
        k1_prog = compile_kimi_dense_mla_aot(geom, max_rows=m_rows, max_context=pages * 64, mode=mode, bms=False)
        bms_prog = compile_kimi_dense_mla_aot(geom, max_rows=m_rows, max_context=pages * 64, mode=mode, bms=True)
        scratch = torch.empty(max(16, bms_prog.scratch_bytes(m_rows)["scratch"]), dtype=torch.uint8, device=q_base.device)
        k1_prog.launch(qm, k1_cache[:pages].contiguous(), tbl3, lengths, cum, om, lm, scratch,
                       scalars=(m_rows, 1, pages, k1_prog.geometry["num_splits"]))
        k1_o, k1_l = om.clone(), lm.clone()
        bms_prog.launch(qm, pool, tbl3, lengths, cum, om, lm, scratch,
                        scalars=(m_rows, 1, pages, bms_prog.geometry["num_splits"]))
        assert torch.equal(om, k1_o) and torch.equal(lm, k1_l)

    full_kv = []
    for pid in range(pages):
        c, r = k1.unpack_mla_record_torch(k1_cache[pid], lay)
        if pid < 2:
            rec, hdr, mean = _seal_oracle(c, r, lay)
            pool[pid] = torch.cat((rec.flatten(), hdr.flatten()))
            res, rope = k1.unpack_mla_record_torch(rec, lay)
            full_kv.append(torch.cat((res.float() + mean.repeat_interleave(16, dim=0), rope.float()), dim=1))
        else:
            full_kv.append(torch.cat((c, r), dim=1).float())
    kv = torch.cat([full_kv[p] for p in tbl3[0].tolist()])[:n_tail]
    for mode in ("decode", "extend"):
        m_rows = 1 if mode == "decode" else rows
        qm = q[:m_rows].contiguous()
        cum = torch.tensor([0, m_rows], device=q_base.device, dtype=torch.int32)
        om = out[:m_rows]
        lm = lse[:m_rows]
        bms_prog = compile_kimi_dense_mla_aot(geom, max_rows=m_rows, max_context=pages * 64, mode=mode, bms=True)
        scratch = torch.empty(max(16, bms_prog.scratch_bytes(m_rows)["scratch"]), dtype=torch.uint8, device=q_base.device)
        bms_prog.launch(qm, pool, tbl3, lengths, cum, om, lm, scratch,
                        scalars=(m_rows, 1, pages, bms_prog.geometry["num_splits"]))
        for t in range(m_rows):
            visible = kv[: n_tail - m_rows + t + 1]
            oracle = ((qm[t].float() @ visible.T) * geom.softmax_scale).softmax(dim=-1) @ visible[:, :512]
            assert _rel_rmse(om[t].float(), oracle) < 0.008
