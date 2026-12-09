"""CPU contracts and deferred hardware gates for actual LFM3 D128 RHT+BMS."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.gqa_bms_rht128 import (
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import integer_page_layout, integer_record_layout
from b12x.attention._shared.kv_int_quant import (
    pack_gqa_record_torch,
    seal_gqa_bms_page_torch,
    unpack_gqa_bms_page_torch,
)
from b12x.attention._shared.rht128 import (
    rht128_fp32_emulate,
    rht128_reference,
    rht128_seed,
    rht128_sign_words,
    rht128_signs,
)
from b12x.integration.cuteafd import lfm3, lfm3_rht128
from .test_cuteafd_lfm3_cpu import _apply_lfm3_split_half_rope, _lfm3_rms_norm_bf16_ref
from .test_cuteafd_mimo_gqa_bms import _make_biased, _make_lfm3_cos_sin


def _capture(launch, **kw):
    return SimpleNamespace(launch=launch, **kw)


def _check_sig(record):
    assert list(inspect.signature(record.launch.__call__).parameters) == (
        [o.name for o in record.operands] + [s.name for s in record.scalars] + ["stream"]
    )


@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("kv_format", ["i4mr", "i8:i4mr"])
@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("live_rows", [False, True])
def test_lfm3_rht_native_geometry_and_fail_closed(monkeypatch, kv_heads, kv_format, with_gate, live_rows):
    monkeypatch.setattr(lfm3_rht128, "compile_program", _capture)
    monkeypatch.setattr(lfm3, "compile_program", _capture)
    fmt = rotated_bms_base_format(kv_format, 128, 128)
    rotates_k = rotated_bms_rotates_k(kv_format)
    base_post = lfm3.compile_qkv_post(
        kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=with_gate, live_rows=live_rows
    )
    post = lfm3_rht128.compile_lfm3_rht128_post_aot(
        kv_heads=kv_heads, kv_format=kv_format, max_rows=64, with_gate=with_gate, live_rows=live_rows
    )
    base_attention = (lfm3.compile_gqa_gated if with_gate else lfm3.compile_gqa)(
        kv_heads=kv_heads, fmt=fmt, max_rows=64, max_splits=32, live_rows=live_rows
    )
    attn = lfm3_rht128.compile_lfm3_rht128_gqa_aot(
        kv_heads=kv_heads, kv_format=kv_format, max_rows=64, max_splits=32,
        with_gate=with_gate, live_rows=live_rows,
    )
    for r in (post, attn):
        _check_sig(r)
        assert r.geometry["kv_format"] == kv_format
        assert r.geometry["base_layout"] == fmt
        op_names = [o.name for o in r.operands]
        assert "live" not in op_names
        if live_rows:
            assert r.geometry["live_rows"] is True
            assert op_names[-1] == "live_rows_ptr"
        else:
            assert "live_rows" not in r.geometry
            assert "live_rows_ptr" not in op_names

    post_names = [o.name for o in post.operands]
    if rotates_k:
        assert "k_signs" in post_names and "v_signs" in post_names
    else:
        # V-only i8:i4mr omits k_signs completely.
        assert "k_signs" not in post_names and "v_signs" in post_names

    if with_gate and not live_rows:
        assert len(post.operands) == (15 if rotates_k else 14)
        assert len(attn.operands) == 8

    for f in ("head_dim", "record_bytes", "staging_channels", "staging_row_bytes", "page_stride_bytes", "header_bytes"):
        assert post.geometry[f] == base_post.geometry[f]
    for f in ("head_dim", "record_bytes", "page_stride_bytes", "split_row_capacity", "max_splits", "header_bytes"):
        assert attn.geometry[f] == base_attention.geometry[f]
    # Actual native reader, not another selected-position/padded route.
    base_attn_obj = base_attention.launch.inner.attention if live_rows else base_attention.launch.attention
    assert attn.launch.attention.key() == base_attn_obj.key()
    for rows in (1, 2, 4, 8, 16, 32, 64):
        assert attn.scratch["scratch"](rows) == base_attention.scratch["scratch"](rows)
        for splits in (1, 2, 4, 8, 16, 32):
            if rows * splits <= 64:
                attn.validate_scalars((rows, 0, splits))
            else:
                with pytest.raises(ValueError, match="split-row capacity"):
                    attn.validate_scalars((rows, 0, splits))
    with pytest.raises(ValueError):
        attn.validate_scalars((65, 0, 1))
    with pytest.raises(ValueError):
        attn.validate_scalars((1, 0, 33))
    # Public routes still refuse the rotated labels, including SWA.
    for sliding in (False, True):
        with pytest.raises(ValueError, match="rotated"):
            lfm3.compile_gqa(kv_heads=kv_heads, fmt=kv_format, max_rows=64, sliding=sliding)
    with pytest.raises(ValueError):
        lfm3_rht128.compile_lfm3_rht128_post_aot(kv_heads=kv_heads, kv_format=fmt, max_rows=64)


def _make_fixture(kv_heads, device):
    heads = 4 * kv_heads
    src = _make_biased((64, (heads + 2 * kv_heads) * 128 + heads), device=device, seed=21 + kv_heads)
    # Same seed and gamma generator as the existing LFM3 BMS E2E test.
    gen = torch.Generator(device=device).manual_seed(41300 + kv_heads)
    qw = (torch.randn(128, device=device, generator=gen) * 0.2 + 1.0).bfloat16()
    kw = (torch.randn(128, device=device, generator=gen) * 0.2 + 1.0).bfloat16()
    cos, sin = _make_lfm3_cos_sin(64, device=device)
    pos = torch.arange(64, device=device, dtype=torch.int64)
    return src, qw, kw, cos, sin, pos


def _signs():
    return tuple(rht128_signs(128, rht128_seed(3, r)) for r in ("k", "v"))


def _rot(x, signs):
    return rht128_fp32_emulate(x, signs, layout="strided32").to(torch.bfloat16)


def _split_reference(q, k, v, position, splits):
    """CPU independent FP32 split partials; BF16 probabilities, sequential merge.

    Native online softmax is a separate device approximation; this oracle
    exercises the RHT/normalization/gate order, not a bitwise device claim.
    """
    heads = q.shape[0]
    if position < 0:
        return torch.full_like(q, 0, dtype=torch.float32)
    qf = q.float()
    keys = k[: position + 1].float().repeat_interleave(heads // k.shape[1], dim=1)
    values = v[: position + 1].float().repeat_interleave(heads // v.shape[1], dim=1)
    partials = []
    lses = []
    for ks, vs in zip(torch.tensor_split(keys, splits, dim=0), torch.tensor_split(values, splits, dim=0)):
        if not ks.shape[0]:
            continue
        score = torch.einsum("hd,shd->hs", qf, ks) * 128**-0.5
        lses.append(torch.logsumexp(score, dim=-1))
        prob = torch.softmax(score, dim=-1).to(torch.bfloat16).float()
        partials.append(torch.einsum("hs,shd->hd", prob, vs))
    top = torch.stack(lses).amax(0)
    total = torch.full_like(top, 0)
    acc = torch.full_like(partials[0], 0)
    for u, lse in zip(partials, lses):
        weight = torch.exp2((lse - top) * 1.4426950408889634)
        total = total + weight
        acc = acc + weight[:, None] * u
    return acc / total[:, None]


def _finish_o(o, vs, gate):
    original = rht128_fp32_emulate(o, vs, inverse=True, layout="strided32")
    out = original.to(torch.bfloat16)
    return (
        out
        if gate is None
        else (out.float() * torch.sigmoid(gate.float()).bfloat16().float()[..., None]).bfloat16()
    )


@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("kv_format", ["i4mr", "i8:i4mr"])
def test_lfm3_post_rope_and_split_merge_cpu(kv_heads, kv_format):
    heads = 4 * kv_heads
    src, qw, kw, cos, sin, pos = _make_fixture(kv_heads, torch.device("cpu"))
    q, k, v, gate = src.split((heads * 128, kv_heads * 128, kv_heads * 128, heads), dim=1)
    q = q.reshape(64, heads, 128)
    k = k.reshape(64, kv_heads, 128)
    v = v.reshape(64, kv_heads, 128)
    q = _apply_lfm3_split_half_rope(_lfm3_rms_norm_bf16_ref(q, qw), cos, sin, pos, 32)
    k = _apply_lfm3_split_half_rope(_lfm3_rms_norm_bf16_ref(k, kw), cos, sin, pos, 32)
    ks, vs = _signs()
    rotates_k = rotated_bms_rotates_k(kv_format)
    qr = _rot(q, ks) if rotates_k else q
    kr = _rot(k, ks) if rotates_k else k
    vr = _rot(v, vs)
    fmt = rotated_bms_base_format(kv_format, 128, 128)
    layout = integer_record_layout(kv_heads, 128, 128, fmt)
    page = integer_page_layout(kv_heads, 128, 128, fmt)
    open_records = pack_gqa_record_torch(kr, vr, layout)
    open_page = torch.cat(
        (
            open_records.flatten(),
            torch.full((page.page_stride_bytes - open_records.numel(),), 0, dtype=torch.uint8),
        )
    )
    sealed = seal_gqa_bms_page_torch(kr, vr, layout)
    for n in (1, 3, 15, 16, 17, 63):
        assert torch.equal((_rot(q[:n], ks) if rotates_k else q[:n]), qr[:n])
        assert torch.equal((_rot(k[:n], ks) if rotates_k else k[:n]), kr[:n])
        assert torch.equal(_rot(v[:n], vs), vr[:n])
    for records in (open_page, sealed):
        kd, vd = unpack_gqa_bms_page_torch(records, layout)
        for splits in (1, 2, 4, 16, 32):
            o = torch.stack([_split_reference(qr[r], kd, vd, r, splits) for r in (3, 31, 63)])
            inverse = rht128_fp32_emulate(o, vs, inverse=True, layout="strided32")
            oracle = rht128_reference(o, vs, inverse=True)
            norm = o.double().abs().sum(-1, keepdim=True)
            assert torch.all((inverse.double() - oracle).abs() <= 8 * 2.0**-24 * norm)
            actual = _finish_o(o, vs, gate[[3, 31, 63]])
            assert torch.equal(_finish_o(o[:1], vs, gate[[3]]), actual[:1])
            assert torch.isfinite(actual).all()
        negative = _split_reference(qr[0], kd, vd, -1, 4)
        assert (_finish_o(negative, vs, gate[0]) == 0).all()


@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("kv_format", ["i4mr", "i8:i4mr"])
def test_device_native_lfm3_rotated_fixed_graph(kv_heads, kv_format):
    """Deferred actual producer/reader gate, no GPU execution in CPU prep."""
    from ..conftest import require_b12x

    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = torch.device("cuda")
    heads = 4 * kv_heads
    src, qw, kw, cos, sin, pos = _make_fixture(kv_heads, device)
    slots = pos.clone()
    ks, vs = _signs()
    kwds, vwds = [rht128_sign_words(s).to(device) for s in (ks, vs)]
    rotates_k = rotated_bms_rotates_k(kv_format)
    sign_args = (kwds, vwds) if rotates_k else (vwds,)
    fmt = rotated_bms_base_format(kv_format, 128, 128)
    layout = integer_record_layout(kv_heads, 128, 128, fmt)
    page = integer_page_layout(kv_heads, 128, 128, fmt)
    # Native BF16 producer is the exact normalization/RoPE reference.
    query = torch.empty((64, heads, 128), device=device, dtype=torch.bfloat16)
    gate = torch.empty((64, heads), device=device, dtype=torch.bfloat16)
    cache_bf = torch.empty((64, 2 * kv_heads * 128), device=device, dtype=torch.bfloat16)
    plain = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt="bf16", active_pairs=32, with_gate=True)
    plain.launch(src, qw, kw, cos, sin, pos, slots, query, cache_bf, gate, scalars=(64,))
    torch.cuda.synchronize()
    k0, v0 = cache_bf.cpu().reshape(64, 2, kv_heads, 128).unbind(1)
    qr = _rot(query.cpu(), ks) if rotates_k else query.cpu()
    kr = _rot(k0, ks) if rotates_k else k0
    vr = _rot(v0, vs)
    gate_ref = gate.clone()
    expected = pack_gqa_record_torch(kr, vr, layout)
    stage_expected = vr.flatten(1) if not rotates_k else torch.cat((kr.flatten(1), vr.flatten(1)), dim=1)
    c = stage_expected.shape[1]
    cache = torch.full((1, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    staging = torch.empty((1, 64, c), device=device, dtype=torch.bfloat16)
    launch_rows = torch.empty_like(staging[0])
    stage_slots = torch.full((64,), 0, device=device, dtype=torch.int32)

    # 1. Exact-row native ABI (live_rows=False, default).
    post_exact = lfm3_rht128.compile_lfm3_rht128_post_aot(
        kv_heads=kv_heads, kv_format=kv_format, max_rows=64
    )
    for n in (0, 1, 7, 64):
        query.fill_(-91)
        gate.fill_(-91)
        cache.fill_(0xA5)
        staging.fill_(-91)
        launch_rows.fill_(-91)
        post_exact.launch(
            src, qw, kw, cos, sin, pos, slots, query, cache, gate, staging, stage_slots,
            launch_rows, *sign_args, scalars=(n, 64 * c, c),
        )
        torch.cuda.synchronize()
        assert torch.equal(query[:n].cpu(), qr[:n])
        assert torch.equal(gate[:n], gate_ref[:n])
        assert torch.equal(staging[0, :n].cpu(), stage_expected[:n])
        assert torch.equal(launch_rows[:n].cpu(), stage_expected[:n])
        assert (query[n:] == -91).all() and (gate[n:] == -91).all()
        assert (staging[0, n:] == -91).all() and (launch_rows[n:] == -91).all()
        actual = cache.flatten()[: page.headers_offset].reshape(64, layout.record_bytes)
        assert torch.equal(actual[:n].cpu(), expected[:n])
        assert (actual[n:] == 0xA5).all()
        assert (cache.flatten()[page.headers_offset :] == (0 if n else 0xA5)).all()

    # 2. Live-rows graph replay ABI (live_rows=True).
    live = torch.full((1,), 64, device=device, dtype=torch.int32)
    post = lfm3_rht128.compile_lfm3_rht128_post_aot(
        kv_heads=kv_heads, kv_format=kv_format, max_rows=64, live_rows=True
    )

    def issue_post():
        post.launch(
            src, qw, kw, cos, sin, pos, slots, query, cache, gate, staging, stage_slots,
            launch_rows, *sign_args, live, scalars=(64, 64 * c, c),
        )

    issue_post()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        issue_post()
    with kernel_resolution_guard("LFM3 rotated native post graph"):
        for n in (0, 1, 3, 15, 16, 17, 63, 64):
            query.fill_(-91)
            gate.fill_(-91)
            cache.fill_(0xA5)
            staging.fill_(-91)
            launch_rows.fill_(-91)
            live.fill_(n)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(query[:n].cpu(), qr[:n])
            assert torch.equal(gate[:n], gate_ref[:n])
            assert torch.equal(staging[0, :n].cpu(), stage_expected[:n])
            assert torch.equal(launch_rows[:n].cpu(), stage_expected[:n])
            assert (query[n:] == -91).all() and (gate[n:] == -91).all()
            assert (staging[0, n:] == -91).all() and (launch_rows[n:] == -91).all()
            actual = cache.flatten()[: page.headers_offset].reshape(64, layout.record_bytes)
            assert torch.equal(actual[:n].cpu(), expected[:n])
            assert (actual[n:] == 0xA5).all()
            assert (cache.flatten()[page.headers_offset :] == (0 if n else 0xA5)).all()

    # Native same BMS reader+physical page, at fixed capacity 16/splits=4.
    rows, splits = 16, 4
    table = torch.full((1, 1), 0, device=device, dtype=torch.int32)
    cache[0].copy_(seal_gqa_bms_page_torch(kr, vr, layout).to(device))
    out = torch.empty((rows, heads, 128), device=device, dtype=torch.bfloat16)

    # Exact-row reader launch (live_rows=False).
    attn_exact = lfm3_rht128.compile_lfm3_rht128_gqa_aot(
        kv_heads=kv_heads, kv_format=kv_format, max_rows=64
    )
    scratch = torch.empty(attn_exact.scratch_bytes(rows)["scratch"], device=device, dtype=torch.uint8)
    out.fill_(-91)
    attn_exact.launch(
        query[:rows], cache, pos[:rows], table, gate[:rows], out, scratch, vwds,
        scalars=(rows, 0, splits),
    )
    torch.cuda.synchronize()
    exact_full = out.clone()
    for n in (1, 3, 15):
        out.fill_(-91)
        attn_exact.launch(
            query[:rows], cache, pos[:rows], table, gate[:rows], out, scratch, vwds,
            scalars=(n, 0, splits),
        )
        torch.cuda.synchronize()
        assert torch.equal(out[:n], exact_full[:n])
        assert (out[n:] == -91).all()

    # Live-rows reader graph replay (live_rows=True).
    attn = lfm3_rht128.compile_lfm3_rht128_gqa_aot(
        kv_heads=kv_heads, kv_format=kv_format, max_rows=64, live_rows=True
    )
    live.fill_(rows)

    def issue_attn():
        attn.launch(
            query[:rows], cache, pos[:rows], table, gate[:rows], out, scratch, vwds, live,
            scalars=(rows, 0, splits),
        )

    issue_attn()
    torch.cuda.synchronize()
    full = out.clone()
    assert torch.equal(full, exact_full)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        issue_attn()
    with kernel_resolution_guard("LFM3 rotated native split merge graph"):
        for n in (0, 1, 3, 15, 16):
            live.fill_(n)
            out.fill_(-91)
            g2.replay()
            torch.cuda.synchronize()
            assert torch.equal(out[:n], full[:n])
            assert (out[n:] == -91).all()
    # Native split reader uses online softmax; independent CPU oracle checks
    # quality (not exact device arithmetic) of inverse-before-gate ordering.
    kd, vd = unpack_gqa_bms_page_torch(cache[0].cpu(), layout)
    reference = _finish_o(
        torch.stack([_split_reference(qr[r], kd, vd, r, splits) for r in range(rows)]),
        vs,
        gate_ref[:rows].cpu(),
    )
    from .test_cuteafd_mimo_gqa_bms import _assert_close_to_oracle

    _assert_close_to_oracle(full.cpu(), reference, label="LFM3 RHT native sealed reader")
