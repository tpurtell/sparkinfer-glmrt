"""Dense Qwen (qwen35/qwen38) K3 integer KV qualification through native pointer ABIs."""
from __future__ import annotations

import pytest
import torch

from ..conftest import require_b12x

FORMATS = ("i8", "i8:i4", "i4")


@pytest.mark.parametrize("heads", (16, 24))
@pytest.mark.parametrize("fmt", FORMATS)
def test_dense_integer_post_bytes(heads, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch
    from b12x.integration.cuteafd._common import QWEN35_9B, QWEN38_27B
    from b12x.integration.cuteafd.qwen_dense import compile_qwen_dense_post_aot

    g = QWEN35_9B if heads == 16 else QWEN38_27B
    torch.manual_seed(611 + heads)
    rows = 9
    device = "cuda"
    proj = torch.randn(rows, g.attn_in_width, device=device, dtype=torch.bfloat16)
    proj[-1].zero_()
    q_norm = (torch.randn(g.head_dim, device=device) * 0.1).bfloat16()
    k_norm = (torch.randn(g.head_dim, device=device) * 0.1).bfloat16()
    positions = torch.arange(120, 120 + rows, device=device, dtype=torch.int32)[:, None].expand(-1, 3).contiguous()
    slots = torch.arange(rows, device=device, dtype=torch.int64)
    slots[4] = -1

    bf_width = g.kv_record_bytes("bf16")
    bf_cache = torch.zeros(64, bf_width, device=device, dtype=torch.uint8)
    ref_q = torch.empty(rows, g.heads, g.head_dim, device=device, dtype=torch.bfloat16)
    ref_g = torch.empty(rows, g.heads * g.head_dim, device=device, dtype=torch.bfloat16)
    bf_prog = compile_qwen_dense_post_aot(g, max_rows=rows, kv_format="bf16")
    bf_prog.launch(proj, q_norm, k_norm, positions, slots, bf_cache, ref_q, ref_g, scalars=[rows])

    k, v = bf_cache[:rows].view(torch.bfloat16).reshape(rows, 2, g.kv_heads, g.head_dim).unbind(1)
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    width = layout.record_bytes
    assert g.kv_record_bytes(fmt) == width
    want = pack_gqa_record_torch(k, v, layout)

    high = ((1 << 31) // (64 * width) + 2) * 64
    cache = torch.empty(high + 64, width, device=device, dtype=torch.uint8)
    int_slots = torch.where(slots >= 0, slots + high, slots)
    tail = cache[high : high + rows]
    cache[0].fill_(0x5A)
    out_q = torch.empty_like(ref_q)
    out_g = torch.empty_like(ref_g)
    post = compile_qwen_dense_post_aot(g, max_rows=4096, kv_format=fmt)
    assert post.geometry["record_bytes"] == width
    assert post.geometry["kv_format"] == fmt

    def run(start=0, end=rows):
        post.launch(
            proj[start:end],
            q_norm,
            k_norm,
            positions[start:end],
            int_slots[start:end],
            cache,
            out_q[start:end],
            out_g[start:end],
            scalars=[end - start],
        )

    def check():
        torch.cuda.synchronize()
        assert torch.equal(tail[slots >= 0], want[slots >= 0])
        assert (tail[4] == 0xA5).all() and (cache[0] == 0x5A).all()
        assert torch.equal(out_q, ref_q)
        assert torch.equal(out_g, ref_g)

    with kernel_resolution_guard("Qwen dense integer post live rows"):
        for n in (1, 3, rows):
            tail.fill_(0xA5)
            out_q.fill_(float("nan"))
            out_g.fill_(float("nan"))
            for start in range(0, rows, n):
                run(start, min(rows, start + n))
            check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        tail.fill_(0xA5)
        out_q.fill_(float("nan"))
        out_g.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        check()


@pytest.mark.parametrize("heads", (16, 24))
@pytest.mark.parametrize("rows", (3, 65))
@pytest.mark.parametrize("fmt", FORMATS)
def test_dense_integer_producers(heads, rows, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._common import QwenDenseGeometry
    from b12x.integration.cuteafd.qwen_dense import (
        compile_qwen_dense_post_aot,
        compile_qwen_dense_producer_aot,
        compile_qwen_dense_projection_aot,
    )
    from b12x.integration.cuteafd.qwen_dense_fp8 import compile_qwen_dense_producer_fp8_aot

    g = QwenDenseGeometry(hidden=512, intermediate=512, heads=heads)
    capacity = 64 if rows <= 64 else 128
    device = "cuda"
    torch.manual_seed(701 + rows + heads)
    x = torch.zeros(rows, g.hidden, device=device, dtype=torch.bfloat16)
    x[torch.arange(rows, device=device), torch.arange(rows, device=device)] = 1
    weight = torch.randint(-2, 3, (g.attn_in_width, g.hidden), device=device).bfloat16()
    fp8 = weight.to(torch.float8_e4m3fn)
    scales = torch.ones(g.attn_in_width // 128, g.hidden // 128, device=device)
    q_norm = (torch.randn(g.head_dim, device=device) * 0.1).bfloat16()
    k_norm = (torch.randn(g.head_dim, device=device) * 0.1).bfloat16()
    positions = torch.arange(rows, device=device, dtype=torch.int32)[:, None].expand(-1, 3).contiguous()
    slots = torch.arange(rows, device=device, dtype=torch.int64) * 2
    slots[-1] = -1

    bf_prod = compile_qwen_dense_producer_aot(g, max_rows=capacity, kv_format=fmt)
    fp8_prod = compile_qwen_dense_producer_fp8_aot(g, max_rows=capacity, kv_format=fmt)
    proj = compile_qwen_dense_projection_aot(g, max_rows=capacity)
    post = compile_qwen_dense_post_aot(g, max_rows=capacity, kv_format=fmt)

    width = g.kv_record_bytes(fmt)
    cache_bf = torch.full((2 * rows, width), 0xA5, device=device, dtype=torch.uint8)
    cache_fp8 = torch.full_like(cache_bf, 0xA5)
    cache_split = torch.full_like(cache_bf, 0xA5)
    q_bf, g_bf = torch.empty(rows, g.heads, g.head_dim, device=device, dtype=torch.bfloat16), torch.empty(rows, g.heads * g.head_dim, device=device, dtype=torch.bfloat16)
    q_fp8, g_fp8 = torch.empty_like(q_bf), torch.empty_like(g_bf)
    q_split, g_split = torch.empty_like(q_bf), torch.empty_like(g_bf)
    scratch_bf = torch.empty(bf_prod.scratch_bytes(capacity)["scratch"], device=device, dtype=torch.uint8)
    scratch_fp8 = torch.empty(fp8_prod.scratch_bytes(capacity)["scratch"], device=device, dtype=torch.uint8)
    scratch_proj = torch.empty(proj.scratch_bytes(capacity)["scratch"], device=device, dtype=torch.uint8)

    with kernel_resolution_guard("Qwen dense integer producer"):
        bf_prod.launch(x, weight, q_norm, k_norm, positions, slots, cache_bf, q_bf, g_bf, scratch_bf, scalars=[rows])
        fp8_prod.launch(x, fp8, scales, q_norm, k_norm, positions, slots, cache_fp8, q_fp8, g_fp8, scratch_fp8, scalars=[rows])
        proj.launch(x, weight, scratch_proj, scalars=[rows])
        post.launch(scratch_proj, q_norm, k_norm, positions, slots, cache_split, q_split, g_split, scalars=[rows])
    torch.cuda.synchronize()
    assert torch.equal(cache_bf, cache_split) and torch.equal(q_bf, q_split) and torch.equal(g_bf, g_split)
    assert torch.equal(cache_fp8, cache_bf) and torch.equal(q_fp8, q_bf) and torch.equal(g_fp8, g_bf)
    assert torch.all(cache_bf[1::2] == 0xA5) and torch.all(cache_bf[-2:] == 0xA5)
    assert bf_prod.geometry["record_bytes"] == width and fp8_prod.geometry["record_bytes"] == width
    assert bf_prod.geometry["kv_format"] == fmt and fp8_prod.geometry["kv_format"] == fmt


@pytest.mark.parametrize("heads", (16, 24))
@pytest.mark.parametrize("max_rows", (64, 4096))
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("amplitude", (0.1, 8.0))
def test_dense_integer_full_gqa_oracle_invariance_and_big_pid(heads, max_rows, fmt, amplitude):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd._common import QWEN35_9B, QWEN38_27B
    from b12x.integration.cuteafd.qwen_dense import compile_qwen_dense_full_gqa_aot

    g = QWEN35_9B if heads == 16 else QWEN38_27B
    device = "cuda"
    torch.manual_seed(909 + heads + max_rows)
    pages = 35 if max_rows == 64 else 5
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    width = layout.record_bytes
    assert g.kv_record_bytes(fmt) == width

    k = (torch.randn(pages * 64, g.kv_heads, g.head_dim, device=device) * amplitude).bfloat16()
    v = (torch.randn_like(k) * 0.5).bfloat16()
    k[::17] *= 4
    v[::13] *= 0.05
    packed = pack_gqa_record_torch(k, v, layout)
    kd, vd = unpack_gqa_record_torch(packed, layout)
    group = g.heads // g.kv_heads

    if max_rows == 64:
        positions_list = [0, 31, 63, 64, 65, 191, 2113, 128]
        rows = len(positions_list)
        positions = torch.tensor(positions_list, device=device, dtype=torch.int64)
        base_table = torch.arange(pages - 1, -1, -1, device=device, dtype=torch.int32).repeat(rows, 1)
        table_stride = pages
        launch_table_stride = pages
        splits = 4
    else:
        rows = 19
        positions = torch.arange(1, 1 + rows, device=device, dtype=torch.int64)
        base_table = torch.arange(pages - 1, -1, -1, device=device, dtype=torch.int32)
        table_stride = pages
        launch_table_stride = 0
        splits = 1

    query = (torch.randn(rows, g.heads, g.head_dim, device=device) * amplitude).bfloat16()
    program = compile_qwen_dense_full_gqa_aot(g, max_rows=max_rows, max_splits=4, kv_format=fmt)
    assert program.geometry["record_bytes"] == width
    assert program.geometry["kv_format"] == fmt
    assert program.geometry["indexed"] is False
    assert program.geometry["causal"] is True

    high_page = (1 << 31) // (64 * width) + 13
    high_cache = torch.empty((high_page + pages) * 64, width, device=device, dtype=torch.uint8)
    high_cache[high_page * 64 :].copy_(packed)
    high_cache[0].fill_(0x5A)
    high_table = base_table + high_page

    out_guard = torch.full((rows + 4, g.heads, g.head_dim), 123, device=device, dtype=torch.bfloat16)
    out = out_guard[:rows]
    scratch_bytes = program.scratch_bytes(max_rows)["scratch"]
    scratch_guard = torch.full((scratch_bytes + 4096,), 0xA5, device=device, dtype=torch.uint8)
    scratch = scratch_guard[:scratch_bytes]

    split1_out = None
    for active_splits in (1, splits):
        program.launch(query, high_cache, positions, high_table, out, scratch,
                       scalars=[rows, launch_table_stride, active_splits])
        torch.cuda.synchronize()
        if active_splits == 1:
            split1_out = out.clone()
        assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
        assert (out_guard[rows:] == 123).all()
        assert (scratch_guard[scratch_bytes:] == 0xA5).all()
        assert (high_cache[0] == 0x5A).all()
        for r, pos in enumerate(positions.tolist()):
            row_tbl = high_table if launch_table_stride == 0 else high_table[r]
            idx = (row_tbl[torch.arange(pos + 1, device=device) // 64].long() - high_page) * 64
            idx += torch.arange(pos + 1, device=device) % 64
            kr = kd[idx].double().repeat_interleave(group, dim=1)
            vr = vd[idx].double().repeat_interleave(group, dim=1)
            scores = torch.einsum("hd,thd->ht", query[r].double(), kr) * g.softmax_scale
            oracle = torch.einsum("ht,thd->hd", scores.softmax(-1), vr)
            rel = (out[r].double() - oracle).norm() / oracle.norm().clamp_min(1e-8)
            cos = torch.nn.functional.cosine_similarity(out[r].double(), oracle, dim=-1).min().item()
            assert cos >= 0.9999 and rel < 0.015, (heads, max_rows, fmt, amplitude, active_splits, r, cos, rel.item())

    if amplitude == 0.1:
        prog1 = compile_qwen_dense_full_gqa_aot(g, max_rows=max_rows, max_splits=1, kv_format=fmt)
        assert prog1.geometry["max_splits"] == 1
        out1 = torch.empty_like(out)
        scratch1 = torch.empty(prog1.scratch_bytes(max_rows)["scratch"], device=device, dtype=torch.uint8)
        prog1.launch(query, high_cache, positions, high_table, out1, scratch1, scalars=[rows, launch_table_stride, 1])
        torch.cuda.synchronize()
        assert torch.equal(out1, split1_out)

    # Graph capture/replay, varying live rows, and spec==decode bitwise invariance under frozen resolution.
    baseline = out.clone()
    with kernel_resolution_guard("Qwen dense integer GQA"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            program.launch(query, high_cache, positions, high_table, out, scratch,
                           scalars=[rows, launch_table_stride, splits])
        allocated = torch.cuda.memory_allocated()
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(out, baseline)

        if max_rows == 64:
            one_out = torch.empty(1, g.heads, g.head_dim, device=device, dtype=torch.bfloat16)
            for r in range(rows):
                program.launch(query[r : r + 1], high_cache, positions[r : r + 1], high_table[r : r + 1],
                               one_out, scratch, scalars=[1, launch_table_stride, splits])
                torch.cuda.synchronize()
                assert torch.equal(one_out, baseline[r : r + 1]), (heads, fmt, amplitude, r)

            # Inactive lane with NaN query, -1 table, and 0xFF scratch cannot leak NaNs.
            bad_pos = positions.clone()
            bad_pos[1] = -1
            bad_q = query.clone()
            bad_q[1].fill_(float("nan"))
            bad_tbl = high_table.clone()
            bad_tbl[1].fill_(-1)
            scratch[:scratch_bytes].fill_(0xFF)
            program.launch(bad_q, high_cache, bad_pos, bad_tbl, out, scratch,
                           scalars=[rows, launch_table_stride, splits])
            torch.cuda.synchronize()
            assert torch.equal(out[0], baseline[0]) and torch.equal(out[2:], baseline[2:])
            assert torch.equal(out[1], torch.zeros_like(out[1]))
            assert torch.isfinite(out).all()

    # Future-key poisoning must not alter causal outputs for earlier positions.
    if max_rows == 4096:
        before = baseline[:8].clone()
        future = torch.arange(positions[7].item() + 1, pages * 64, device=device)
        slots = (high_table[future // 64].long() - high_page) * 64 + future % 64
        k[slots] = 100
        v[slots] = -100
        high_cache[high_page * 64 :].copy_(pack_gqa_record_torch(k, v, layout))
        program.launch(query, high_cache, positions, high_table, out, scratch,
                       scalars=[rows, launch_table_stride, splits])
        torch.cuda.synchronize()
        assert torch.equal(out[:8], before)


@pytest.mark.parametrize("heads", (16, 24))
@pytest.mark.parametrize("fmt", (*FORMATS, "fp8", "i4mr"))
def test_wide_dense_live_poisoned_tail(heads, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch
    from b12x.integration.cuteafd._common import QWEN35_9B, QWEN38_27B
    from b12x.integration.cuteafd.qwen_dense import compile_qwen_dense_full_gqa_aot
    from .test_cuteafd_qwen4_fp8_kv import _pack

    g = QWEN35_9B if heads == 16 else QWEN38_27B
    torch.manual_seed(440)
    capacity, pages = 128, 10
    kv = torch.randn(pages * 64, 2, g.kv_heads, g.head_dim, device="cuda").bfloat16()
    compile_gqa = compile_qwen_dense_full_gqa_aot
    extra = ()
    if fmt == "i4mr":
        from b12x.attention._shared.kv_int_quant import seal_gqa_bms_page_torch
        from b12x.integration.cuteafd.qwen_dense import compile_qwen_dense_rht128_full_gqa_aot
        from .test_rht128_native_device import _signs

        # Sample Q/K/V directly in the rotated basis. Both merges invert V.
        compile_gqa = compile_qwen_dense_rht128_full_gqa_aot
        extra = (_signs(g.head_dim)[1][1],)
        layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, "i4m")
        cache = torch.stack([seal_gqa_bms_page_torch(page[:, 0], page[:, 1], layout)
                             for page in kv.split(g.page_rows)])
    elif fmt == "fp8":
        cache, _ = _pack(kv)
    else:
        layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
        cache = pack_gqa_record_torch(kv[:, 0].contiguous(), kv[:, 1].contiguous(), layout)

    # Both sides must use the same reduction tree, including Qwen3.5 i8.
    chunk = 512 if fmt == "i8" and heads == 24 else 0
    opts = dict(max_rows=capacity, max_splits=32 if chunk else 1, split_chunk=chunk, kv_format=fmt, decode=True)
    exact = compile_gqa(g, **opts)
    bucket = compile_gqa(g, **opts, live_rows=True)
    splits = 2 if chunk else 1
    query = torch.randn(capacity, heads, g.head_dim, device="cuda").bfloat16()
    positions = torch.tensor([0, 63, 511, 512, 639, 64, 513, 127], device="cuda").repeat(16)
    table = torch.arange(pages - 1, -1, -1, device="cuda", dtype=torch.int32).repeat(capacity, 1)
    expected = torch.empty_like(query)
    actual = torch.empty_like(query)
    live = torch.empty(1, device="cuda", dtype=torch.int32)
    scratch = torch.empty(bucket.scratch_bytes(capacity)["scratch"], device="cuda", dtype=torch.uint8)
    with kernel_resolution_guard("wide dense GQA live vs exact"):
        # Descending counts let us poison the tail in place. Keep page IDs
        # valid so a missing mask fails a canary without a device fault.
        for rows in range(capacity, -1, -1):
            live.fill_(rows)
            query[rows:].fill_(float("nan"))
            actual.fill_(123)
            if rows:
                expected.fill_(float("nan"))
                scratch.fill_(0xA5)
                exact.launch(query, cache, positions, table, expected, scratch, *extra, scalars=[rows, pages, splits])
                assert torch.isfinite(expected[:rows]).all() and torch.count_nonzero(expected[:rows])
            scratch.fill_(0x5A)
            bucket.launch(query, cache, positions, table, actual, scratch, *extra, live,
                          scalars=[capacity, pages, splits])
            assert torch.equal(expected[:rows].view(torch.int16), actual[:rows].view(torch.int16)), rows
            assert (actual[rows:] == 123).all(), rows
