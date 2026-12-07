"""Sparse BMS reader qualification on an actual captured MLA/DSA selection.

Set B12X_BMS_MLA_CAPTURE to a safetensors file with latent, rope, q and indices.
"""

import os

import pytest
import torch

from b12x.attention._shared import kv_int_quant as k1
from b12x.integration.cuteafd._common import GLM53
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot


@pytest.mark.parametrize("override,expected_splits", [(None, 11), (170, 32)])
def test_sparse_bms_target_split_plan(monkeypatch, override, expected_splits):
    from b12x._lib import aot_target
    from b12x.attention._shared.mla.traits import ScaleFormat
    from b12x.integration.cuteafd import glm_sparse_mla

    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    target = aot_target.target_for(121)
    monkeypatch.setattr(aot_target, "active_target", lambda: target)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("queried compiler host CUDA"))
    monkeypatch.setattr(glm_sparse_mla, "compile_program", lambda launch, **kw: (launch, kw["scratch"]))
    for capacity in (1, 64):
        program, _ = compile_glm_sparse_mla_aot(GLM53, route="decode", max_rows=capacity,
                                                kv_cache="i4m:i8", sm_count=override)
        assert program.buckets == ((capacity, expected_splits, (32 + expected_splits - 1) // expected_splits),)
        assert program.kernels[0].traits.inline_bms
        assert program.kernels[0].traits.scale_format == ScaleFormat.INT4_ASYM_G64
    prefill, _ = compile_glm_sparse_mla_aot(GLM53, route="prefill", max_rows=64, kv_cache="i4m:i8")
    assert all(k.traits.inline_bms for k in prefill.kernels)
    assert prefill.kv_page_bytes == program.kv_page_bytes == 64 * 352 + 4 * 272


@pytest.fixture(scope="module")
def capture():
    from safetensors.torch import load_file
    path = os.environ.get("B12X_BMS_MLA_CAPTURE")
    if not path:
        pytest.skip("set B12X_BMS_MLA_CAPTURE to a real sparse MLA activation capture")
    data = load_file(path)
    assert data["latent"].shape[1:] == (512,) and len(data["latent"]) % 64 == 0
    assert data["q"].shape[1:] == (GLM53.heads, 576)
    assert data["indices"].shape == (len(data["q"]), GLM53.index_topk)
    return data


@pytest.fixture(scope="module")
def pages(capture):
    layout = k1.parse_mla_kv_cache("i4m:i8")
    page_layout = k1.mla_bms_page_layout(layout)
    plane = k1.sealkv_i4_mla_header_layout(layout)
    latent, rope = capture["latent"], capture["rope"]
    open_records = k1.pack_mla_record_torch(latent, rope, layout).reshape(-1, 64 * layout.record_bytes)
    open_pages = torch.cat((open_records, open_records.new_zeros((len(open_records), 4 * 272))), 1)
    mixed = open_pages.clone()
    residuals, means, ropes = [], [], []
    for page in range(len(open_pages)):
        span = slice(page * 64, page * 64 + 64)
        if page + 1 < len(open_pages):
            mixed[page] = k1.seal_mla_bms_page_torch(latent[span], rope[span], layout)
            records = mixed[page, :page_layout.headers_offset].view(64, layout.record_bytes)
            headers = mixed[page, page_layout.headers_offset:].reshape(4, plane.header_bytes)
            mean = k1.unpack_sealkv_i4_plane_torch(headers, plane).squeeze(1)
        else:
            records = open_records[page].view(64, layout.record_bytes)
            mean = latent.new_zeros((4, 512), dtype=torch.float32)
        _, kpe = k1.unpack_mla_record_torch(records, layout)
        codes = k1._unpack_u4_nibbles_torch(records[:, :256], 512).reshape(64, 8, 64)
        zps = k1._unpack_u4_nibbles_torch(records[:, layout.latent_zps_offset:layout.latent_zps_offset + 4], 8)
        scales = records[:, layout.latent_scales_offset:layout.latent_scales_offset + 16].contiguous().view(torch.float16)
        deq = (codes.float() - zps.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)
        residuals.append(deq.reshape(64, 512))
        means.append(mean)
        ropes.append(kpe.float())
    return open_records, open_pages, mixed, torch.cat(residuals), torch.cat(means), torch.cat(ropes)


def _reference(q, selected, residual, means, rope):
    mean = means[selected // 16]
    latent = residual[selected] + mean
    logits = q[:, :512].float() @ latent.T + q[:, 512:].float() @ rope[selected].T
    return torch.softmax(logits * GLM53.softmax_scale, dim=-1) @ latent


def test_sparse_inline_pv_transpose(capture, pages):
    """Use actual headers to check the four-candidate B fragment for both nibble halves."""
    _, _, mixed, _, means, _ = pages
    layout = k1.parse_mla_kv_cache("i4m:i8")
    headers = mixed[:, 64 * layout.record_bytes:].reshape(-1, 272)
    selected = capture["indices"][0, :64].long().clone()
    selected[1] = selected[-1]
    # For each output MMA n8 tile, lanes gather four data bytes from different
    # candidates but reconstruct one common output dimension.
    lane = torch.arange(32)
    for warp in range(8):
        words = headers[selected // 16, warp * 32:(warp + 1) * 32].contiguous().view(torch.int32)
        scales = headers[selected // 16, 256:258].contiguous().view(torch.float16).float().flatten()
        for ks in range(4):
            # Each lane fetches one 32-bit word; the transpose selects a
            # carrier lane for the candidate and the four-pair column half.
            carriers = (ks // 2) * 32 + (ks % 2) * 16 + lane % 16
            src = (ks // 2) * 32 + (ks % 2) * 16 + (lane % 4) * 2
            candidates = src[:, None] + torch.tensor([0, 1, 8, 9])
            gid = lane // 4
            for nt in range(8):
                fetched = words[carriers, 2 * (nt // 2) + lane // 16]
                first = 2 * (lane % 4) + 16 * (gid // 4)
                word = fetched[first[:, None] + torch.tensor([0, 1, 8, 9])]
                nibble = (word >> ((gid % 4) * 8 + (nt % 2) * 4)[:, None]) & 15
                got = ((nibble ^ 8) - 8).float() * scales[candidates]
                dim = warp * 64 + 16 * (nt // 2) + 2 * gid + nt % 2
                want = means[selected[candidates] // 16, dim[:, None]]
                assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("route,high_page", [("decode", True), ("prefill", False)])
def test_sparse_native_bms(capture, pages, route, high_page):
    open_records, open_pages, mixed, residual, means, rope = pages
    stride = k1.mla_bms_page_layout(k1.parse_mla_kv_cache("i4m:i8")).page_stride_bytes
    first_page = (1 << 32) // stride + 1 if high_page else 1
    pool = torch.empty((first_page + len(mixed), stride), device="cuda", dtype=torch.uint8)
    pool.fill_(0xff)
    tail = pool[first_page:]
    k1_pool = torch.cat((open_records[:1].clone().fill_(0xff), open_records)).cuda()
    selected = capture["indices"].clone()
    # Retain real selections, add a duplicate run crossing a split and interior masks.
    selected[0, :80] = selected[0, -1].item()
    selected[0, 999] = -1
    selected[1] = selected[1, -1].item()
    lengths = torch.full((len(selected),), selected.shape[1], dtype=torch.int32)
    lengths[-1] = 0
    k1_ids = torch.where(selected >= 0, selected + 64, -1).cuda()
    ids = torch.where(selected >= 0, selected + first_page * 64, -1).cuda()
    g = GLM53
    rows = len(selected)
    decode = route == "decode"
    k1_program = compile_glm_sparse_mla_aot(g, route=route, max_rows=rows, kv_cache="i4:i8",
        plan_capacity_rows=1 if decode else None, live_rows=decode)
    program = compile_glm_sparse_mla_aot(g, route=route, max_rows=rows, kv_cache="i4m:i8", live_rows=decode)
    q, lens = capture["q"].cuda(), lengths.cuda()
    live = torch.tensor([rows], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q[:, :, :512].contiguous())
    scratch = torch.empty(max(p.scratch_bytes(rows)["scratch"] for p in (k1_program, program)),
                          dtype=torch.uint8, device="cuda")

    def run(p, cache, indices):
        args = (q, cache, indices, lens, out, scratch)
        if decode:
            p.launch(*args, live, scalars=(rows, 1))
        else:
            p.launch(*args, scalars=(rows,))

    tail.copy_(open_pages)
    run(k1_program, k1_pool, k1_ids)
    expected = out.clone()
    run(program, pool, ids)
    assert torch.equal(out, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(program, pool, ids)
    tail.copy_(mixed)
    out.fill_(float("nan"))
    graph.replay()
    graph_result = out.clone()
    run(program, pool, ids)
    assert torch.equal(graph_result, out)
    assert torch.isfinite(out).all() and torch.count_nonzero(out[-1]) == 0
    for i in range(rows - 1):
        sel = selected[i]
        oracle = _reference(capture["q"][i], sel[sel >= 0].long(), residual, means, rope)
        relative_rmse = torch.linalg.vector_norm(out[i].cpu().float() - oracle) / torch.linalg.vector_norm(oracle)
        assert relative_rmse < 0.004, float(relative_rmse)
        cosine = torch.nn.functional.cosine_similarity(out[i].cpu().float().flatten(), oracle.flatten(), dim=0)
        assert cosine > 0.9999, float(cosine)
    if decode:
        from b12x._lib.runtime_control import kernel_resolution_guard

        # Strict spec == decode bitwise invariance under frozen kernel resolution
        # with zero replay allocations across live widths 64 -> 1.
        with kernel_resolution_guard("sparse BMS decode graph replay must stay frozen"):
            for live_n in (64, 32, 16, 8, 4, 2, 1):
                live.fill_(live_n)
                out.fill_(float("nan"))
                torch.cuda.synchronize()
                allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
                assert torch.equal(
                    out[:live_n].view(torch.int16),
                    graph_result[:live_n].view(torch.int16),
                ), f"spec/decode bitwise drift at live_n={live_n}"
                if live_n < rows:
                    assert torch.isnan(out[live_n:]).all()
