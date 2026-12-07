"""Sparse BMS reader qualification on an actual captured MLA/DSA selection.

Set B12X_BMS_MLA_CAPTURE to a safetensors file with latent, rope, q and indices.
"""

import os
import subprocess
import sys

import pytest
import torch

from b12x.attention._shared import kv_int_quant as k1
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot


_BMS_FORMATS = [
    pytest.param(GLM53, "i4m:i8", "i4:i8", id="glm53-i4m-i8"),
    pytest.param(GLM53, "i4m:bf16", "i4:bf16", id="glm53-i4m-bf16"),
    pytest.param(GLM53_FLASH, "i4m", "i4", id="glmf-i4m"),
]


@pytest.mark.parametrize(
    "geom,kv_cache,record_bytes,expect_staged,expect_q_prefix",
    [
        pytest.param(GLM53, "i4m:i8", 352, True, 64, id="glm53-i4m-i8"),
        pytest.param(GLM53, "i4m:bf16", 416, False, 0, id="glm53-i4m-bf16"),
        pytest.param(GLM53_FLASH, "i4m", 288, True, 0, id="glmf-i4m"),
    ],
)
@pytest.mark.parametrize("override", [None, 170])
def test_sparse_bms_target_split_plan(
    monkeypatch, geom, kv_cache, record_bytes, expect_staged, expect_q_prefix, override
):
    from b12x._lib import aot_target
    from b12x.attention._shared.mla.traits import ScaleFormat
    from b12x.integration.cuteafd import glm_sparse_mla

    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    target = aot_target.target_for(121)
    monkeypatch.setattr(aot_target, "active_target", lambda: target)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("queried compiler host CUDA"))
    monkeypatch.setattr(glm_sparse_mla, "compile_program", lambda launch, **kw: (launch, kw["scratch"]))
    max_chunks = -(-getattr(geom, "sparse_topk", geom.index_topk) // 64)
    expected_splits = 11 if override is None else max_chunks
    for capacity in (1, 64):
        program, _ = compile_glm_sparse_mla_aot(
            geom, route="decode", max_rows=capacity, kv_cache=kv_cache, sm_count=override
        )
        assert program.buckets == (
            (capacity, expected_splits, (max_chunks + expected_splits - 1) // expected_splits),
        )
        kernel = program.kernels[0]
        assert kernel.traits.inline_bms
        assert kernel.traits.scale_format == ScaleFormat.INT4_ASYM_G64
        assert kernel.bms_staged is expect_staged
        assert kernel.traits.q_reg_prefix == expect_q_prefix
        assert kernel.traits.kv_smem_stride == (record_bytes + 272 if expect_staged else record_bytes)
    prefill, _ = compile_glm_sparse_mla_aot(geom, route="prefill", max_rows=64, kv_cache=kv_cache)
    assert all(k.traits.inline_bms for k in prefill.kernels)
    assert prefill.kv_page_bytes == program.kv_page_bytes == 64 * record_bytes + 4 * 272


@pytest.mark.parametrize("arch", [120, 121])
def test_sparse_bms_alt_format_aot_export(tmp_path, arch):
    """Offline CPU AOT export + header/ELF validation for GLM53 i4m:bf16 and GLMF i4m."""
    script = f"""
import struct
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import (
    GLM53, GLM53_FLASH, exportable_compilation, validate_exported_header,
)
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot

arch = {arch}
host = "x86_64" if arch == 120 else "aarch64"
target = describe_target(arch)
out = Path({str(tmp_path)!r})
for geom, kv_cache in ((GLM53, "i4m:bf16"), (GLM53_FLASH, "i4m")):
    for route in ("decode", "prefill"):
        stem = f"bms_alt_{{arch}}_{{geom.name}}_{{kv_cache.replace(':', '_')}}_{{route}}"
        with exportable_compilation():
            prog = compile_glm_sparse_mla_aot(
                geom,
                route=route,
                max_rows=64,
                kv_cache=kv_cache,
                live_rows=(route == "decode"),
                sm_count=target.multi_processor_count,
            )
            prog.export_to_c(str(out), stem, stem, host_machine=host)
        h = out / f"{{stem}}.h"
        o = (out / f"{{stem}}.o").read_bytes()
        validate_exported_header(prog, h, stem)
        assert int.from_bytes(o[18:20], "little") == {{120: 62, 121: 183}}[arch]
        off = o.index(b"\\x7fELF", 4)
        assert int.from_bytes(o[off + 18 : off + 20], "little") == 190
        assert (int.from_bytes(o[off + 48 : off + 52], "little") >> 8) & 255 == arch
assert not torch.cuda.is_initialized()
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run([sys.executable, "-c", script], check=True, env=env)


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


def _build_pages(capture, geom, kv_cache: str):
    rope_dim = 0 if geom.latent_dim == 512 else 64
    layout = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    page_layout = k1.mla_bms_page_layout(layout)
    plane = k1.sealkv_i4_mla_header_layout(layout)
    latent = capture["latent"]
    rope = capture["rope"] if rope_dim else None
    open_records = k1.pack_mla_record_torch(latent, rope, layout).reshape(-1, 64 * layout.record_bytes)
    open_pages = torch.cat((open_records, open_records.new_zeros((len(open_records), 4 * 272))), 1)
    mixed = open_pages.clone()
    residuals, means, ropes = [], [], []
    for page in range(len(open_pages)):
        span = slice(page * 64, page * 64 + 64)
        page_rope = rope[span] if rope is not None else None
        if page + 1 < len(open_pages):
            mixed[page] = k1.seal_mla_bms_page_torch(latent[span], page_rope, layout)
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
        if kpe is not None:
            ropes.append(kpe.float())
    return (
        open_records,
        open_pages,
        mixed,
        torch.cat(residuals),
        torch.cat(means),
        torch.cat(ropes) if ropes else None,
    )


@pytest.fixture(scope="module")
def pages_cache(capture):
    cache = {}

    def _get(geom, kv_cache: str):
        key = (geom.name, kv_cache)
        if key not in cache:
            cache[key] = _build_pages(capture, geom, kv_cache)
        return cache[key]

    return _get


@pytest.fixture(scope="module")
def pages(pages_cache):
    return pages_cache(GLM53, "i4m:i8")


def _reference(q, selected, residual, means, rope=None, *, softmax_scale: float = GLM53.softmax_scale):
    mean = means[selected // 16]
    latent = residual[selected] + mean
    logits = q[:, :512].float() @ latent.T
    if rope is not None:
        logits = logits + q[:, 512:].float() @ rope[selected].T
    return torch.softmax(logits * softmax_scale, dim=-1) @ latent


def _capture_q_and_indices(capture, geom):
    q = capture["q"][:, :, : geom.latent_dim].contiguous()
    topk = int(getattr(geom, "sparse_topk", geom.index_topk))
    indices = capture["indices"].clone()
    if topk > indices.shape[1]:
        pad = torch.full((len(indices), topk - indices.shape[1]), -1, dtype=indices.dtype)
        # Populate the 3-token open tail pool (GLM 5.3 Flash index_kpool - 1) on the 33rd chunk.
        open_tail = min(int(getattr(geom, "index_kpool", 1)) - 1, pad.shape[1])
        if open_tail > 0:
            pad[:, :open_tail] = indices[:, :open_tail]
        indices = torch.cat((indices, pad), dim=1)
    return q, indices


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
@pytest.mark.parametrize("geom,bms_fmt,k1_fmt", _BMS_FORMATS)
@pytest.mark.parametrize("route,high_page", [("decode", True), ("prefill", False)])
def test_sparse_native_bms(capture, pages_cache, geom, bms_fmt, k1_fmt, route, high_page):
    open_records, open_pages, mixed, residual, means, rope = pages_cache(geom, bms_fmt)
    rope_dim = 0 if geom.latent_dim == 512 else 64
    stride = k1.mla_bms_page_layout(
        k1.parse_mla_kv_cache(bms_fmt, latent_dim=512, rope_dim=rope_dim)
    ).page_stride_bytes
    first_page = (1 << 32) // stride + 1 if high_page else 1
    if high_page:
        assert first_page * stride > (1 << 32)
    pool = torch.empty((first_page + len(mixed), stride), device="cuda", dtype=torch.uint8)
    pool.fill_(0xff)
    tail = pool[first_page:]
    k1_pool = torch.cat((open_records[:1].clone().fill_(0xff), open_records)).cuda()
    q_cpu, selected = _capture_q_and_indices(capture, geom)
    # Retain real selections, add a duplicate run crossing a split and interior masks.
    selected[0, :80] = selected[0, 2047].item()
    selected[0, 999] = -1
    selected[1] = selected[1, 2047].item()
    lengths = torch.full((len(selected),), selected.shape[1], dtype=torch.int32)
    lengths[-1] = 0
    k1_ids = torch.where(selected >= 0, selected + 64, -1).cuda()
    ids = torch.where(selected >= 0, selected + first_page * 64, -1).cuda()
    rows = len(selected)
    decode = route == "decode"
    k1_program = compile_glm_sparse_mla_aot(
        geom, route=route, max_rows=rows, kv_cache=k1_fmt,
        plan_capacity_rows=1 if decode else None, live_rows=decode,
    )
    program = compile_glm_sparse_mla_aot(geom, route=route, max_rows=rows, kv_cache=bms_fmt, live_rows=decode)
    q, lens = q_cpu.cuda(), lengths.cuda()
    live = torch.tensor([rows], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q[:, :, :512].contiguous())
    scratch = torch.empty(
        max(p.scratch_bytes(rows)["scratch"] for p in (k1_program, program)),
        dtype=torch.uint8, device="cuda",
    )

    def run(p, cache, indices):
        args = (q, cache, indices, lens, out, scratch)
        if decode:
            p.launch(*args, live, scalars=(rows, 1))
        else:
            p.launch(*args, scalars=(rows,))

    tail.copy_(open_pages)
    out.fill_(float("nan"))
    run(k1_program, k1_pool, k1_ids)
    expected = out.view(torch.int16).clone()
    out.fill_(float("nan"))
    run(program, pool, ids)
    assert torch.equal(out.view(torch.int16), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(program, pool, ids)
    tail.copy_(mixed)
    out.fill_(float("nan"))
    graph.replay()
    graph_result = out.clone()
    out.fill_(float("nan"))
    run(program, pool, ids)
    assert torch.equal(graph_result.view(torch.int16), out.view(torch.int16))
    assert torch.isfinite(out).all() and torch.count_nonzero(out[-1]) == 0
    for i in range(rows - 1):
        sel = selected[i]
        oracle = _reference(
            q_cpu[i], sel[sel >= 0].long(), residual, means, rope, softmax_scale=geom.softmax_scale
        )
        relative_rmse = torch.linalg.vector_norm(out[i].cpu().float() - oracle) / torch.linalg.vector_norm(oracle)
        assert relative_rmse < 0.004, float(relative_rmse)
        cosine = torch.nn.functional.cosine_similarity(out[i].cpu().float().flatten(), oracle.flatten(), dim=0)
        assert cosine > 0.9999, float(cosine)
    if decode:
        from b12x._lib.runtime_control import kernel_resolution_guard

        # Strict spec == decode bitwise invariance under frozen kernel resolution
        # with zero replay allocations across the 7 sampled widths 64, 32, 16, 8, 4, 2, 1.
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("geom,bms_fmt,k1_fmt", _BMS_FORMATS)
@pytest.mark.parametrize("route", ["decode", "prefill"])
def test_sparse_bms_ragged_final_tiles(capture, pages_cache, geom, bms_fmt, k1_fmt, route):
    """Ragged non-64-aligned final tiles (1, 63, 65 valid candidates) with masked/sentinel tails."""
    open_records, open_pages, mixed, residual, means, rope = pages_cache(geom, bms_fmt)
    rope_dim = 0 if geom.latent_dim == 512 else 64
    stride = k1.mla_bms_page_layout(
        k1.parse_mla_kv_cache(bms_fmt, latent_dim=512, rope_dim=rope_dim)
    ).page_stride_bytes
    decode = route == "decode"
    first_page = (1 << 32) // stride + 1 if decode else 1
    if decode:
        assert first_page * stride > (1 << 32)
    pool = torch.empty((first_page + len(mixed), stride), device="cuda", dtype=torch.uint8)
    pool.fill_(0xff)
    tail = pool[first_page:]
    k1_pool = torch.cat((open_records[:1].clone().fill_(0xff), open_records)).cuda()

    q_full, base_indices = _capture_q_and_indices(capture, geom)
    topk = base_indices.shape[1]
    # 7 rows: (1, 63, 65) length-truncated with OOB sentinel tail,
    #         (1, 63, 65) full-length with -1 masked tail, plus 1 empty row.
    specs = [
        (1, 1, 999_999_999),
        (63, 63, 999_999_999),
        (65, 65, 999_999_999),
        (1, topk, -1),
        (63, topk, -1),
        (65, topk, -1),
        (0, 0, 999_999_999),
    ]
    rows = len(specs)
    q_cpu = torch.stack(
        [q_full[r % 3] for r in range(6)] + [q_full[6]],
        dim=0,
    ).contiguous()
    selected = torch.empty((rows, topk), dtype=torch.int32)
    lengths_cpu = torch.empty((rows,), dtype=torch.int32)
    for r, (num_valid, row_len, tail_sentinel) in enumerate(specs):
        selected[r].fill_(tail_sentinel)
        if num_valid > 0:
            selected[r, :num_valid] = base_indices[r % 3, :num_valid]
        lengths_cpu[r] = row_len

    def _offset_ids(page_offset: int) -> torch.Tensor:
        out_ids = selected.clone()
        for r, (num_valid, _, _) in enumerate(specs):
            if num_valid > 0:
                valid = out_ids[r, :num_valid]
                out_ids[r, :num_valid] = torch.where(valid >= 0, valid + page_offset * 64, -1)
        return out_ids.cuda()

    k1_ids = _offset_ids(1)
    ids = _offset_ids(first_page)
    k1_program = compile_glm_sparse_mla_aot(
        geom, route=route, max_rows=rows, kv_cache=k1_fmt,
        plan_capacity_rows=1 if decode else None, live_rows=decode,
    )
    program = compile_glm_sparse_mla_aot(geom, route=route, max_rows=rows, kv_cache=bms_fmt, live_rows=decode)
    q, lens = q_cpu.cuda(), lengths_cpu.cuda()
    live = torch.tensor([rows], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q[:, :, :512].contiguous())
    scratch = torch.empty(
        max(p.scratch_bytes(rows)["scratch"] for p in (k1_program, program)),
        dtype=torch.uint8, device="cuda",
    )

    def run(p, cache, indices):
        args = (q, cache, indices, lens, out, scratch)
        if decode:
            p.launch(*args, live, scalars=(rows, 1))
        else:
            p.launch(*args, scalars=(rows,))

    # 1. Exact bitwise open-page K1 parity (with poisoned page 0 & sentinel tails).
    tail.copy_(open_pages)
    out.fill_(float("nan"))
    run(k1_program, k1_pool, k1_ids)
    expected = out.view(torch.int16).clone()
    out.fill_(float("nan"))
    run(program, pool, ids)
    assert torch.equal(out.view(torch.int16), expected)

    # 2. Sealed mixed pages: graph == eager, zero replay allocs, strict oracle, zero tail corruption.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(program, pool, ids)
    tail.copy_(mixed)
    out.fill_(float("nan"))
    torch.cuda.synchronize()
    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
    graph_result = out.clone()
    out.fill_(float("nan"))
    run(program, pool, ids)
    assert torch.equal(graph_result.view(torch.int16), out.view(torch.int16))
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[-1]) == 0

    # Length-truncated and -1-masked variants for identical num_valid must match bitwise.
    for j in range(3):
        assert torch.equal(out[j].view(torch.int16), out[j + 3].view(torch.int16))

    for r, (num_valid, _, _) in enumerate(specs):
        if num_valid == 0:
            continue
        sel = selected[r, :num_valid].long()
        oracle = _reference(q_cpu[r], sel, residual, means, rope, softmax_scale=geom.softmax_scale)
        relative_rmse = torch.linalg.vector_norm(out[r].cpu().float() - oracle) / torch.linalg.vector_norm(oracle)
        assert relative_rmse < 0.004, (bms_fmt, route, r, num_valid, float(relative_rmse))
        cosine = torch.nn.functional.cosine_similarity(out[r].cpu().float().flatten(), oracle.flatten(), dim=0)
        assert cosine > 0.9999, (bms_fmt, route, r, num_valid, float(cosine))

    if decode:
        # Verify zero tail corruption when live_rows < capacity.
        for live_n in (rows, 4, 1):
            live.fill_(live_n)
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out[:live_n].view(torch.int16), graph_result[:live_n].view(torch.int16))
            if live_n < rows:
                assert torch.isnan(out[live_n:]).all()
