"""Plain K1 sparse MLA-DSA double-buffered TMA gather qualification (#431).

Covers all six plain integer K1 sparse MLA formats across GLM 5.3 (with RoPE)
and GLM 5.3 Flash (no RoPE):
  - GLM53: ``i4:i8``, ``i4:bf16``, ``i8:i8``, ``i8:bf16``
  - GLMF:  ``i4``, ``i8``

Set ``B12X_BMS_MLA_CAPTURE`` to a real sparse MLA safetensors capture to run the
GPU tests on captured activations; otherwise a deterministic synthetic fixture
of matching geometry is used so CI never silently skips coverage.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from b12x.attention._shared import kv_int_quant as k1
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot


_K1_FORMATS = [
    pytest.param(GLM53, "i4:i8", 352, 0, id="glm53-i4-i8"),
    pytest.param(GLM53, "i4:bf16", 416, 0, id="glm53-i4-bf16"),
    pytest.param(GLM53, "i8:i8", 608, 0, id="glm53-i8-i8"),
    pytest.param(GLM53, "i8:bf16", 672, 256, id="glm53-i8-bf16"),
    pytest.param(GLM53_FLASH, "i4", 288, 0, id="glmf-i4"),
    pytest.param(GLM53_FLASH, "i8", 544, 0, id="glmf-i8"),
]


@pytest.mark.parametrize("geom,kv_cache,record_bytes,expect_q_prefix", _K1_FORMATS)
@pytest.mark.parametrize("sm_count", [48, 170])
def test_sparse_k1_tma_plan_contract(
    monkeypatch, geom, kv_cache, record_bytes, expect_q_prefix, sm_count
):
    from b12x.attention._shared.mla.smem import SM120_SMEM_CARVEOUT_BYTES
    from b12x.integration.cuteafd import glm_sparse_mla

    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("queried host CUDA"))
    monkeypatch.setattr(glm_sparse_mla, "compile_program", lambda launch, **kw: (launch, kw["scratch"]))

    program, _ = compile_glm_sparse_mla_aot(
        geom, route="decode", max_rows=64, kv_cache=kv_cache, live_rows=True, sm_count=sm_count
    )
    assert program.inner.kv_page_bytes == 64 * record_bytes
    for kernel in program.inner.kernels:
        assert kernel.int_ring is True
        assert kernel.int_tma is True
        assert kernel.bms_staged is False
        assert kernel.int_tma_ring is True
        assert kernel.traits.inline_bms is False
        assert kernel.traits.q_reg_prefix == expect_q_prefix
        assert kernel.traits.kv_gmem_stride == record_bytes
        assert kernel.traits.kv_smem_stride == record_bytes
        assert kernel.layout.kv_bufs == 2
        assert kernel.layout.total_bytes < SM120_SMEM_CARVEOUT_BYTES


@pytest.mark.parametrize("arch", [120, 121])
def test_sparse_k1_tma_offline_aot_export(tmp_path, arch):
    """Offline CPU AOT export + header/ELF validation for all six plain K1 formats."""
    script = f"""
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
cases = (
    (GLM53, "i4:i8"),
    (GLM53, "i4:bf16"),
    (GLM53, "i8:i8"),
    (GLM53, "i8:bf16"),
    (GLM53_FLASH, "i4"),
    (GLM53_FLASH, "i8"),
)
for geom, kv_cache in cases:
    stem = f"k1_tma_{{arch}}_{{geom.name}}_{{kv_cache.replace(':', '_')}}_decode"
    with exportable_compilation():
        prog = compile_glm_sparse_mla_aot(
            geom,
            route="decode",
            max_rows=64,
            kv_cache=kv_cache,
            live_rows=True,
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
def capture_or_fixture():
    path = os.environ.get("B12X_BMS_MLA_CAPTURE")
    if path:
        from safetensors.torch import load_file

        data = load_file(path)
        assert data["latent"].shape[1:] == (512,) and len(data["latent"]) % 64 == 0
        assert data["q"].shape[1:] == (GLM53.heads, 576)
        assert data["indices"].shape == (len(data["q"]), GLM53.index_topk)
        return data
    gen = torch.Generator().manual_seed(431)
    pages = 40
    slots = pages * 64
    latent = (torch.randn((slots, 512), generator=gen) * 0.5).to(torch.bfloat16)
    rope = (torch.randn((slots, 64), generator=gen) * 0.5).to(torch.bfloat16)
    rows = 64
    q = (torch.randn((rows, GLM53.heads, 576), generator=gen) * 0.3).to(torch.bfloat16)
    indices = torch.randint(0, slots, (rows, GLM53.index_topk), generator=gen, dtype=torch.int32)
    return {"latent": latent, "rope": rope, "q": q, "indices": indices}


def _pack_k1_pages(data, geom, kv_cache: str):
    rope_dim = 0 if geom.latent_dim == 512 else 64
    layout = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    latent = data["latent"]
    rope = data["rope"] if rope_dim else None
    records = k1.pack_mla_record_torch(latent, rope, layout)
    lat_u, rope_u = k1.unpack_mla_record_torch(records, layout)
    pages = records.reshape(-1, 64 * layout.record_bytes).contiguous()
    return layout, pages, lat_u.float(), (rope_u.float() if rope_u is not None else None)


def _reference_k1(q, selected, lat_f32, rope_f32, *, softmax_scale: float):
    k_lat = lat_f32[selected]
    logits = q[:, :512].float() @ k_lat.T
    if rope_f32 is not None:
        logits = logits + q[:, 512:].float() @ rope_f32[selected].T
    return torch.softmax(logits * softmax_scale, dim=-1) @ k_lat


def _prepare_q_and_indices(data, geom):
    q = data["q"][:, :, : geom.latent_dim].contiguous()
    topk = int(getattr(geom, "sparse_topk", geom.index_topk))
    indices = data["indices"].clone()
    if topk > indices.shape[1]:
        pad = torch.full((len(indices), topk - indices.shape[1]), -1, dtype=indices.dtype)
        open_tail = min(int(getattr(geom, "index_kpool", 1)) - 1, pad.shape[1])
        if open_tail > 0:
            pad[:, :open_tail] = indices[:, :open_tail]
        indices = torch.cat((indices, pad), dim=1)
    return q, indices


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("geom,kv_cache,_rec,_qpref", _K1_FORMATS)
def test_sparse_k1_tma_decode_big_pid_graph_and_invariance(
    capture_or_fixture, geom, kv_cache, _rec, _qpref
):
    """Poisoned >4 GiB Int64 pool, graph==eager, oracle, and 7-width frozen invariance."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    layout, pages, lat_f32, rope_f32 = _pack_k1_pages(capture_or_fixture, geom, kv_cache)
    stride = 64 * layout.record_bytes
    first_page = (1 << 32) // stride + 1
    assert first_page * stride > (1 << 32)

    pool = torch.empty((first_page + len(pages), stride), device="cuda", dtype=torch.uint8)
    pool.fill_(0xFF)
    pool[first_page:].copy_(pages)

    q_cpu, selected = _prepare_q_and_indices(capture_or_fixture, geom)
    selected[0, :80] = selected[0, 2047].item()
    selected[0, 999] = -1
    selected[1] = selected[1, 2047].item()
    lengths = torch.full((len(selected),), selected.shape[1], dtype=torch.int32)
    lengths[-1] = 0
    ids = torch.where(selected >= 0, selected + first_page * 64, -1).cuda()
    rows = len(selected)

    program = compile_glm_sparse_mla_aot(
        geom, route="decode", max_rows=rows, kv_cache=kv_cache, live_rows=True
    )
    q, lens = q_cpu.cuda(), lengths.cuda()
    live = torch.tensor([rows], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q[:, :, :512].contiguous())
    scratch = torch.empty(program.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")

    for plan_rows in (1, 8, rows):
        out.fill_(float("nan"))
        program.launch(q, pool, ids, lens, out, scratch, live, scalars=(rows, plan_rows))
        eager = out.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            program.launch(q, pool, ids, lens, out, scratch, live, scalars=(rows, plan_rows))
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
        assert torch.isfinite(out).all() and torch.count_nonzero(out[-1]) == 0

        # Check representative rows (adversarial duplicate/masked/repeated + tail) against FP32 oracle.
        for i in (0, 1, 2, rows // 2, rows - 2):
            sel = selected[i]
            oracle = _reference_k1(
                q_cpu[i], sel[sel >= 0].long(), lat_f32, rope_f32, softmax_scale=geom.softmax_scale
            )
            rel_rmse = torch.linalg.vector_norm(out[i].cpu().float() - oracle) / torch.linalg.vector_norm(oracle)
            assert rel_rmse < 0.004, (kv_cache, plan_rows, i, float(rel_rmse))
            cosine = torch.nn.functional.cosine_similarity(out[i].cpu().float().flatten(), oracle.flatten(), dim=0)
            assert cosine > 0.9999, (kv_cache, plan_rows, i, float(cosine))

        if plan_rows == 1:
            with kernel_resolution_guard("K1 TMA decode graph replay must stay frozen"):
                for live_n in (64, 32, 16, 8, 4, 2, 1):
                    if live_n > rows:
                        continue
                    live.fill_(live_n)
                    out.fill_(float("nan"))
                    torch.cuda.synchronize()
                    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
                    assert torch.equal(
                        out[:live_n].view(torch.int16),
                        eager[:live_n].view(torch.int16),
                    ), f"spec/decode bitwise drift at {kv_cache} live_n={live_n}"
                    if live_n < rows:
                        assert torch.isnan(out[live_n:]).all()
            live.fill_(rows)

    del pool
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("geom,kv_cache,_rec,_qpref", _K1_FORMATS)
@pytest.mark.parametrize("route", ["decode", "prefill"])
def test_sparse_k1_tma_ragged_final_tiles(
    capture_or_fixture, geom, kv_cache, _rec, _qpref, route
):
    """Ragged final tiles (1, 63, 65 valid) with OOB sentinel vs -1 masked tails + empty 0."""
    layout, pages, lat_f32, rope_f32 = _pack_k1_pages(capture_or_fixture, geom, kv_cache)
    stride = 64 * layout.record_bytes
    decode = route == "decode"
    first_page = (1 << 32) // stride + 1 if decode else 1
    if decode:
        assert first_page * stride > (1 << 32)

    pool = torch.empty((first_page + len(pages), stride), device="cuda", dtype=torch.uint8)
    pool.fill_(0xFF)
    pool[first_page:].copy_(pages)

    q_full, base_indices = _prepare_q_and_indices(capture_or_fixture, geom)
    topk = base_indices.shape[1]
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
    q_cpu = torch.stack([q_full[r % 3] for r in range(6)] + [q_full[6]], dim=0).contiguous()
    selected = torch.empty((rows, topk), dtype=torch.int32)
    lengths_cpu = torch.empty((rows,), dtype=torch.int32)
    for r, (num_valid, row_len, tail_sentinel) in enumerate(specs):
        selected[r].fill_(tail_sentinel)
        if num_valid > 0:
            selected[r, :num_valid] = base_indices[r % 3, :num_valid]
        lengths_cpu[r] = row_len

    ids = selected.clone()
    for r, (num_valid, _, _) in enumerate(specs):
        if num_valid > 0:
            valid = ids[r, :num_valid]
            ids[r, :num_valid] = torch.where(valid >= 0, valid + first_page * 64, -1)
    ids = ids.cuda()

    program = compile_glm_sparse_mla_aot(
        geom, route=route, max_rows=rows, kv_cache=kv_cache, live_rows=decode
    )
    q, lens = q_cpu.cuda(), lengths_cpu.cuda()
    live = torch.tensor([rows], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q[:, :, :512].contiguous())
    scratch = torch.empty(program.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")

    def run():
        args = (q, pool, ids, lens, out, scratch)
        if decode:
            program.launch(*args, live, scalars=(rows, 1))
        else:
            program.launch(*args, scalars=(rows,))

    out.fill_(float("nan"))
    run()
    eager = out.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(float("nan"))
    torch.cuda.synchronize()
    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
    assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[-1]) == 0

    for j in range(3):
        assert torch.equal(out[j].view(torch.int16), out[j + 3].view(torch.int16))

    for r, (num_valid, _, _) in enumerate(specs):
        if num_valid == 0:
            continue
        sel = selected[r, :num_valid].long()
        oracle = _reference_k1(
            q_cpu[r], sel, lat_f32, rope_f32, softmax_scale=geom.softmax_scale
        )
        rel_rmse = torch.linalg.vector_norm(out[r].cpu().float() - oracle) / torch.linalg.vector_norm(oracle)
        assert rel_rmse < 0.004, (kv_cache, route, r, num_valid, float(rel_rmse))
        cosine = torch.nn.functional.cosine_similarity(out[r].cpu().float().flatten(), oracle.flatten(), dim=0)
        assert cosine > 0.9999, (kv_cache, route, r, num_valid, float(cosine))

    if decode:
        for live_n in (rows, 4, 1):
            live.fill_(live_n)
            out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(out[:live_n].view(torch.int16), eager[:live_n].view(torch.int16))
            if live_n < rows:
                assert torch.isnan(out[live_n:]).all()

    del pool
    torch.cuda.empty_cache()
