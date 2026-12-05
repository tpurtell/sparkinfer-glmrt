"""SM121 qualification tests for Amazon Ergo native MXFP4 operators and rank-local kernels.

Requires real official Amazon-FMR/Ergo MXFP4 checkpoint weights via ERGO_CHECKPOINT
(and optional ERGO_LOCAL_CACHE) on a CUDA SM12x GPU. Never fabricates checkpoint
weights or EXL3 payloads.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from ..conftest import require_b12x

from scripts.qualify_ergo_sm121 import (
    EXPERTS,
    HIDDEN,
    TOPK,
    TP_SCHEMES,
    WIRE_FORMATS,
    ErgoRealWeights,
    decode_wire_torch,
    encode_wire_torch,
    error_metrics,
    make_routes,
    oracle_ergo_mxfp4_slice_gpu,
    oracle_ergo_tp_combine_canonical,
)


@pytest.fixture(scope="module")
def ergo_weights():
    require_b12x()
    snap = os.environ.get("ERGO_CHECKPOINT", "")
    cache = os.environ.get("ERGO_LOCAL_CACHE", "")
    if not ((snap and (Path(snap) / "config.json").is_file()) or (cache and (Path(cache) / "config.json").is_file())):
        pytest.skip("set ERGO_CHECKPOINT (or ERGO_LOCAL_CACHE) to the official Amazon-FMR/Ergo MXFP4 snapshot")
    return ErgoRealWeights(cache or None, snap or cache)


@pytest.mark.parametrize("width,begin,input_format", [
    (672, 3424, "fp8"),
    (704, 0, "fp8"),
    (1024, 0, "fp8"),
    (2048, 0, "bf16"),
    (4096, 0, "bf16"),
])
@pytest.mark.parametrize("wire_format", WIRE_FORMATS)
def test_ergo_mxfp4_real_checkpoint_oracle_and_spec_invariance(ergo_weights, width, begin, input_format, wire_format):
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot

    device = torch.device("cuda")
    planes = ergo_weights.slice_gpu(begin, width, device)
    x_bf16 = ergo_weights.x_bf16[:256].to(device)
    src = encode_wire_torch(x_bf16, "fp8") if input_format == "fp8" else x_bf16
    x_oracle = decode_wire_torch(src, "fp8", HIDDEN) if input_format == "fp8" else x_bf16.float()
    ids = ergo_weights.real_ids[:256].to(device)

    prog = compile_ergo_mxfp4_partials_aot(slice_width=width, input_format=input_format, format=wire_format, max_rows=4096)
    scratch = torch.empty(prog.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device=device)
    record_cols = HIDDEN if wire_format == "bf16" else prog.geometry["row_bytes"]
    out_dtype = torch.bfloat16 if wire_format == "bf16" else torch.uint8

    ref_full = oracle_ergo_mxfp4_slice_gpu(x_oracle, ids, *planes, quantize_activations=True)
    for m in (0, 1, 16, 39, 64, 67, 256):
        if m == 0:
            poison = torch.full((2, TOPK, record_cols), 0x5A if out_dtype == torch.uint8 else 1.5, dtype=out_dtype, device=device)
            snap = poison.clone()
            prog.launch(src, ids, *planes, torch.empty((0,), dtype=torch.uint32, device=device), poison, scratch, scalars=(0, 256))
            torch.cuda.synchronize()
            assert torch.equal(poison, snap)
            continue
        rm = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
        out = torch.empty((m, TOPK, record_cols), dtype=out_dtype, device=device)
        prog.launch(src[:m], ids[:m], *planes, rm, out, scratch, scalars=(m, m))
        torch.cuda.synchronize()

        obs = decode_wire_torch(out, wire_format, HIDDEN)
        want = decode_wire_torch(encode_wire_torch(ref_full[:m], wire_format), wire_format, HIDDEN)
        met = error_metrics(obs, want)
        assert met["finite"] and met["nonzero"] > 0
        assert met["cos_min"] > (0.999 if wire_format != "nvfp4" else 0.995), met

        # Bitwise spec == decode invariance for representative rows
        for r in sorted({0, min(15, m - 1), m - 1}):
            rm1 = torch.tensor([r], dtype=torch.int32, device=device).view(torch.uint32)
            o1 = torch.empty((1, TOPK, record_cols), dtype=out_dtype, device=device)
            prog.launch(src, ids, *planes, rm1, o1, scratch, scalars=(1, 256))
            torch.cuda.synchronize()
            assert torch.equal(out[r], o1[0])


@pytest.mark.parametrize("tp_name", ("tp6", "tp4"))
@pytest.mark.parametrize("wire_format", WIRE_FORMATS)
def test_ergo_mxfp4_full_tp_combine_and_frozen_graph_replay(ergo_weights, tp_name, wire_format):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot

    device = torch.device("cuda")
    spec = TP_SCHEMES[tp_name]
    inp = spec["input_format"]
    slices = spec["slices"]

    x_bf16 = ergo_weights.x_bf16[:64].to(device)
    src = encode_wire_torch(x_bf16, "fp8") if inp == "fp8" else x_bf16
    ids = ergo_weights.real_ids[:64].to(device)
    gamma = ergo_weights.real_gamma[:64].to(device)
    scale = ergo_weights.expert_output_norm_scale.to(device)
    rank_planes = [ergo_weights.slice_gpu(b, w, device) for b, w in slices]
    rank_progs = [compile_ergo_mxfp4_partials_aot(slice_width=w, input_format=inp, format=wire_format, max_rows=4096) for _, w in slices]
    comb = compile_ergo_tp_combine_aot(format=wire_format)
    scratch = torch.empty(max(p.scratch_bytes(4096)["scratch"] for p in rank_progs), dtype=torch.uint8, device=device)
    record_cols = HIDDEN if wire_format == "bf16" else rank_progs[0].geometry["row_bytes"]
    out_dtype = torch.bfloat16 if wire_format == "bf16" else torch.uint8

    rank_bufs = [torch.empty((64, TOPK, record_cols), dtype=out_dtype, device=device) for _ in slices]
    table = torch.tensor([b.data_ptr() for b in rank_bufs], dtype=torch.int64, device=device)
    rm = torch.arange(64, dtype=torch.int32, device=device).view(torch.uint32)
    out = torch.empty((64, HIDDEN), dtype=torch.bfloat16, device=device)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for p, pl, buf in zip(rank_progs, rank_planes, rank_bufs):
            p.launch(src, ids, *pl, rm, buf, scratch, scalars=(64, 64))
        comb.launch(table, rm, ids.view(torch.uint32), gamma, scale, out, scalars=(len(slices), 64, 64))
    stream.synchronize()

    dec_parts = [decode_wire_torch(b, wire_format, HIDDEN) for b in rank_bufs]
    tree_ref, torch_ref = oracle_ergo_tp_combine_canonical(dec_parts, scale, ids, gamma)
    assert torch.equal(out, tree_ref)
    met = error_metrics(out, torch_ref)
    assert met["cos_min"] > 0.99999 and met["rel_l2"] < 1e-3, met

    with kernel_resolution_guard(f"ergo_{tp_name}_{wire_format}_graph"):
        for live_m in (1, 16, 64):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for p, pl, buf in zip(rank_progs, rank_planes, rank_bufs):
                    p.launch(src, ids, *pl, rm, buf, scratch, scalars=(live_m, 64))
                comb.launch(table, rm, ids.view(torch.uint32), gamma, scale, out, scalars=(len(slices), live_m, 64))
            stream.synchronize()
            out[:live_m].zero_()
            st0 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()
            st1 = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert st1 == st0
            assert torch.equal(out[:live_m], tree_ref[:live_m])


def test_ergo_paged_attention_big_pid_64bit_addressing(ergo_weights):
    from b12x.integration.cuteafd import ergo_attention as ea

    device = torch.device("cuda")
    w0 = ergo_weights.load_layer0_attention(device)
    n_tok, heads = 128, 64
    rows = ergo_weights.tok_emb_f32[:n_tok].to(device)
    normed = torch.nn.functional.rms_norm(rows, (HIDDEN,), weight=w0["attention_norm.weight"], eps=1e-12).bfloat16()
    fused = torch.nn.functional.linear(normed, w0["attention.wqkv.weight"])
    pos = torch.arange(n_tok, dtype=torch.int64, device=device)
    cos_t, sin_t = ea.rotary_tables(pos)

    p_post = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache="bf16")
    p_attn = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache="bf16")
    rec_bytes = int(p_post.geometry["record_bytes"])
    page_bytes = 64 * rec_bytes
    pages_past_2gb = (2**31) // page_bytes + 32

    q_low = torch.empty((n_tok, heads, 128), dtype=torch.bfloat16, device=device)
    low_pool = torch.empty((2 * 64, rec_bytes // 2), dtype=torch.bfloat16, device=device)
    low_table = torch.arange(2, dtype=torch.int32, device=device)
    p_post.launch(fused, w0["attention.q_norm.weight"], w0["attention.k_norm.weight"], pos, cos_t, sin_t, pos, q_low, low_pool, scalars=[n_tok])
    out_low = torch.empty_like(q_low)
    p_attn.launch(q_low, low_pool, pos, low_table, out_low, scalars=[n_tok, 0])

    high_pages = torch.tensor([pages_past_2gb, pages_past_2gb + 5], dtype=torch.int32, device=device)
    assert int(high_pages[0].item()) * page_bytes > 2**31
    high_slots = high_pages[pos // 64].to(torch.int64) * 64 + (pos % 64)
    big_pool = torch.empty(((pages_past_2gb + 8) * 64, rec_bytes // 2), dtype=torch.bfloat16, device=device)
    q_high = torch.empty_like(q_low)
    p_post.launch(fused, w0["attention.q_norm.weight"], w0["attention.k_norm.weight"], pos, cos_t, sin_t, high_slots, q_high, big_pool, scalars=[n_tok])
    out_high = torch.empty_like(q_low)
    p_attn.launch(q_high, big_pool, pos, high_pages, out_high, scalars=[n_tok, 0])
    torch.cuda.synchronize()

    assert torch.equal(q_high, q_low)
    assert torch.equal(out_high, out_low)
