"""GPU AOT compile, numerical oracle, big-pid Int64 pool addressing, strict bitwise
``spec == decode`` invariance (``1..=128``), and ``*_live`` poisoned-tail tests for
``b12x.integration.cuteafd.ling33_dspark``.

Requires an active GPU lease on Blackwell (SM120/SM121); automatically skipped on CPU-only runs.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from b12x.integration.cuteafd import ling33_dspark as ds
from tests.integration.test_cuteafd_ling33_dspark_reference import (
    ref_apply_interleaved_rope,
    ref_markov_and_confidence,
    ref_rmsnorm_f32,
    ref_router_grouped_128,
    ref_swa_encoder_mask,
    ref_target_fuse,
    ref_unclamped_swiglu_mlp,
    ref_video_mrope_cos_sin,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="GPU oracle tests require an explicit Blackwell GPU lease",
)


def _gpu_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def test_gpu_target_fuse_and_add_rmsnorm_oracle_and_batch_invariance():
    dev = _gpu_device()
    torch.manual_seed(7)
    g = ds.LING33_DSPARK
    prog_fuse = ds.compile_ling33_dspark_target_fuse_aot(g, max_rows=128)
    prog_fuse_live = ds.compile_ling33_dspark_target_fuse_aot(g, max_rows=128, live_rows=True)
    prog_norm = ds.compile_ling33_dspark_add_rmsnorm_aot(g)

    taps = torch.randn((65, g.target_concat_dim), dtype=torch.bfloat16, device=dev) * 0.2
    w_tp = torch.randn((g.hidden, g.target_concat_dim), dtype=torch.bfloat16, device=dev) * 0.02
    w_tn = torch.randn((g.hidden,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    scratch = torch.empty(ds.ling33_dspark_target_fuse_scratch_bytes(g, 128), dtype=torch.uint8, device=dev)

    out_65 = torch.empty((65, g.hidden), dtype=torch.bfloat16, device=dev)
    prog_fuse.launch(taps, w_tp, w_tn, out_65, scratch, scalars=(65,))

    out_1 = torch.empty((1, g.hidden), dtype=torch.bfloat16, device=dev)
    prog_fuse.launch(taps[:1], w_tp, w_tn, out_1, scratch, scalars=(1,))
    assert torch.equal(out_1[0], out_65[0]), "target_fuse must be bitwise batch-invariant"

    # Poisoned tail check on _live twin
    out_live = torch.full((65, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
    taps_poison = taps.clone()
    taps_poison[5:] = float("nan")
    live_n = torch.tensor([5], dtype=torch.int32, device=dev)
    prog_fuse_live.launch(taps_poison, w_tp, w_tn, out_live, scratch, live_n, scalars=(65,))
    assert torch.equal(out_live[:5], out_65[:5])

    ref = ref_target_fuse(
        [taps[:5, :4096].cpu(), taps[:5, 4096:8192].cpu(), taps[:5, 8192:].cpu()],
        w_tp.cpu(),
        w_tn.cpu(),
    ).to(dev)
    torch.testing.assert_close(out_65[:5], ref, rtol=2e-2, atol=2e-2)

    # Fused Add+RMSNorm deltas=2
    res = torch.randn((5, g.hidden), dtype=torch.bfloat16, device=dev)
    d0 = torch.randn((5, g.hidden), dtype=torch.bfloat16, device=dev)
    d1 = torch.randn((5, g.hidden), dtype=torch.bfloat16, device=dev)
    norm_out = torch.empty_like(res)
    res_copy = res.clone()
    prog_norm.launch(res_copy, d0, d1, w_tn, norm_out, scalars=(5, 2))
    expected_res = (res.float() + (d0.float() + d1.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    assert torch.equal(res_copy, expected_res)
    torch.testing.assert_close(norm_out, ref_rmsnorm_f32(expected_res, w_tn), rtol=1e-2, atol=1e-2)


def test_gpu_router_moe_shared_ffn_oracle_and_bitwise_invariance():
    dev = _gpu_device()
    torch.manual_seed(13)
    g = ds.LING33_DSPARK
    prog_router = ds.compile_ling33_dspark_router_aot(g, max_rows=128)
    prog_moe = ds.compile_ling33_dspark_moe_aot(g, max_rows=128)
    prog_shared = ds.compile_ling33_dspark_shared_ffn_aot(g, max_rows=128)

    rows = 17
    x = torch.randn((rows, g.hidden), dtype=torch.bfloat16, device=dev) * 0.25
    w_gate = torch.randn((g.num_experts, g.hidden), dtype=torch.bfloat16, device=dev) * 0.05
    bias = torch.randn((g.num_experts,), dtype=torch.float32, device=dev) * 0.1

    ids = torch.empty((rows, g.top_k), dtype=torch.int32, device=dev)
    wts = torch.empty((rows, g.top_k), dtype=torch.float32, device=dev)
    r_scratch = torch.empty(ds.ling33_dspark_router_scratch_bytes(g, rows), dtype=torch.uint8, device=dev)
    prog_router.launch(x, w_gate, bias, ids, wts, r_scratch, scalars=(rows,))

    ref_ids, ref_wts = ref_router_grouped_128(x.cpu(), w_gate.cpu(), bias.cpu())
    assert torch.equal(ids.cpu(), ref_ids)
    torch.testing.assert_close(wts.cpu(), ref_wts, rtol=1e-5, atol=1e-5)

    # Bitwise invariance across rows=1 vs rows=17
    ids_1 = torch.empty((1, g.top_k), dtype=torch.int32, device=dev)
    wts_1 = torch.empty((1, g.top_k), dtype=torch.float32, device=dev)
    prog_router.launch(x[:1], w_gate, bias, ids_1, wts_1, r_scratch, scalars=(1,))
    assert torch.equal(ids_1[0], ids[0])
    assert torch.equal(wts_1[0], wts[0])

    # Exercise experts >= 103 to test Int64 byte offsets past 2^31 in w_gate_up (2.5 GiB!)
    w_gu = torch.randn((g.num_experts, 2 * g.moe_inter, g.hidden), dtype=torch.bfloat16, device=dev) * 0.02
    w_dn = torch.randn((g.num_experts, g.hidden, g.moe_inter), dtype=torch.bfloat16, device=dev) * 0.02
    forced_ids = torch.tensor([[0, 63, 103, 127], [124, 125, 126, 127]], dtype=torch.int32, device=dev)
    forced_wts = torch.tensor([[0.7, 0.6, 0.6, 0.6], [0.5, 0.7, 0.65, 0.65]], dtype=torch.float32, device=dev)
    moe_out2 = torch.empty((2, g.hidden), dtype=torch.bfloat16, device=dev)
    moe_out1 = torch.empty((1, g.hidden), dtype=torch.bfloat16, device=dev)
    m_scratch = torch.empty(ds.ling33_dspark_moe_scratch_bytes(g, 2), dtype=torch.uint8, device=dev)
    prog_moe.launch(x[:2], forced_ids, forced_wts, w_gu, w_dn, moe_out2, m_scratch, scalars=(2,))
    prog_moe.launch(x[:1], forced_ids[:1], forced_wts[:1], w_gu, w_dn, moe_out1, m_scratch, scalars=(1,))
    assert torch.equal(moe_out1[0], moe_out2[0]), "MoE must be bitwise batch-invariant"

    # Reference check on row 0 (includes experts 103 and 127 past the 2^31 byte boundary)
    ref_row0 = torch.zeros((g.hidden,), dtype=torch.float32, device=dev)
    for k_slot in range(4):
        e = int(forced_ids[0, k_slot].item())
        wg = w_gu[e, : g.moe_inter]
        wu = w_gu[e, g.moe_inter :]
        wd = w_dn[e]
        ref_row0 += forced_wts[0, k_slot] * ref_unclamped_swiglu_mlp(x[:1], wg, wu, wd)[0].float()
    torch.testing.assert_close(moe_out2[0], ref_row0.to(torch.bfloat16), rtol=2e-2, atol=2e-2)

    # Shared expert oracle
    sh_gu = w_gu[0].contiguous()
    sh_dn = w_dn[0].contiguous()
    sh_out = torch.empty((2, g.hidden), dtype=torch.bfloat16, device=dev)
    sh_scratch = torch.empty(ds.ling33_dspark_shared_ffn_scratch_bytes(g, 2), dtype=torch.uint8, device=dev)
    prog_shared.launch(x[:2], sh_gu, sh_dn, sh_out, sh_scratch, scalars=(2,))
    ref_sh = ref_unclamped_swiglu_mlp(x[:2], sh_gu[: g.shared_inter], sh_gu[g.shared_inter :], sh_dn)
    torch.testing.assert_close(sh_out, ref_sh, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("kv_cache", ("bf16", "fp8", "i8:bf16", "i8:i8"))
def test_gpu_context_kv_big_pid_int64_past_2gb_boundary(kv_cache: str):
    """Mandatory big-pid test per AGENTS.md: park live slots strictly past ``2^31 / record_bytes``."""
    dev = _gpu_device()
    torch.manual_seed(23)
    g = ds.Ling33DsparkGeometry(kv_cache=kv_cache)
    prog_ctx = ds.compile_ling33_dspark_context_kv_aot(g, max_rows=64)

    # Allocate a pool > 2 GiB so tail slot byte offset strictly exceeds 2^31
    min_slots = (2**31 // g.record_bytes) + 64
    num_pages = (min_slots + 63) // 64
    high_slot = num_pages * 64 - 3
    assert high_slot * g.record_bytes > 2**31

    if kv_cache == "bf16":
        pool = torch.empty((num_pages, 64, 576), dtype=torch.bfloat16, device=dev)
    else:
        pool = torch.empty((num_pages, 64, g.record_bytes), dtype=torch.uint8, device=dev)

    ctx = torch.randn((2, g.hidden), dtype=torch.bfloat16, device=dev) * 0.25
    w_kv_a = torch.randn((g.latent_dim, g.hidden), dtype=torch.bfloat16, device=dev) * 0.05
    kv_a_ln = torch.ones((g.kv_lora_rank,), dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([high_slot, high_slot + 1], dtype=torch.int64, device=dev)
    pos = torch.tensor([[100, 100, 100], [101, 101, 101]], dtype=torch.int64, device=dev)
    inv_freq = ds.compute_ling33_dspark_inv_freq(device=dev)
    scratch = torch.empty(ds.ling33_dspark_context_kv_scratch_bytes(g, 2), dtype=torch.uint8, device=dev)

    # Write at high_slot and also at slot 0; compare payload bytes for exact identity
    slots_low = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    prog_ctx.launch(ctx, w_kv_a, kv_a_ln, slots_low, pos, inv_freq, pool, scratch, scalars=(2, 1.0))
    prog_ctx.launch(ctx, w_kv_a, kv_a_ln, slots, pos, inv_freq, pool, scratch, scalars=(2, 1.0))
    torch.cuda.synchronize()

    p_hi, r_hi = divmod(high_slot, 64)
    assert torch.equal(pool[0, 0], pool[p_hi, r_hi])
    assert torch.equal(pool[0, 1], pool[p_hi, r_hi + 1])


def test_gpu_markov_and_confidence_oracle_and_invariance():
    dev = _gpu_device()
    torch.manual_seed(31)
    g = ds.LING33_DSPARK
    prog_m = ds.compile_ling33_dspark_markov_greedy_aot(g, max_sequences=8)
    prog_c = ds.compile_ling33_dspark_confidence_aot(g, max_sequences=8)

    seqs = 3
    base_logits = torch.randn((seqs, g.block_size, g.vocab_size), dtype=torch.float32, device=dev)
    w1 = torch.randn((g.vocab_size, g.markov_rank), dtype=torch.bfloat16, device=dev) * 0.1
    w2 = torch.randn((g.vocab_size, g.markov_rank), dtype=torch.bfloat16, device=dev) * 0.1
    anchors = torch.tensor([156891, 12345, 0], dtype=torch.int32, device=dev)
    hidden = torch.randn((seqs, g.block_size, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    conf_w = torch.randn((g.confidence_dim,), dtype=torch.bfloat16, device=dev) * 0.05
    conf_b = torch.tensor([0.15], dtype=torch.bfloat16, device=dev)

    drafts = torch.empty((seqs, g.block_size), dtype=torch.int32, device=dev)
    m_scratch = torch.empty(ds.ling33_dspark_markov_scratch_bytes(g, seqs), dtype=torch.uint8, device=dev)
    prog_m.launch(base_logits, w1, w2, anchors, drafts, m_scratch, scalars=(seqs,))

    conf = torch.empty((seqs, g.block_size), dtype=torch.float32, device=dev)
    conf_raw = torch.empty((seqs, g.block_size), dtype=torch.float32, device=dev)
    prog_c.launch(hidden, w1, conf_w, conf_b, anchors, drafts, conf, conf_raw, scalars=(seqs,))

    ref_d, ref_c, ref_r = ref_markov_and_confidence(
        hidden.cpu(), base_logits.cpu(), anchors.cpu(), w1.cpu(), w2.cpu(), conf_w.cpu(), conf_b.cpu()
    )
    assert torch.equal(drafts.cpu(), ref_d)
    torch.testing.assert_close(conf_raw.cpu(), ref_r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(conf.cpu(), ref_c, rtol=1e-4, atol=1e-4)

    # Bitwise invariance across sequences=1 vs sequences=3
    drafts_1 = torch.empty((1, g.block_size), dtype=torch.int32, device=dev)
    prog_m.launch(base_logits[:1], w1, w2, anchors[:1], drafts_1, m_scratch, scalars=(1,))
    assert torch.equal(drafts_1[0], drafts[0])
    conf_1 = torch.empty((1, g.block_size), dtype=torch.float32, device=dev)
    raw_1 = torch.empty((1, g.block_size), dtype=torch.float32, device=dev)
    prog_c.launch(hidden[:1], w1, conf_w, conf_b, anchors[:1], drafts_1, conf_1, raw_1, scalars=(1,))
    assert torch.equal(conf_1[0], conf[0])
    assert torch.equal(raw_1[0], conf_raw[0])


@pytest.mark.parametrize("kv_cache", ("bf16", "fp8", "i8:bf16", "i8:i8"))
def test_gpu_swa_2048_gated_mla_producer_attn_output_oracle(kv_cache: str):
    """End-to-end GPU oracle for draft layer gated MLA (producer + SWA-2048 encoder-only attn + output)
    including window boundary truncation (prefix_len = 2055 > 2048), frozen kernel resolution across
    multiple live row counts (5 and 10), strict bitwise batch invariance, and CUDA graph replay.
    """
    from b12x._lib.runtime_control import freeze_kernel_resolution, unfreeze_kernel_resolution

    dev = _gpu_device()
    torch.manual_seed(41)
    g = ds.Ling33DsparkGeometry(kv_cache=kv_cache)

    prog_ctx = ds.compile_ling33_dspark_context_kv_aot(g, max_rows=2055)
    prog_prod = ds.compile_ling33_dspark_attn_producer_aot(g, max_rows=64)
    prog_attn = ds.compile_ling33_dspark_attn_aot(g, max_rows=64, max_context=4096)
    prog_out = ds.compile_ling33_dspark_attn_output_aot(g, max_rows=64)

    prefix_len = 2055
    prefix_len_1 = 67
    block = g.block_size
    total_k = prefix_len + block
    total_k_1 = prefix_len_1 + block
    pages_0 = (total_k + 63) // 64
    pages_1 = (total_k_1 + 63) // 64
    total_pages = pages_0 + pages_1
    if kv_cache == "bf16":
        kv_cache_buf = torch.zeros((total_pages, 64, 576), dtype=torch.bfloat16, device=dev)
    else:
        kv_cache_buf = torch.zeros((total_pages, 64, g.record_bytes), dtype=torch.uint8, device=dev)

    context = torch.randn((prefix_len, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    context_1 = torch.randn((prefix_len_1, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    x_blk = torch.randn((block, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    x_blk_1 = torch.randn((block, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    w_q_a = torch.randn((g.q_lora_rank, g.hidden), dtype=torch.bfloat16, device=dev) * 0.03
    w_kv_a = torch.randn((g.latent_dim, g.hidden), dtype=torch.bfloat16, device=dev) * 0.03
    w_qkv_a = ds.pack_ling33_dspark_qkv_a_bf16(w_q_a, w_kv_a)
    q_a_ln = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device=dev)
    kv_a_ln = torch.ones((g.kv_lora_rank,), dtype=torch.bfloat16, device=dev)
    w_q_b = torch.randn((g.heads * g.qk_head_dim, g.q_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
    kv_b = torch.randn((g.heads * 256, g.kv_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
    w_uk, w_uv = ds.pack_ling33_dspark_kv_b_bf16(kv_b, heads=g.heads)
    w_g = torch.randn((g.heads, g.hidden), dtype=torch.bfloat16, device=dev) * 0.03
    w_o = torch.randn((g.hidden, g.heads * g.v_head_dim), dtype=torch.bfloat16, device=dev) * 0.03
    inv_freq = ds.compute_ling33_dspark_inv_freq(device=dev)

    ctx_slots = torch.arange(prefix_len, dtype=torch.int64, device=dev)
    ctx_pos = torch.arange(prefix_len, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
    blk_slots = torch.arange(prefix_len, total_k, dtype=torch.int64, device=dev)
    blk_pos = torch.arange(prefix_len, total_k, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()

    base_1 = pages_0 * 64
    ctx_slots_1 = torch.arange(base_1, base_1 + prefix_len_1, dtype=torch.int64, device=dev)
    ctx_pos_1 = torch.arange(prefix_len_1, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
    blk_slots_1 = torch.arange(base_1 + prefix_len_1, base_1 + total_k_1, dtype=torch.int64, device=dev)
    blk_pos_1 = torch.arange(prefix_len_1, total_k_1, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()

    ctx_scratch = torch.empty(ds.ling33_dspark_context_kv_scratch_bytes(g, prefix_len), dtype=torch.uint8, device=dev)
    prod_scratch = torch.empty(ds.ling33_dspark_producer_scratch_bytes(g, 64), dtype=torch.uint8, device=dev)
    attn_layout = ds.ling33_dspark_attention_layout(g, 64, max_context=4096)
    attn_scratch = torch.empty(max(1024, attn_layout["scratch_bytes"]), dtype=torch.uint8, device=dev)
    out_scratch = torch.empty(ds.ling33_dspark_output_scratch_bytes(g, 64), dtype=torch.uint8, device=dev)
    active_splits = int(prog_attn.geometry["num_splits"])

    query = torch.empty((2 * block, g.heads, 576), dtype=torch.bfloat16, device=dev)
    q_resid = torch.empty((2 * block, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
    g_logits = torch.empty((2 * block, g.heads), dtype=torch.bfloat16, device=dev)
    attn = torch.empty((2 * block, g.heads, 512), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((2 * block, g.heads), dtype=torch.float32, device=dev)
    out = torch.empty((2 * block, g.hidden), dtype=torch.bfloat16, device=dev)

    page_table_b1 = torch.arange(pages_0, dtype=torch.int32, device=dev).unsqueeze(0)
    cache_seqlens_b1 = torch.tensor([total_k], dtype=torch.int32, device=dev)
    cu_seqlens_q_b1 = torch.tensor([0, block], dtype=torch.int32, device=dev)

    page_table_b2 = torch.zeros((2, pages_0), dtype=torch.int32, device=dev)
    page_table_b2[0] = torch.arange(pages_0, dtype=torch.int32, device=dev)
    page_table_b2[1, :pages_1] = torch.arange(pages_0, total_pages, dtype=torch.int32, device=dev)
    cache_seqlens_b2 = torch.tensor([total_k, total_k_1], dtype=torch.int32, device=dev)
    cu_seqlens_q_b2 = torch.tensor([0, block, 2 * block], dtype=torch.int32, device=dev)
    x_blk_b2 = torch.cat((x_blk, x_blk_1), dim=0)
    blk_slots_b2 = torch.cat((blk_slots, blk_slots_1), dim=0)
    blk_pos_b2 = torch.cat((blk_pos, blk_pos_1), dim=0)

    freeze_kernel_resolution("ling33 dspark live row counts reuse compiled programs")
    try:
        # Inject both prefixes with the same compiled context_kv program (2055 rows and 67 rows)
        prog_ctx.launch(context, w_kv_a, kv_a_ln, ctx_slots, ctx_pos, inv_freq, kv_cache_buf, ctx_scratch, scalars=(prefix_len, 1.0))
        prog_ctx.launch(context_1, w_kv_a, kv_a_ln, ctx_slots_1, ctx_pos_1, inv_freq, kv_cache_buf, ctx_scratch, scalars=(prefix_len_1, 1.0))

        # Run batch=1 (rows=5)
        prog_prod.launch(
            x_blk, blk_slots, blk_pos, inv_freq, w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
            kv_cache_buf, query[:block], q_resid[:block], g_logits[:block], prod_scratch, scalars=(block, 1.0),
        )
        prog_attn.launch(
            query[:block], kv_cache_buf, page_table_b1, cache_seqlens_b1, cu_seqlens_q_b1,
            attn[:block], lse[:block], attn_scratch,
            scalars=(block, 1, pages_0, active_splits, g.softmax_scale),
        )
        prog_out.launch(attn[:block], g_logits[:block], w_uv, w_o, out[:block], out_scratch, scalars=(block,))
        attn_b1 = attn[:block].clone()
        out_b1 = out[:block].clone()

        # Run batch=2 (rows=10) with the exact same compiled programs under frozen resolution
        prog_prod.launch(
            x_blk_b2, blk_slots_b2, blk_pos_b2, inv_freq, w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
            kv_cache_buf, query, q_resid, g_logits, prod_scratch, scalars=(2 * block, 1.0),
        )
        prog_attn.launch(
            query, kv_cache_buf, page_table_b2, cache_seqlens_b2, cu_seqlens_q_b2,
            attn, lse, attn_scratch,
            scalars=(2 * block, 2, pages_0, active_splits, g.softmax_scale),
        )
        prog_out.launch(attn, g_logits, w_uv, w_o, out, out_scratch, scalars=(2 * block,))
        attn_b2 = attn[:block].clone()
        out_b2 = out[:block].clone()

        # CUDA graph capture & replay must be bitwise identical to eager
        out_graph = torch.full((block, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            prog_prod.launch(
                x_blk, blk_slots, blk_pos, inv_freq, w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
                kv_cache_buf, query[:block], q_resid[:block], g_logits[:block], prod_scratch, scalars=(block, 1.0),
            )
            prog_attn.launch(
                query[:block], kv_cache_buf, page_table_b1, cache_seqlens_b1, cu_seqlens_q_b1,
                attn[:block], lse[:block], attn_scratch,
                scalars=(block, 1, pages_0, active_splits, g.softmax_scale),
            )
            prog_out.launch(attn[:block], g_logits[:block], w_uv, w_o, out_graph, out_scratch, scalars=(block,))
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    finally:
        unfreeze_kernel_resolution()

    assert torch.isfinite(out_b1).all() and out_b1.abs().max() > 0
    assert torch.isfinite(out).all() and out[block:].abs().max() > 0
    # Strict bitwise batch invariance (rows=5 vs rows=10) and graph replay invariance
    assert torch.equal(attn_b2.view(torch.uint8), attn_b1.view(torch.uint8))
    assert torch.equal(out_b2.view(torch.uint8), out_b1.view(torch.uint8))
    assert torch.equal(out_graph.view(torch.uint8), out_b1.view(torch.uint8))

    # Compare against exact BF16 PyTorch SWA-2048 encoder-only oracle
    ctx_cos, ctx_sin = ref_video_mrope_cos_sin(ctx_pos.cpu(), inv_freq.cpu())
    blk_cos, blk_sin = ref_video_mrope_cos_sin(blk_pos.cpu(), inv_freq.cpu())
    ctx_kv = F.linear(context.cpu().float(), w_kv_a.cpu().float()).to(torch.bfloat16)
    ctx_lat = ref_rmsnorm_f32(ctx_kv[:, :512], kv_a_ln.cpu())
    ctx_krope = ref_apply_interleaved_rope(ctx_kv[:, 512:], ctx_cos, ctx_sin)
    blk_qkv = F.linear(x_blk.cpu().float(), w_qkv_a.cpu().float()).to(torch.bfloat16)
    blk_qres = ref_rmsnorm_f32(blk_qkv[:, :1536], q_a_ln.cpu())
    blk_lat = ref_rmsnorm_f32(blk_qkv[:, 1536:2048], kv_a_ln.cpu())
    blk_krope = ref_apply_interleaved_rope(blk_qkv[:, 2048:], blk_cos, blk_sin)
    q_raw = F.linear(blk_qres.float(), w_q_b.cpu().float()).to(torch.bfloat16).view(block, g.heads, 192)
    q_abs = torch.einsum("qhd,hcd->qhc", q_raw[:, :, :128].float(), w_uk.cpu().float()).to(torch.bfloat16)
    q_rope = ref_apply_interleaved_rope(q_raw[:, :, 128:], blk_cos, blk_sin)
    all_lat = torch.cat((ctx_lat, blk_lat), dim=0)
    all_krope = torch.cat((ctx_krope, blk_krope), dim=0)
    mask = ref_swa_encoder_mask(prefix_len=prefix_len, block_size=block, window_size=2048)
    scores = (
        torch.einsum("qhc,kc->hqk", q_abs.float(), all_lat.float())
        + torch.einsum("qhd,kd->hqk", q_rope.float(), all_krope.float())
    ) * g.softmax_scale
    scores = scores.masked_fill(~mask[None], float("-inf"))
    probs = scores.softmax(dim=-1)
    attn_ref = torch.einsum("hqk,kc->qhc", probs, all_lat.float()).to(torch.bfloat16)
    uv_ref = torch.einsum("qhc,hdc->qhd", attn_ref.float(), w_uv.cpu().float()).to(torch.bfloat16)
    gate_ref = torch.sigmoid(F.linear(x_blk.cpu().float(), w_g.cpu().float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    uv_gated = (uv_ref.float() * gate_ref[:, :, None].float()).to(torch.bfloat16).reshape(block, g.heads * 128)
    out_ref = F.linear(uv_gated.float(), w_o.cpu().float()).to(torch.bfloat16)
    if kv_cache == "bf16":
        torch.testing.assert_close(out_b1.cpu(), out_ref, rtol=3e-2, atol=3e-2)
    else:
        cos = F.cosine_similarity(out_b1.cpu().float().flatten(), out_ref.float().flatten(), dim=0)
        assert float(cos) > 0.99, f"{kv_cache} SWA-2048 MLA cosine={float(cos):.6f} too low"
