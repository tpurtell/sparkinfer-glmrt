"""GPU AOT compile, numerical oracle, big-pid Int64 pool addressing, ring-wrapped
34-entry aliased SWA-2048 windowing, full 158-program inventory launch (h=64 & h=32,
exact + all 11 *_live poisoned tails), strict bitwise ``spec == decode`` invariance
across ``1..=128``, and CUDA graph replay tests for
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

_WIDTHS_1_TO_128 = (1, 5, 10, 17, 64, 65, 128)


def _gpu_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _alloc_kv_pool(g: ds.Ling33DsparkGeometry, num_pages: int, dev: torch.device, *, zero: bool = False) -> torch.Tensor:
    shape = (num_pages, 64, 576) if g.kv_cache == "bf16" else (num_pages, 64, g.record_bytes)
    dtype = torch.bfloat16 if g.kv_cache == "bf16" else torch.uint8
    return torch.zeros(shape, dtype=dtype, device=dev) if zero else torch.empty(shape, dtype=dtype, device=dev)


def _ref_clamped_swiglu_mlp(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    limit: float = 10.0,
) -> torch.Tensor:
    xf = x.float()
    g = F.linear(xf, w_gate.float()).to(torch.bfloat16).float().clamp(max=limit)
    u = F.linear(xf, w_up.float()).to(torch.bfloat16).float().clamp(min=-limit, max=limit)
    act = (F.silu(g) * u).to(torch.bfloat16)
    return F.linear(act.float(), w_down.float()).to(torch.bfloat16)


def test_gpu_target_fuse_and_add_rmsnorm_oracle_and_batch_invariance():
    dev = _gpu_device()
    torch.manual_seed(7)
    g = ds.LING33_DSPARK
    prog_fuse = ds.compile_ling33_dspark_target_fuse_aot(g, max_rows=128)
    prog_fuse_live = ds.compile_ling33_dspark_target_fuse_aot(g, max_rows=128, live_rows=True)
    prog_norm = ds.compile_ling33_dspark_add_rmsnorm_aot(g)

    taps = torch.randn((128, g.target_concat_dim), dtype=torch.bfloat16, device=dev) * 0.2
    w_tp = torch.randn((g.hidden, g.target_concat_dim), dtype=torch.bfloat16, device=dev) * 0.02
    w_tn = torch.randn((g.hidden,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    scratch = torch.empty(ds.ling33_dspark_target_fuse_scratch_bytes(g, 128), dtype=torch.uint8, device=dev)

    out_128 = torch.empty((128, g.hidden), dtype=torch.bfloat16, device=dev)
    prog_fuse.launch(taps, w_tp, w_tn, out_128, scratch, scalars=(128,))

    for w in _WIDTHS_1_TO_128:
        out_w = torch.empty((w, g.hidden), dtype=torch.bfloat16, device=dev)
        prog_fuse.launch(taps[:w], w_tp, w_tn, out_w, scratch, scalars=(w,))
        assert torch.equal(out_w, out_128[:w]), f"target_fuse width invariance failed at w={w}"

    # Poisoned tail check on _live twin
    out_live = torch.full((128, g.hidden), 42.0, dtype=torch.bfloat16, device=dev)
    taps_poison = taps.clone()
    taps_poison[5:] = float("nan")
    live_n = torch.tensor([5], dtype=torch.int32, device=dev)
    prog_fuse_live.launch(taps_poison, w_tp, w_tn, out_live, scratch, live_n, scalars=(128,))
    assert torch.equal(out_live[:5], out_128[:5])
    assert (out_live[5:] == 42.0).all()

    ref = ref_target_fuse(
        [taps[:5, :4096].cpu(), taps[:5, 4096:8192].cpu(), taps[:5, 8192:].cpu()],
        w_tp.cpu(),
        w_tn.cpu(),
    ).to(dev)
    torch.testing.assert_close(out_128[:5], ref, rtol=2e-2, atol=2e-2)

    # Fused Add+RMSNorm across deltas = 0, 1, 2 and widths 1..=128
    res = torch.randn((128, g.hidden), dtype=torch.bfloat16, device=dev)
    d0 = torch.randn((128, g.hidden), dtype=torch.bfloat16, device=dev)
    d1 = torch.randn((128, g.hidden), dtype=torch.bfloat16, device=dev)
    for deltas in (0, 1, 2):
        res_128 = res.clone()
        norm_128 = torch.empty_like(res)
        prog_norm.launch(res_128, d0, d1, w_tn, norm_128, scalars=(128, deltas))
        if deltas == 0:
            expected_res = res
        elif deltas == 1:
            expected_res = (res.float() + d0.float()).to(torch.bfloat16)
        else:
            expected_res = (res.float() + (d0.float() + d1.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
        assert torch.equal(res_128, expected_res)
        torch.testing.assert_close(norm_128[:8], ref_rmsnorm_f32(expected_res[:8], w_tn), rtol=1e-2, atol=1e-2)
        for w in _WIDTHS_1_TO_128:
            res_w = res[:w].clone()
            norm_w = torch.empty((w, g.hidden), dtype=torch.bfloat16, device=dev)
            prog_norm.launch(res_w, d0[:w], d1[:w], w_tn, norm_w, scalars=(w, deltas))
            assert torch.equal(res_w, res_128[:w])
            assert torch.equal(norm_w, norm_128[:w])


def test_gpu_router_moe_shared_ffn_oracle_and_bitwise_invariance():
    dev = _gpu_device()
    torch.manual_seed(13)
    g = ds.LING33_DSPARK
    prog_router = ds.compile_ling33_dspark_router_aot(g, max_rows=128)
    prog_moe = ds.compile_ling33_dspark_moe_aot(g, max_rows=128)
    prog_shared = ds.compile_ling33_dspark_shared_ffn_aot(g, max_rows=128)

    x = torch.randn((128, g.hidden), dtype=torch.bfloat16, device=dev) * 0.25
    # Row 1 carries large magnitude so pre-activations exceed 10.0, proving unclamped SwiGLU on GPU
    x[1] = torch.randn((g.hidden,), dtype=torch.bfloat16, device=dev) * 14.0
    w_gate = torch.randn((g.num_experts, g.hidden), dtype=torch.bfloat16, device=dev) * 0.05
    bias = torch.randn((g.num_experts,), dtype=torch.float32, device=dev) * 0.1

    ids_128 = torch.empty((128, g.top_k), dtype=torch.int32, device=dev)
    wts_128 = torch.empty((128, g.top_k), dtype=torch.float32, device=dev)
    r_scratch = torch.empty(ds.ling33_dspark_router_scratch_bytes(g, 128), dtype=torch.uint8, device=dev)
    prog_router.launch(x, w_gate, bias, ids_128, wts_128, r_scratch, scalars=(128,))

    ref_ids, ref_wts = ref_router_grouped_128(x[:17].cpu(), w_gate.cpu(), bias.cpu())
    assert torch.equal(ids_128[:17].cpu(), ref_ids)
    torch.testing.assert_close(wts_128[:17].cpu(), ref_wts, rtol=1e-5, atol=1e-5)

    for w in _WIDTHS_1_TO_128:
        ids_w = torch.empty((w, g.top_k), dtype=torch.int32, device=dev)
        wts_w = torch.empty((w, g.top_k), dtype=torch.float32, device=dev)
        prog_router.launch(x[:w], w_gate, bias, ids_w, wts_w, r_scratch, scalars=(w,))
        assert torch.equal(ids_w, ids_128[:w])
        assert torch.equal(wts_w, wts_128[:w])

    # Exercise experts >= 103 to test Int64 byte offsets past 2^31 in w_gate_up (2.5 GiB!)
    w_gu = torch.randn((g.num_experts, 2 * g.moe_inter, g.hidden), dtype=torch.bfloat16, device=dev) * 0.02
    w_dn = torch.randn((g.num_experts, g.hidden, g.moe_inter), dtype=torch.bfloat16, device=dev) * 0.02
    forced_ids = ids_128.clone()
    forced_ids[0] = torch.tensor([0, 63, 103, 127], dtype=torch.int32, device=dev)
    forced_ids[1] = torch.tensor([124, 125, 126, 127], dtype=torch.int32, device=dev)
    forced_wts = wts_128.clone()
    forced_wts[0] = torch.tensor([0.7, 0.6, 0.6, 0.6], dtype=torch.float32, device=dev)
    forced_wts[1] = torch.tensor([0.5, 0.7, 0.65, 0.65], dtype=torch.float32, device=dev)

    # Confirm row 1 truly exceeds the 10.0 clamp threshold on GPU
    gate_pre_1 = F.linear(x[1:2].float(), w_gu[127, : g.moe_inter].float())
    up_pre_1 = F.linear(x[1:2].float(), w_gu[127, g.moe_inter :].float())
    assert float(gate_pre_1.max()) > 15.0 and float(up_pre_1.abs().max()) > 15.0

    moe_128 = torch.empty((128, g.hidden), dtype=torch.bfloat16, device=dev)
    m_scratch = torch.empty(ds.ling33_dspark_moe_scratch_bytes(g, 128), dtype=torch.uint8, device=dev)
    prog_moe.launch(x, forced_ids, forced_wts, w_gu, w_dn, moe_128, m_scratch, scalars=(128,))

    for w in _WIDTHS_1_TO_128:
        moe_w = torch.empty((w, g.hidden), dtype=torch.bfloat16, device=dev)
        prog_moe.launch(x[:w], forced_ids[:w], forced_wts[:w], w_gu, w_dn, moe_w, m_scratch, scalars=(w,))
        assert torch.equal(moe_w, moe_128[:w]), f"MoE width invariance failed at w={w}"

    # Tight oracle check on row 0 (normal magnitude, includes experts 103 & 127 past 2^31)
    ref_row0 = torch.zeros((g.hidden,), dtype=torch.float32, device=dev)
    for k_slot in range(4):
        e = int(forced_ids[0, k_slot].item())
        ref_row0 += forced_wts[0, k_slot] * ref_unclamped_swiglu_mlp(
            x[:1], w_gu[e, : g.moe_inter], w_gu[e, g.moe_inter :], w_dn[e]
        )[0].float()
    torch.testing.assert_close(moe_128[0], ref_row0.to(torch.bfloat16), rtol=3e-3, atol=3e-3)

    # Unclamped SwiGLU proof on row 1 (pre-activations > 15.0)
    ref_row1 = torch.zeros((g.hidden,), dtype=torch.float32, device=dev)
    ref_row1_clamped = torch.zeros((g.hidden,), dtype=torch.float32, device=dev)
    for k_slot in range(4):
        e = int(forced_ids[1, k_slot].item())
        wg, wu, wd = w_gu[e, : g.moe_inter], w_gu[e, g.moe_inter :], w_dn[e]
        ref_row1 += forced_wts[1, k_slot] * ref_unclamped_swiglu_mlp(x[1:2], wg, wu, wd)[0].float()
        ref_row1_clamped += forced_wts[1, k_slot] * _ref_clamped_swiglu_mlp(x[1:2], wg, wu, wd, limit=10.0)[0].float()
    torch.testing.assert_close(moe_128[1], ref_row1.to(torch.bfloat16), rtol=1.5e-2, atol=5e-2)
    clamp_rel_diff = (moe_128[1].float() - ref_row1_clamped).norm() / ref_row1.norm()
    assert float(clamp_rel_diff) > 0.25, f"unclamped MoE row must diverge sharply from clamp=10 (got {float(clamp_rel_diff):.4f})"

    # Shared expert oracle (normal + unclamped row 1) and width invariance
    sh_gu = w_gu[127].contiguous()
    sh_dn = w_dn[127].contiguous()
    sh_128 = torch.empty((128, g.hidden), dtype=torch.bfloat16, device=dev)
    sh_scratch = torch.empty(ds.ling33_dspark_shared_ffn_scratch_bytes(g, 128), dtype=torch.uint8, device=dev)
    prog_shared.launch(x, sh_gu, sh_dn, sh_128, sh_scratch, scalars=(128,))
    ref_sh0 = ref_unclamped_swiglu_mlp(x[:1], sh_gu[: g.shared_inter], sh_gu[g.shared_inter :], sh_dn)[0]
    ref_sh1 = ref_unclamped_swiglu_mlp(x[1:2], sh_gu[: g.shared_inter], sh_gu[g.shared_inter :], sh_dn)[0]
    ref_sh1_clamped = _ref_clamped_swiglu_mlp(x[1:2], sh_gu[: g.shared_inter], sh_gu[g.shared_inter :], sh_dn, limit=10.0)[0]
    torch.testing.assert_close(sh_128[0], ref_sh0, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(sh_128[1], ref_sh1, rtol=1.5e-2, atol=1e-1)
    assert float(F.cosine_similarity(sh_128[1].float(), ref_sh1.float(), dim=0)) >= 0.9999
    assert float((sh_128[1].float() - ref_sh1_clamped.float()).norm() / ref_sh1.float().norm()) > 0.25

    for w in _WIDTHS_1_TO_128:
        sh_w = torch.empty((w, g.hidden), dtype=torch.bfloat16, device=dev)
        prog_shared.launch(x[:w], sh_gu, sh_dn, sh_w, sh_scratch, scalars=(w,))
        assert torch.equal(sh_w, sh_128[:w])


@pytest.mark.parametrize("kv_cache", ("bf16", "fp8", "i8:bf16", "i8:i8"))
def test_gpu_context_kv_big_pid_int64_past_2gb_boundary(kv_cache: str):
    """Mandatory big-pid test per AGENTS.md: park live slots strictly past ``2^31 / record_bytes``."""
    dev = _gpu_device()
    torch.manual_seed(23)
    g = ds.Ling33DsparkGeometry(kv_cache=kv_cache)
    prog_ctx = ds.compile_ling33_dspark_context_kv_aot(g, max_rows=64)

    min_slots = (2**31 // g.record_bytes) + 64
    num_pages = (min_slots + 63) // 64
    high_slot = num_pages * 64 - 3
    assert high_slot * g.record_bytes > 2**31

    pool = _alloc_kv_pool(g, num_pages, dev)
    try:
        ctx = torch.randn((2, g.hidden), dtype=torch.bfloat16, device=dev) * 0.25
        w_kv_a = torch.randn((g.latent_dim, g.hidden), dtype=torch.bfloat16, device=dev) * 0.05
        kv_a_ln = torch.randn((g.kv_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.4 + 1.0
        slots = torch.tensor([high_slot, high_slot + 1], dtype=torch.int64, device=dev)
        # Include a distinct 3D (T, H, W) M-RoPE position alongside standard text (t, t, t)
        pos = torch.tensor([[100, 100, 100], [101, 17, 43]], dtype=torch.int64, device=dev)
        inv_freq = ds.compute_ling33_dspark_inv_freq(device=dev)
        scratch = torch.empty(ds.ling33_dspark_context_kv_scratch_bytes(g, 2), dtype=torch.uint8, device=dev)

        slots_low = torch.tensor([0, 1], dtype=torch.int64, device=dev)
        prog_ctx.launch(ctx, w_kv_a, kv_a_ln, slots_low, pos, inv_freq, pool, scratch, scalars=(2, 1.0))
        prog_ctx.launch(ctx, w_kv_a, kv_a_ln, slots, pos, inv_freq, pool, scratch, scalars=(2, 1.0))
        torch.cuda.synchronize()

        p_hi, r_hi = divmod(high_slot, 64)
        assert torch.equal(pool[0, 0], pool[p_hi, r_hi])
        assert torch.equal(pool[0, 1], pool[p_hi, r_hi + 1])
    finally:
        del pool
        torch.cuda.empty_cache()


def test_gpu_markov_and_confidence_oracle_and_invariance():
    dev = _gpu_device()
    torch.manual_seed(31)
    g = ds.LING33_DSPARK
    prog_m = ds.compile_ling33_dspark_markov_greedy_aot(g, max_sequences=64)
    prog_c = ds.compile_ling33_dspark_confidence_aot(g, max_sequences=64)

    seqs = 64
    base_logits = torch.randn((seqs, g.block_size, g.vocab_size), dtype=torch.float32, device=dev)
    w1 = torch.randn((g.vocab_size, g.markov_rank), dtype=torch.bfloat16, device=dev) * 0.1
    w2 = torch.randn((g.vocab_size, g.markov_rank), dtype=torch.bfloat16, device=dev) * 0.1
    anchors = torch.randint(0, g.vocab_size, (seqs,), dtype=torch.int32, device=dev)
    anchors[:3] = torch.tensor([156891, 12345, 0], dtype=torch.int32, device=dev)
    hidden = torch.randn((seqs, g.block_size, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    conf_w = torch.randn((g.confidence_dim,), dtype=torch.bfloat16, device=dev) * 0.05
    conf_b = torch.tensor([0.15], dtype=torch.bfloat16, device=dev)

    drafts_64 = torch.empty((seqs, g.block_size), dtype=torch.int32, device=dev)
    m_scratch = torch.empty(ds.ling33_dspark_markov_scratch_bytes(g, seqs), dtype=torch.uint8, device=dev)
    prog_m.launch(base_logits, w1, w2, anchors, drafts_64, m_scratch, scalars=(seqs,))

    conf_64 = torch.empty((seqs, g.block_size), dtype=torch.float32, device=dev)
    raw_64 = torch.empty((seqs, g.block_size), dtype=torch.float32, device=dev)
    prog_c.launch(hidden, w1, conf_w, conf_b, anchors, drafts_64, conf_64, raw_64, scalars=(seqs,))

    ref_d, ref_c, ref_r = ref_markov_and_confidence(
        hidden[:4].cpu(), base_logits[:4].cpu(), anchors[:4].cpu(), w1.cpu(), w2.cpu(), conf_w.cpu(), conf_b.cpu()
    )
    assert torch.equal(drafts_64[:4].cpu(), ref_d)
    torch.testing.assert_close(raw_64[:4].cpu(), ref_r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(conf_64[:4].cpu(), ref_c, rtol=1e-4, atol=1e-4)

    # Bitwise invariance across sequence counts 1, 3, 16, 64 on ALL active sequences
    for s in (1, 3, 16, 64):
        drafts_s = torch.empty((s, g.block_size), dtype=torch.int32, device=dev)
        prog_m.launch(base_logits[:s], w1, w2, anchors[:s], drafts_s, m_scratch, scalars=(s,))
        assert torch.equal(drafts_s, drafts_64[:s])
        conf_s = torch.empty((s, g.block_size), dtype=torch.float32, device=dev)
        raw_s = torch.empty((s, g.block_size), dtype=torch.float32, device=dev)
        prog_c.launch(hidden[:s], w1, conf_w, conf_b, anchors[:s], drafts_s, conf_s, raw_s, scalars=(s,))
        assert torch.equal(conf_s, conf_64[:s])
        assert torch.equal(raw_s, raw_64[:s])


def _ref_gated_mla_from_query(
    q_full: torch.Tensor,
    all_key: torch.Tensor,
    mask: torch.Tensor,
    x_blk: torch.Tensor,
    w_uv: torch.Tensor,
    w_g: torch.Tensor,
    w_o: torch.Tensor,
    scale: float,
    *,
    const_gate: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.einsum("qhd,kd->hqk", q_full.float(), all_key.float()) * scale
    scores = scores.masked_fill(~mask[None], float("-inf"))
    probs = scores.softmax(dim=-1)
    attn_ref = torch.einsum("hqk,kc->qhc", probs, all_key[:, :512].float()).to(torch.bfloat16)
    uv_ref = torch.einsum("qhc,hdc->qhd", attn_ref.float(), w_uv.float()).to(torch.bfloat16)
    if const_gate is None:
        gate_ref = torch.sigmoid(F.linear(x_blk.float(), w_g.float()).to(torch.bfloat16).float()).to(torch.bfloat16)
    else:
        gate_ref = torch.full((x_blk.shape[0], w_g.shape[0]), const_gate, dtype=torch.bfloat16)
    uv_gated = (uv_ref.float() * gate_ref[:, :, None].float()).to(torch.bfloat16).reshape(x_blk.shape[0], -1)
    out_ref = F.linear(uv_gated.float(), w_o.float()).to(torch.bfloat16)
    return attn_ref, out_ref


@pytest.mark.parametrize("kv_cache", ("bf16", "fp8", "i8:bf16", "i8:i8"))
def test_gpu_swa_2048_gated_mla_producer_attn_output_oracle(kv_cache: str):
    """Sensitive end-to-end GPU oracle for draft layer gated MLA (producer + SWA-2048 encoder-only
    attn + output) with:
    - random non-unit q_a_ln / kv_a_ln weights and high-contrast head-wise g_proj gate;
    - distinct 3D (T, H, W) M-RoPE positions on both prefix and block rows;
    - large finite sentinel poison on excluded out-of-window rows 0..5;
    - +0.25 * stored_key of rows [6, 7, 2054, 2059] added to every query so dropping the window,
      per-row window, causal block, missing newest 12 rows, missing RoPE, or constant gate all
      fail decisively;
    - exact reference & batch-1 bitwise invariance checks on BOTH Request 0 (prefix 2055) and
      Request 1 (prefix 67) under kernel_resolution_guard; and
    - NaN-poisoned CUDA graph capture & replay.
    """
    from b12x._lib.runtime_control import kernel_resolution_guard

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
    kv_cache_buf = _alloc_kv_pool(g, total_pages, dev, zero=True)

    context = torch.randn((prefix_len, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    context_1 = torch.randn((prefix_len_1, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    x_blk = torch.randn((block, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    x_blk_1 = torch.randn((block, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    w_q_a = torch.randn((g.q_lora_rank, g.hidden), dtype=torch.bfloat16, device=dev) * 0.03
    w_kv_a = torch.randn((g.latent_dim, g.hidden), dtype=torch.bfloat16, device=dev) * 0.03
    w_qkv_a = ds.pack_ling33_dspark_qkv_a_bf16(w_q_a, w_kv_a)
    # Random non-unit layernorm weights (never ones!)
    q_a_ln = torch.randn((g.q_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.4 + 1.0
    kv_a_ln = torch.randn((g.kv_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.4 + 1.0
    w_q_b = torch.randn((g.heads * g.qk_head_dim, g.q_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
    kv_b = torch.randn((g.heads * 256, g.kv_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
    w_uk, w_uv = ds.pack_ling33_dspark_kv_b_bf16(kv_b, heads=g.heads)
    # Strong head-wise gate weights so sigmoid(g_logits) varies sharply across heads
    w_g = torch.randn((g.heads, g.hidden), dtype=torch.bfloat16, device=dev) * 0.4
    w_o = torch.randn((g.hidden, g.heads * g.v_head_dim), dtype=torch.bfloat16, device=dev) * 0.03
    inv_freq = ds.compute_ling33_dspark_inv_freq(device=dev)

    ctx_slots = torch.arange(prefix_len, dtype=torch.int64, device=dev)
    ctx_pos = torch.arange(prefix_len, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
    blk_slots = torch.arange(prefix_len, total_k, dtype=torch.int64, device=dev)
    blk_pos = torch.arange(prefix_len, total_k, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
    # Distinct 3D (T, H, W) M-RoPE positions on both a context row and a block row
    ctx_pos[2054] = torch.tensor([2054, 7, 19], dtype=torch.int64, device=dev)
    blk_pos[2] = torch.tensor([2057, 13, 41], dtype=torch.int64, device=dev)

    base_1 = pages_0 * 64
    ctx_slots_1 = torch.arange(base_1, base_1 + prefix_len_1, dtype=torch.int64, device=dev)
    ctx_pos_1 = torch.arange(prefix_len_1, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
    blk_slots_1 = torch.arange(base_1 + prefix_len_1, base_1 + total_k_1, dtype=torch.int64, device=dev)
    blk_pos_1 = torch.arange(prefix_len_1, total_k_1, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
    blk_pos_1[1] = torch.tensor([68, 5, 29], dtype=torch.int64, device=dev)

    ctx_scratch = torch.empty(ds.ling33_dspark_context_kv_scratch_bytes(g, prefix_len), dtype=torch.uint8, device=dev)
    prod_scratch = torch.empty(ds.ling33_dspark_producer_scratch_bytes(g, 64), dtype=torch.uint8, device=dev)
    attn_layout = ds.ling33_dspark_attention_layout(g, 64, max_context=4096)
    attn_scratch = torch.empty(max(1024, attn_layout["scratch_bytes"]), dtype=torch.uint8, device=dev)
    out_scratch = torch.empty(ds.ling33_dspark_output_scratch_bytes(g, 64), dtype=torch.uint8, device=dev)
    active_splits = int(prog_attn.geometry["num_splits"])

    # Compute exact CPU reference producer quantities for Request 0 & Request 1
    def _ref_keys_and_query(ctx_t, ctx_p, blk_t, blk_p):
        c_cos, c_sin = ref_video_mrope_cos_sin(ctx_p.cpu(), inv_freq.cpu())
        b_cos, b_sin = ref_video_mrope_cos_sin(blk_p.cpu(), inv_freq.cpu())
        c_kv = F.linear(ctx_t.cpu().float(), w_kv_a.cpu().float()).to(torch.bfloat16)
        c_lat = ref_rmsnorm_f32(c_kv[:, :512], kv_a_ln.cpu())
        c_kr = ref_apply_interleaved_rope(c_kv[:, 512:], c_cos, c_sin)
        b_qkv = F.linear(blk_t.cpu().float(), w_qkv_a.cpu().float()).to(torch.bfloat16)
        b_qr = ref_rmsnorm_f32(b_qkv[:, :1536], q_a_ln.cpu())
        b_lat = ref_rmsnorm_f32(b_qkv[:, 1536:2048], kv_a_ln.cpu())
        b_kr = ref_apply_interleaved_rope(b_qkv[:, 2048:], b_cos, b_sin)
        q_raw = F.linear(b_qr.float(), w_q_b.cpu().float()).to(torch.bfloat16).view(block, g.heads, 192)
        q_abs = torch.einsum("qhd,hcd->qhc", q_raw[:, :, :128].float(), w_uk.cpu().float()).to(torch.bfloat16)
        q_rope = ref_apply_interleaved_rope(q_raw[:, :, 128:], b_cos, b_sin)
        q_full = torch.cat((q_abs, q_rope), dim=-1)
        g_log = F.linear(blk_t.cpu().float(), w_g.cpu().float()).to(torch.bfloat16)
        all_key = torch.cat((torch.cat((c_lat, b_lat), dim=0), torch.cat((c_kr, b_kr), dim=0)), dim=-1)
        return q_full, g_log, all_key

    q_ref_0, g_ref_0, all_key_0 = _ref_keys_and_query(context, ctx_pos, x_blk, blk_pos)
    q_ref_1, g_ref_1, all_key_1 = _ref_keys_and_query(context_1, ctx_pos_1, x_blk_1, blk_pos_1)

    query_prod = torch.empty((2 * block, g.heads, 576), dtype=torch.bfloat16, device=dev)
    q_resid = torch.empty((2 * block, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
    g_logits = torch.empty((2 * block, g.heads), dtype=torch.bfloat16, device=dev)
    attn = torch.empty((2 * block, g.heads, 512), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((2 * block, g.heads), dtype=torch.float32, device=dev)
    out = torch.empty((2 * block, g.hidden), dtype=torch.bfloat16, device=dev)

    page_table_b1_0 = torch.arange(pages_0, dtype=torch.int32, device=dev).unsqueeze(0)
    cache_seqlens_b1_0 = torch.tensor([total_k], dtype=torch.int32, device=dev)
    page_table_b1_1 = torch.arange(pages_0, total_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    cache_seqlens_b1_1 = torch.tensor([total_k_1], dtype=torch.int32, device=dev)
    cu_seqlens_q_b1 = torch.tensor([0, block], dtype=torch.int32, device=dev)

    page_table_b2 = torch.zeros((2, pages_0), dtype=torch.int32, device=dev)
    page_table_b2[0] = torch.arange(pages_0, dtype=torch.int32, device=dev)
    page_table_b2[1, :pages_1] = torch.arange(pages_0, total_pages, dtype=torch.int32, device=dev)
    cache_seqlens_b2 = torch.tensor([total_k, total_k_1], dtype=torch.int32, device=dev)
    cu_seqlens_q_b2 = torch.tensor([0, block, 2 * block], dtype=torch.int32, device=dev)
    x_blk_b2 = torch.cat((x_blk, x_blk_1), dim=0)
    blk_slots_b2 = torch.cat((blk_slots, blk_slots_1), dim=0)
    blk_pos_b2 = torch.cat((blk_pos, blk_pos_1), dim=0)

    # Boost queries with 0.25 * stored_key of rows [6, 7, 2054, 2059] (Req 0) and [0, 66, 71] (Req 1)
    boost_0 = (0.25 * all_key_0[[6, 7, 2054, 2059]].float().sum(dim=0)).to(dev)
    boost_1 = (0.25 * all_key_1[[0, 66, 71]].float().sum(dim=0)).to(dev)
    kv_a_ln_poison = torch.full((g.kv_lora_rank,), 20.0, dtype=torch.bfloat16, device=dev)

    with kernel_resolution_guard("ling33 dspark live row counts reuse compiled programs"):
        # Inject both prefixes with the same compiled context_kv program (2055 rows and 67 rows)
        prog_ctx.launch(context, w_kv_a, kv_a_ln, ctx_slots, ctx_pos, inv_freq, kv_cache_buf, ctx_scratch, scalars=(prefix_len, 1.0))
        prog_ctx.launch(context_1, w_kv_a, kv_a_ln, ctx_slots_1, ctx_pos_1, inv_freq, kv_cache_buf, ctx_scratch, scalars=(prefix_len_1, 1.0))
        # Overwrite excluded rows 0..5 (strictly outside SWA-2048 window [7..2060)) with huge 20x finite sentinels
        prog_ctx.launch(context[:6], w_kv_a, kv_a_ln_poison, ctx_slots[:6], ctx_pos[:6], inv_freq, kv_cache_buf, ctx_scratch, scalars=(6, 1.0))

        # Produce queries, block KV, and gate logits for batch=1 Req 0, batch=1 Req 1, and batch=2
        prog_prod.launch(
            x_blk, blk_slots, blk_pos, inv_freq, w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
            kv_cache_buf, query_prod[:block], q_resid[:block], g_logits[:block], prod_scratch, scalars=(block, 1.0),
        )
        q_b1_0 = query_prod[:block].clone()
        g_b1_0 = g_logits[:block].clone()

        prog_prod.launch(
            x_blk_1, blk_slots_1, blk_pos_1, inv_freq, w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
            kv_cache_buf, query_prod[block:], q_resid[block:], g_logits[block:], prod_scratch, scalars=(block, 1.0),
        )
        q_b1_1 = query_prod[block:].clone()
        g_b1_1 = g_logits[block:].clone()

        prog_prod.launch(
            x_blk_b2, blk_slots_b2, blk_pos_b2, inv_freq, w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
            kv_cache_buf, query_prod, q_resid, g_logits, prod_scratch, scalars=(2 * block, 1.0),
        )
        assert torch.equal(query_prod[:block].view(torch.uint8), q_b1_0.view(torch.uint8))
        assert torch.equal(query_prod[block:].view(torch.uint8), q_b1_1.view(torch.uint8))
        assert torch.equal(g_logits[:block].view(torch.uint8), g_b1_0.view(torch.uint8))
        assert torch.equal(g_logits[block:].view(torch.uint8), g_b1_1.view(torch.uint8))

        # Apply the sensitive query boosts so boundary/mask/RoPE/gate bugs fail decisively
        q_sens_0 = (q_b1_0.float() + boost_0[None, None, :]).to(torch.bfloat16)
        q_sens_1 = (q_b1_1.float() + boost_1[None, None, :]).to(torch.bfloat16)
        q_sens_b2 = torch.cat((q_sens_0, q_sens_1), dim=0)

        # Batch=1 Request 0
        prog_attn.launch(
            q_sens_0, kv_cache_buf, page_table_b1_0, cache_seqlens_b1_0, cu_seqlens_q_b1,
            attn[:block], lse[:block], attn_scratch,
            scalars=(block, 1, pages_0, active_splits, g.softmax_scale),
        )
        prog_out.launch(attn[:block], g_b1_0, w_uv, w_o, out[:block], out_scratch, scalars=(block,))
        attn_b1_0 = attn[:block].clone()
        out_b1_0 = out[:block].clone()

        # Batch=1 Request 1
        prog_attn.launch(
            q_sens_1, kv_cache_buf, page_table_b1_1, cache_seqlens_b1_1, cu_seqlens_q_b1,
            attn[block:], lse[block:], attn_scratch,
            scalars=(block, 1, pages_1, active_splits, g.softmax_scale),
        )
        prog_out.launch(attn[block:], g_b1_1, w_uv, w_o, out[block:], out_scratch, scalars=(block,))
        attn_b1_1 = attn[block:].clone()
        out_b1_1 = out[block:].clone()

        # Batch=2 (Request 0 + Request 1 together)
        prog_attn.launch(
            q_sens_b2, kv_cache_buf, page_table_b2, cache_seqlens_b2, cu_seqlens_q_b2,
            attn, lse, attn_scratch,
            scalars=(2 * block, 2, pages_0, active_splits, g.softmax_scale),
        )
        prog_out.launch(attn, g_logits, w_uv, w_o, out, out_scratch, scalars=(2 * block,))
        attn_b2 = attn.clone()
        out_b2 = out.clone()

        # CUDA graph capture & replay (NaN-poisoned output) must be bitwise identical to eager
        out_graph = torch.full((block, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            prog_attn.launch(
                q_sens_0, kv_cache_buf, page_table_b1_0, cache_seqlens_b1_0, cu_seqlens_q_b1,
                attn[:block], lse[:block], attn_scratch,
                scalars=(block, 1, pages_0, active_splits, g.softmax_scale),
            )
            prog_out.launch(attn[:block], g_b1_0, w_uv, w_o, out_graph, out_scratch, scalars=(block,))
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

    # 1. Producer oracle check (random q_a_ln, 3D video_rope M-RoPE on distinct (T,H,W), head-wise g_proj)
    torch.testing.assert_close(q_b1_0.cpu(), q_ref_0, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(q_b1_1.cpu(), q_ref_1, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(g_b1_0.cpu(), g_ref_0, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(g_b1_1.cpu(), g_ref_1, rtol=2e-2, atol=2e-2)

    # 2. Strict bitwise batch invariance for BOTH Request 0 AND Request 1, plus CUDA graph replay
    assert torch.equal(attn_b2[:block].view(torch.uint8), attn_b1_0.view(torch.uint8))
    assert torch.equal(out_b2[:block].view(torch.uint8), out_b1_0.view(torch.uint8))
    assert torch.equal(attn_b2[block:].view(torch.uint8), attn_b1_1.view(torch.uint8))
    assert torch.equal(out_b2[block:].view(torch.uint8), out_b1_1.view(torch.uint8))
    assert torch.equal(out_graph.view(torch.uint8), out_b1_0.view(torch.uint8))

    # 3. Sensitive SWA-2048 encoder-only reference oracle for BOTH Request 0 and Request 1
    q_sens_ref_0 = (q_ref_0.float() + boost_0.cpu()[None, None, :]).to(torch.bfloat16)
    q_sens_ref_1 = (q_ref_1.float() + boost_1.cpu()[None, None, :]).to(torch.bfloat16)
    mask_0 = ref_swa_encoder_mask(prefix_len=prefix_len, block_size=block, window_size=2048)
    mask_1 = ref_swa_encoder_mask(prefix_len=prefix_len_1, block_size=block, window_size=2048)
    _, out_ref_0 = _ref_gated_mla_from_query(q_sens_ref_0, all_key_0, mask_0, x_blk.cpu(), w_uv.cpu(), w_g.cpu(), w_o.cpu(), g.softmax_scale)
    _, out_ref_1 = _ref_gated_mla_from_query(q_sens_ref_1, all_key_1, mask_1, x_blk_1.cpu(), w_uv.cpu(), w_g.cpu(), w_o.cpu(), g.softmax_scale)

    # Prove sensitivity on bf16: every ablation (no window, per-row window, causal block, constant gate) fails decisively!
    if kv_cache == "bf16":
        mask_no_win = torch.ones_like(mask_0)
        mask_per_row = torch.zeros_like(mask_0)
        for q_idx in range(block):
            mask_per_row[q_idx, 7 + q_idx :] = True
        mask_causal_blk = mask_0.clone()
        for q_idx in range(block):
            mask_causal_blk[q_idx, prefix_len + q_idx + 1 :] = False
        for tag, alt_mask, alt_gate in (
            ("no_window", mask_no_win, None),
            ("per_row_window", mask_per_row, None),
            ("causal_block", mask_causal_blk, None),
            ("const_gate", mask_0, 0.5),
        ):
            _, alt_out = _ref_gated_mla_from_query(
                q_sens_ref_0, all_key_0, alt_mask, x_blk.cpu(), w_uv.cpu(), w_g.cpu(), w_o.cpu(), g.softmax_scale, const_gate=alt_gate
            )
            ablation_err = float((out_ref_0.float() - alt_out.float()).abs().max())
            assert ablation_err > 0.13, f"sensitivity check failed for {tag}: max_err={ablation_err:.4f}"

    cos_0 = float(F.cosine_similarity(out_b1_0.cpu().float().flatten(), out_ref_0.float().flatten(), dim=0))
    cos_1 = float(F.cosine_similarity(out_b1_1.cpu().float().flatten(), out_ref_1.float().flatten(), dim=0))
    if kv_cache == "fp8":
        from b12x.attention._shared.mla.reference import unpack_mla_kv_cache_reference

        unp_0 = unpack_mla_kv_cache_reference(kv_cache_buf[:pages_0].reshape(-1, 656)[:total_k].cpu())[:, 0, :]
        unp_1 = unpack_mla_kv_cache_reference(kv_cache_buf[pages_0:total_pages].reshape(-1, 656)[:total_k_1].cpu())[:, 0, :]
        _, out_unp_0 = _ref_gated_mla_from_query(q_sens_0.cpu(), unp_0, mask_0, x_blk.cpu(), w_uv.cpu(), w_g.cpu(), w_o.cpu(), g.softmax_scale)
        _, out_unp_1 = _ref_gated_mla_from_query(q_sens_1.cpu(), unp_1, mask_1, x_blk_1.cpu(), w_uv.cpu(), w_g.cpu(), w_o.cpu(), g.softmax_scale)
        cos_u0 = float(F.cosine_similarity(out_b1_0.cpu().float().flatten(), out_unp_0.float().flatten(), dim=0))
        cos_u1 = float(F.cosine_similarity(out_b1_1.cpu().float().flatten(), out_unp_1.float().flatten(), dim=0))
        print(f"[SWA-2048 MLA fp8] cos_bf16=({cos_0:.6f}, {cos_1:.6f}) cos_unpacked=({cos_u0:.6f}, {cos_u1:.6f})")
        torch.testing.assert_close(out_b1_0.cpu(), out_unp_0, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(out_b1_1.cpu(), out_unp_1, rtol=3e-2, atol=3e-2)
        assert cos_u0 >= 0.99995 and cos_u1 >= 0.99995
        assert cos_0 >= 0.9992 and cos_1 >= 0.9992
    elif kv_cache == "bf16":
        print(f"[SWA-2048 MLA bf16] cos_req0={cos_0:.6f} cos_req1={cos_1:.6f}")
        torch.testing.assert_close(out_b1_0.cpu(), out_ref_0, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(out_b1_1.cpu(), out_ref_1, rtol=3e-2, atol=3e-2)
        assert cos_0 >= 0.99998 and cos_1 >= 0.99998
    else:
        print(f"[SWA-2048 MLA {kv_cache}] cos_req0={cos_0:.6f} cos_req1={cos_1:.6f}")
        assert cos_0 >= 0.9999, f"{kv_cache} req0 cosine={cos_0:.6f} < 0.9999"
        assert cos_1 >= 0.9999, f"{kv_cache} req1 cosine={cos_1:.6f} < 0.9999"


@pytest.mark.parametrize("kv_cache", ("bf16", "fp8", "i8:bf16", "i8:i8"))
def test_gpu_swa_2048_ring_wrapped_34_aliased_pages_past_2gb_boundary(kv_cache: str):
    """Ring-wrapped SWA-2048 GPU oracle exercising:
    - 34 page-table entries where table[0] == table[33] alias the exact same physical page;
    - window starting mid-page at offset 63 (cache_seqlen = 2116 = 33*64 + 4);
    - ALL 33 ring pages parked strictly past 2^31 bytes (Int64) on BOTH read and producer-write;
    - NaN-poisoned out-of-ring canary page + large finite sentinel on inactive ring slack rows 4..62;
    - sensitive +0.25 * stored_key peaks at rows [62 (masked), 63 (first window), 2110 (last prefix), 2115 (last block on aliased page)].
    """
    dev = _gpu_device()
    torch.manual_seed(53)
    g = ds.Ling33DsparkGeometry(kv_cache=kv_cache)

    prog_ctx = ds.compile_ling33_dspark_context_kv_aot(g, max_rows=2048)
    prog_prod = ds.compile_ling33_dspark_attn_producer_aot(g, max_rows=64)
    prog_attn = ds.compile_ling33_dspark_attn_aot(g, max_rows=64, max_context=4096)
    prog_out = ds.compile_ling33_dspark_attn_output_aot(g, max_rows=64)

    # Park the 33-page ring strictly past 2^31 bytes, with 1 NaN-poisoned canary page immediately before it
    min_pages = ((2**31 // g.record_bytes) + 63) // 64 + 2
    high_page_base = min_pages
    total_pages = high_page_base + 33
    assert high_page_base * 64 * g.record_bytes > 2**31

    pool = _alloc_kv_pool(g, total_pages, dev)
    try:
        # Poison the unmapped canary page right before high_page_base with NaN bytes (0xFF)
        pool.view(torch.uint8)[high_page_base - 1].fill_(0xFF)

        block = g.block_size
        # Window starts at logical offset 63 -> prefix rows are logical 63..2110 (2048 rows),
        # block rows are logical 2111..2115 (5 rows): row 2111 lands at page (base+32) row 63,
        # rows 2112..2115 wrap around onto aliased page (base+0) rows 0..3!
        context = torch.randn((2048, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
        slack_ctx = torch.randn((59, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2
        x_blk = torch.randn((block, g.hidden), dtype=torch.bfloat16, device=dev) * 0.2

        w_q_a = torch.randn((g.q_lora_rank, g.hidden), dtype=torch.bfloat16, device=dev) * 0.03
        w_kv_a = torch.randn((g.latent_dim, g.hidden), dtype=torch.bfloat16, device=dev) * 0.03
        w_qkv_a = ds.pack_ling33_dspark_qkv_a_bf16(w_q_a, w_kv_a)
        q_a_ln = torch.randn((g.q_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.4 + 1.0
        kv_a_ln = torch.randn((g.kv_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.4 + 1.0
        kv_a_ln_poison = torch.full((g.kv_lora_rank,), 20.0, dtype=torch.bfloat16, device=dev)
        w_q_b = torch.randn((g.heads * g.qk_head_dim, g.q_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
        kv_b = torch.randn((g.heads * 256, g.kv_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
        w_uk, w_uv = ds.pack_ling33_dspark_kv_b_bf16(kv_b, heads=g.heads)
        w_g = torch.randn((g.heads, g.hidden), dtype=torch.bfloat16, device=dev) * 0.4
        w_o = torch.randn((g.hidden, g.heads * g.v_head_dim), dtype=torch.bfloat16, device=dev) * 0.03
        inv_freq = ds.compute_ling33_dspark_inv_freq(device=dev)

        ring_origin = high_page_base * 64
        # Inactive slack on aliased page: physical rows 4..62 (59 rows); row 62 is right before window start 63!
        slack_slots = torch.arange(ring_origin + 4, ring_origin + 63, dtype=torch.int64, device=dev)
        slack_pos = torch.arange(4, 63, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
        # Context window rows: physical rows 63..2110 (2048 rows)
        ctx_slots = torch.arange(ring_origin + 63, ring_origin + 2111, dtype=torch.int64, device=dev)
        ctx_pos = torch.arange(63, 2111, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
        ctx_pos[0] = torch.tensor([63, 3, 11], dtype=torch.int64, device=dev)
        # Block rows wrap from physical row 2111 (page base+32, row 63) -> physical rows 0..3 (page base+0, rows 0..3)!
        blk_slots = torch.tensor(
            [ring_origin + 2111, ring_origin + 0, ring_origin + 1, ring_origin + 2, ring_origin + 3],
            dtype=torch.int64,
            device=dev,
        )
        blk_pos = torch.arange(2111, 2116, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
        blk_pos[4] = torch.tensor([2115, 9, 27], dtype=torch.int64, device=dev)

        ctx_scratch = torch.empty(ds.ling33_dspark_context_kv_scratch_bytes(g, 2048), dtype=torch.uint8, device=dev)
        prod_scratch = torch.empty(ds.ling33_dspark_producer_scratch_bytes(g, 64), dtype=torch.uint8, device=dev)
        attn_layout = ds.ling33_dspark_attention_layout(g, 64, max_context=4096)
        attn_scratch = torch.empty(max(1024, attn_layout["scratch_bytes"]), dtype=torch.uint8, device=dev)
        out_scratch = torch.empty(ds.ling33_dspark_output_scratch_bytes(g, 64), dtype=torch.uint8, device=dev)
        active_splits = int(prog_attn.geometry["num_splits"])

        # Write poisoned slack (4..61) + normal finite boundary key at masked row 62 + 2048 window rows + 5 wrapped block rows
        prog_ctx.launch(slack_ctx[:58], w_kv_a, kv_a_ln_poison, slack_slots[:58], slack_pos[:58], inv_freq, pool, ctx_scratch, scalars=(58, 1.0))
        prog_ctx.launch(slack_ctx[58:59], w_kv_a, kv_a_ln, slack_slots[58:59], slack_pos[58:59], inv_freq, pool, ctx_scratch, scalars=(1, 1.0))
        prog_ctx.launch(context, w_kv_a, kv_a_ln, ctx_slots, ctx_pos, inv_freq, pool, ctx_scratch, scalars=(2048, 1.0))

        query = torch.empty((block, g.heads, 576), dtype=torch.bfloat16, device=dev)
        q_resid = torch.empty((block, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
        g_logits = torch.empty((block, g.heads), dtype=torch.bfloat16, device=dev)
        prog_prod.launch(
            x_blk, blk_slots, blk_pos, inv_freq, w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
            pool, query, q_resid, g_logits, prod_scratch, scalars=(block, 1.0),
        )

        # Reference keys for visible window [63..2115] + masked boundary row 62
        s62_cos, s62_sin = ref_video_mrope_cos_sin(slack_pos[58:59].cpu(), inv_freq.cpu())
        s62_kv = F.linear(slack_ctx[58:59].cpu().float(), w_kv_a.cpu().float()).to(torch.bfloat16)
        key_62 = torch.cat((ref_rmsnorm_f32(s62_kv[:, :512], kv_a_ln.cpu()), ref_apply_interleaved_rope(s62_kv[:, 512:], s62_cos, s62_sin)), dim=-1)[0]

        c_cos, c_sin = ref_video_mrope_cos_sin(ctx_pos.cpu(), inv_freq.cpu())
        c_kv = F.linear(context.cpu().float(), w_kv_a.cpu().float()).to(torch.bfloat16)
        c_key = torch.cat((ref_rmsnorm_f32(c_kv[:, :512], kv_a_ln.cpu()), ref_apply_interleaved_rope(c_kv[:, 512:], c_cos, c_sin)), dim=-1)

        b_cos, b_sin = ref_video_mrope_cos_sin(blk_pos.cpu(), inv_freq.cpu())
        b_qkv = F.linear(x_blk.cpu().float(), w_qkv_a.cpu().float()).to(torch.bfloat16)
        b_key = torch.cat((ref_rmsnorm_f32(b_qkv[:, 1536:2048], kv_a_ln.cpu()), ref_apply_interleaved_rope(b_qkv[:, 2048:], b_cos, b_sin)), dim=-1)
        vis_keys = torch.cat((c_key, b_key), dim=0)  # 2053 visible rows: [0]=row63, [2047]=row2110, [2052]=row2115

        boost = (0.25 * (key_62.float() + vis_keys[[0, 2047, 2052]].float().sum(dim=0))).to(dev)
        q_sens = (query.float() + boost[None, None, :]).to(torch.bfloat16)

        # 34-entry page table with table[0] == table[33] == high_page_base (aliased!)
        pages_34 = [high_page_base + (p % 33) for p in range(34)]
        assert pages_34[0] == pages_34[33] == high_page_base
        page_table = torch.tensor([pages_34], dtype=torch.int32, device=dev)
        cache_seqlens = torch.tensor([2116], dtype=torch.int32, device=dev)
        cu_seqlens_q = torch.tensor([0, block], dtype=torch.int32, device=dev)

        attn = torch.empty((block, g.heads, 512), dtype=torch.bfloat16, device=dev)
        lse = torch.empty((block, g.heads), dtype=torch.float32, device=dev)
        out = torch.empty((block, g.hidden), dtype=torch.bfloat16, device=dev)
        prog_attn.launch(
            q_sens, pool, page_table, cache_seqlens, cu_seqlens_q, attn, lse, attn_scratch,
            scalars=(block, 1, 34, active_splits, g.softmax_scale),
        )
        prog_out.launch(attn, g_logits, w_uv, w_o, out, out_scratch, scalars=(block,))
        torch.cuda.synchronize()

        # Oracle over the 2,053 visible rows (all 5 block rows attend to all 2,053 rows)
        full_vis_mask = torch.ones((block, 2053), dtype=torch.bool)
        _, out_ref = _ref_gated_mla_from_query(
            q_sens.cpu(), vis_keys, full_vis_mask, x_blk.cpu(), w_uv.cpu(), w_g.cpu(), w_o.cpu(), g.softmax_scale
        )
        cos = float(F.cosine_similarity(out.cpu().float().flatten(), out_ref.float().flatten(), dim=0))
        if kv_cache == "fp8":
            from b12x.attention._shared.mla.reference import unpack_mla_kv_cache_reference

            ring_rows = pool[high_page_base : high_page_base + 33].reshape(-1, 656).cpu()
            vis_packed = torch.cat((ring_rows[63:2112], ring_rows[0:4]), dim=0)
            unp_vis = unpack_mla_kv_cache_reference(vis_packed)[:, 0, :]
            _, out_unp = _ref_gated_mla_from_query(
                q_sens.cpu(), unp_vis, full_vis_mask, x_blk.cpu(), w_uv.cpu(), w_g.cpu(), w_o.cpu(), g.softmax_scale
            )
            cos_u = float(F.cosine_similarity(out.cpu().float().flatten(), out_unp.float().flatten(), dim=0))
            print(f"[Ring-Wrap 34-page >2GiB fp8] cos_bf16={cos:.6f} cos_unpacked={cos_u:.6f}")
            torch.testing.assert_close(out.cpu(), out_unp, rtol=3e-2, atol=3e-2)
            assert cos_u >= 0.99995
            assert cos >= 0.9992
        elif kv_cache == "bf16":
            print(f"[Ring-Wrap 34-page >2GiB bf16] cos={cos:.6f}")
            torch.testing.assert_close(out.cpu(), out_ref, rtol=3e-2, atol=3e-2)
            assert cos >= 0.99998
        else:
            print(f"[Ring-Wrap 34-page >2GiB {kv_cache}] cos={cos:.6f}")
            assert cos >= 0.9999, f"ring-wrap {kv_cache} cosine={cos:.6f} < 0.9999"
    finally:
        del pool
        torch.cuda.empty_cache()


@pytest.mark.parametrize("heads", (64, 32))
def test_gpu_full_inventory_launch_live_tails_and_width_invariance(heads: int):
    """Compile and launch EVERY single program in ``ling33_dspark_program_inventory(g)`` for both
    ``heads=64`` and ``heads=32`` at full capacity AND at 1 row/sequence, with poisoned-tail checks
    on every ``_live`` program (all 11 families) plus width invariance across ``1..=128``.
    """
    dev = _gpu_device()
    torch.manual_seed(61 + heads)
    g_base = ds.Ling33DsparkGeometry(heads=heads)
    inv = ds.ling33_dspark_program_inventory(g_base)
    assert len(inv) == 81

    # Shared reusable buffers sized for max capacity (4096 rows, 64 sequences)
    max_r = 4096
    max_s = 64
    h = g_base.hidden
    taps = torch.randn((max_r, g_base.target_concat_dim), dtype=torch.bfloat16, device=dev) * 0.1
    w_tp = torch.randn((h, g_base.target_concat_dim), dtype=torch.bfloat16, device=dev) * 0.02
    norm_w = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0
    x_buf = torch.randn((max_r, h), dtype=torch.bfloat16, device=dev) * 0.2
    d0 = torch.randn((128, h), dtype=torch.bfloat16, device=dev) * 0.1
    d1 = torch.randn((128, h), dtype=torch.bfloat16, device=dev) * 0.1
    w_kv_a = torch.randn((g_base.latent_dim, h), dtype=torch.bfloat16, device=dev) * 0.03
    w_q_a = torch.randn((g_base.q_lora_rank, h), dtype=torch.bfloat16, device=dev) * 0.03
    w_qkv_a = ds.pack_ling33_dspark_qkv_a_bf16(w_q_a, w_kv_a)
    q_a_ln = torch.randn((g_base.q_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0
    kv_a_ln = torch.randn((g_base.kv_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.3 + 1.0
    w_q_b = torch.randn((heads * g_base.qk_head_dim, g_base.q_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
    kv_b = torch.randn((heads * 256, g_base.kv_lora_rank), dtype=torch.bfloat16, device=dev) * 0.03
    w_uk, w_uv = ds.pack_ling33_dspark_kv_b_bf16(kv_b, heads=heads)
    w_g = torch.randn((heads, h), dtype=torch.bfloat16, device=dev) * 0.2
    w_o = torch.randn((h, heads * g_base.v_head_dim), dtype=torch.bfloat16, device=dev) * 0.03
    inv_freq = ds.compute_ling33_dspark_inv_freq(device=dev)

    w_gate = torch.randn((g_base.num_experts, h), dtype=torch.bfloat16, device=dev) * 0.05
    r_bias = torch.randn((g_base.num_experts,), dtype=torch.float32, device=dev) * 0.1
    w_gu = torch.randn((g_base.num_experts, 2 * g_base.moe_inter, h), dtype=torch.bfloat16, device=dev) * 0.02
    w_dn = torch.randn((g_base.num_experts, h, g_base.moe_inter), dtype=torch.bfloat16, device=dev) * 0.02
    sh_gu = w_gu[0].contiguous()
    sh_dn = w_dn[0].contiguous()

    base_logits = torch.randn((max_s, g_base.block_size, g_base.vocab_size), dtype=torch.float32, device=dev)
    w1 = torch.randn((g_base.vocab_size, g_base.markov_rank), dtype=torch.bfloat16, device=dev) * 0.1
    w2 = torch.randn((g_base.vocab_size, g_base.markov_rank), dtype=torch.bfloat16, device=dev) * 0.1
    anchors = torch.randint(0, g_base.vocab_size, (max_s,), dtype=torch.int32, device=dev)
    hidden_s = torch.randn((max_s, g_base.block_size, h), dtype=torch.bfloat16, device=dev) * 0.2
    conf_w = torch.randn((g_base.confidence_dim,), dtype=torch.bfloat16, device=dev) * 0.05
    conf_b = torch.tensor([0.1], dtype=torch.bfloat16, device=dev)

    pos_4096 = torch.arange(max_r, dtype=torch.int64, device=dev)[:, None].expand(-1, 3).contiguous()
    slots_4096 = torch.arange(max_r, dtype=torch.int64, device=dev)
    q_in_128 = torch.randn((128, heads, 576), dtype=torch.bfloat16, device=dev) * 0.2
    attn_in_128 = torch.randn((128, heads, 512), dtype=torch.bfloat16, device=dev) * 0.2
    g_in_128 = torch.randn((128, heads), dtype=torch.bfloat16, device=dev) * 0.5
    ids_128 = torch.randint(0, g_base.num_experts, (128, g_base.top_k), dtype=torch.int32, device=dev)
    wts_128 = torch.full((128, g_base.top_k), 0.625, dtype=torch.float32, device=dev)
    drafts_in_64 = torch.randint(0, g_base.vocab_size, (max_s, g_base.block_size), dtype=torch.int32, device=dev)

    # One reusable scratch buffer verified >= every inventory program's scratch requirement (~136 MiB max for attn m128 h64)
    attn_m128_scratch = ds.ling33_dspark_attention_layout(g_base, 128, max_context=4096)["scratch_bytes"]
    big_scratch = torch.empty(max(160 * 1024 * 1024, attn_m128_scratch), dtype=torch.uint8, device=dev)
    kv_pools = {
        kv: _alloc_kv_pool(ds.Ling33DsparkGeometry(heads=heads, kv_cache=kv), 66, dev, zero=True)
        for kv in ds.LING33_DSPARK_KV_FORMATS
    }
    # Populate pages 0..1 of each KV pool with valid finite records so attention reads non-zero K/V
    for kv, pool in kv_pools.items():
        gk = ds.Ling33DsparkGeometry(heads=heads, kv_cache=kv)
        p_init = ds.compile_ling33_dspark_context_kv_aot(gk, max_rows=128)
        p_init.launch(x_buf[:128], w_kv_a, kv_a_ln, slots_4096[:128], pos_4096[:128], inv_freq, pool, big_scratch, scalars=(128, 1.0))

    live_n_row = 5
    live_t_row = torch.tensor([live_n_row], dtype=torch.int32, device=dev)
    live_n_seq = 2
    # Shared CUDA-graph live_rows_ptr counts live draft block rows (sequences * block_size)
    live_t_seq = torch.tensor([live_n_seq * g_base.block_size], dtype=torch.int32, device=dev)

    # Helper to find kv_cache from geometry metadata
    def _kv_of(prog) -> str:
        return str(prog.geometry["kv_cache"])

    exact_ref_cache: dict[str, tuple[torch.Tensor, ...]] = {}
    launched = 0
    live_checked = 0

    # Launch non-live programs first so every _live twin can compare bitwise against its exact twin
    ordered = sorted(inv.items(), key=lambda kv: (kv[0].endswith("_live"), kv[0]))
    for sym, (cap, compiler) in ordered:
        prog = compiler()
        req_scratch = max(prog.scratch_bytes(cap).values(), default=0)
        assert big_scratch.numel() >= req_scratch, f"{sym} needs {req_scratch}B > big_scratch {big_scratch.numel()}B"
        is_live = sym.endswith("_live")
        base_sym = sym[:-5] if is_live else sym
        launched += 1

        if "_target_fuse_" in sym:
            if not is_live:
                out_c = torch.empty((cap, h), dtype=torch.bfloat16, device=dev)
                prog.launch(taps[:cap], w_tp, norm_w, out_c, big_scratch, scalars=(cap,))
                assert torch.isfinite(out_c).all() and out_c.abs().max() > 0
                out_1 = torch.empty((1, h), dtype=torch.bfloat16, device=dev)
                prog.launch(taps[:1], w_tp, norm_w, out_1, big_scratch, scalars=(1,))
                assert torch.equal(out_1[0], out_c[0])
                exact_ref_cache[base_sym] = (out_c[:live_n_row].clone(),)
            else:
                taps_p = taps[:cap].clone()
                taps_p[live_n_row:] = float("nan")
                out_l = torch.full((cap, h), 42.0, dtype=torch.bfloat16, device=dev)
                prog.launch(taps_p, w_tp, norm_w, out_l, big_scratch, live_t_row, scalars=(cap,))
                assert torch.equal(out_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert (out_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_add_rmsnorm" in sym:
            if not is_live:
                for deltas in (1, 2):
                    res_c = x_buf[:cap].clone()
                    out_c = torch.empty((cap, h), dtype=torch.bfloat16, device=dev)
                    prog.launch(res_c, d0[:cap], d1[:cap], norm_w, out_c, scalars=(cap, deltas))
                    assert torch.isfinite(out_c).all() and out_c.abs().max() > 0
                    res_1 = x_buf[:1].clone()
                    out_1 = torch.empty((1, h), dtype=torch.bfloat16, device=dev)
                    prog.launch(res_1, d0[:1], d1[:1], norm_w, out_1, scalars=(1, deltas))
                    assert torch.equal(res_1[0], res_c[0]) and torch.equal(out_1[0], out_c[0])
                    if deltas == 1:
                        exact_ref_cache[base_sym] = (res_c[:live_n_row].clone(), out_c[:live_n_row].clone())
            else:
                res_l = x_buf[:cap].clone()
                res_l[live_n_row:] = 42.0
                d0_p = d0[:cap].clone()
                d0_p[live_n_row:] = float("nan")
                d1_p = d1[:cap].clone()
                d1_p[live_n_row:] = float("nan")
                out_l = torch.full((cap, h), 42.0, dtype=torch.bfloat16, device=dev)
                prog.launch(res_l, d0_p, d1_p, norm_w, out_l, live_t_row, scalars=(cap, 1))
                assert torch.equal(res_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert torch.equal(out_l[:live_n_row], exact_ref_cache[base_sym][1])
                assert (res_l[live_n_row:] == 42.0).all() and (out_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_context_kv_" in sym:
            kv = _kv_of(prog)
            pool = kv_pools[kv]
            if not is_live:
                prog.launch(x_buf[:cap], w_kv_a, kv_a_ln, slots_4096[:cap], pos_4096[:cap], inv_freq, pool, big_scratch, scalars=(cap, 1.0))
                ref_slice = pool[0, :live_n_row].clone()
                prog.launch(x_buf[:1], w_kv_a, kv_a_ln, slots_4096[:1], pos_4096[:1], inv_freq, pool, big_scratch, scalars=(1, 1.0))
                assert torch.equal(pool[0, 0], ref_slice[0])
                exact_ref_cache[base_sym] = (ref_slice,)
            else:
                x_p = x_buf[:cap].clone()
                x_p[live_n_row:] = float("nan")
                slots_p = slots_4096[:cap].clone()
                slots_p[live_n_row:] = 1 << 40  # OOB if tail is ever touched
                pool.view(torch.uint8)[65].fill_(0xA5)
                pool[0, :live_n_row].zero_()
                prog.launch(x_p, w_kv_a, kv_a_ln, slots_p, pos_4096[:cap], inv_freq, pool, big_scratch, live_t_row, scalars=(cap, 1.0))
                assert torch.equal(pool[0, :live_n_row], exact_ref_cache[base_sym][0])
                assert (pool.view(torch.uint8)[65] == 0xA5).all()
                live_checked += 1

        elif "_attn_producer_" in sym:
            kv = _kv_of(prog)
            pool = kv_pools[kv]
            if not is_live:
                q_c = torch.empty((cap, heads, 576), dtype=torch.bfloat16, device=dev)
                qr_c = torch.empty((cap, g_base.q_lora_rank), dtype=torch.bfloat16, device=dev)
                gl_c = torch.empty((cap, heads), dtype=torch.bfloat16, device=dev)
                prog.launch(
                    x_buf[:cap], slots_4096[:cap], pos_4096[:cap], inv_freq,
                    w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
                    pool, q_c, qr_c, gl_c, big_scratch, scalars=(cap, 1.0),
                )
                assert torch.isfinite(q_c).all() and q_c.abs().max() > 0
                q_1 = torch.empty((1, heads, 576), dtype=torch.bfloat16, device=dev)
                qr_1 = torch.empty((1, g_base.q_lora_rank), dtype=torch.bfloat16, device=dev)
                gl_1 = torch.empty((1, heads), dtype=torch.bfloat16, device=dev)
                prog.launch(
                    x_buf[:1], slots_4096[:1], pos_4096[:1], inv_freq,
                    w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
                    pool, q_1, qr_1, gl_1, big_scratch, scalars=(1, 1.0),
                )
                assert torch.equal(q_1[0], q_c[0]) and torch.equal(gl_1[0], gl_c[0])
                exact_ref_cache[base_sym] = (q_c[:live_n_row].clone(), qr_c[:live_n_row].clone(), gl_c[:live_n_row].clone())
                # Width invariance across 1..=128 on m128 fp8 producer
                if cap == 128 and kv == "fp8":
                    for w in _WIDTHS_1_TO_128:
                        qw = torch.empty((w, heads, 576), dtype=torch.bfloat16, device=dev)
                        qrw = torch.empty((w, g_base.q_lora_rank), dtype=torch.bfloat16, device=dev)
                        glw = torch.empty((w, heads), dtype=torch.bfloat16, device=dev)
                        prog.launch(
                            x_buf[:w], slots_4096[:w], pos_4096[:w], inv_freq,
                            w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
                            pool, qw, qrw, glw, big_scratch, scalars=(w, 1.0),
                        )
                        assert torch.equal(qw, q_c[:w]) and torch.equal(glw, gl_c[:w])
            else:
                x_p = x_buf[:cap].clone()
                x_p[live_n_row:] = float("nan")
                slots_p = slots_4096[:cap].clone()
                slots_p[live_n_row:] = 1 << 40
                q_l = torch.full((cap, heads, 576), 42.0, dtype=torch.bfloat16, device=dev)
                qr_l = torch.full((cap, g_base.q_lora_rank), 42.0, dtype=torch.bfloat16, device=dev)
                gl_l = torch.full((cap, heads), 42.0, dtype=torch.bfloat16, device=dev)
                prog.launch(
                    x_p, slots_p, pos_4096[:cap], inv_freq,
                    w_qkv_a, q_a_ln, kv_a_ln, w_q_b, w_uk, w_g,
                    pool, q_l, qr_l, gl_l, big_scratch, live_t_row, scalars=(cap, 1.0),
                )
                assert torch.equal(q_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert torch.equal(qr_l[:live_n_row], exact_ref_cache[base_sym][1])
                assert torch.equal(gl_l[:live_n_row], exact_ref_cache[base_sym][2])
                assert (q_l[live_n_row:] == 42.0).all() and (gl_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_attn_output_" in sym:
            if not is_live:
                out_c = torch.empty((cap, h), dtype=torch.bfloat16, device=dev)
                prog.launch(attn_in_128[:cap], g_in_128[:cap], w_uv, w_o, out_c, big_scratch, scalars=(cap,))
                assert torch.isfinite(out_c).all() and out_c.abs().max() > 0
                out_1 = torch.empty((1, h), dtype=torch.bfloat16, device=dev)
                prog.launch(attn_in_128[:1], g_in_128[:1], w_uv, w_o, out_1, big_scratch, scalars=(1,))
                assert torch.equal(out_1[0], out_c[0])
                exact_ref_cache[base_sym] = (out_c[:live_n_row].clone(),)
                if cap == 128:
                    for w in _WIDTHS_1_TO_128:
                        ow = torch.empty((w, h), dtype=torch.bfloat16, device=dev)
                        prog.launch(attn_in_128[:w], g_in_128[:w], w_uv, w_o, ow, big_scratch, scalars=(w,))
                        assert torch.equal(ow, out_c[:w])
            else:
                a_p = attn_in_128[:cap].clone()
                a_p[live_n_row:] = float("nan")
                g_p = g_in_128[:cap].clone()
                g_p[live_n_row:] = float("nan")
                out_l = torch.full((cap, h), 42.0, dtype=torch.bfloat16, device=dev)
                prog.launch(a_p, g_p, w_uv, w_o, out_l, big_scratch, live_t_row, scalars=(cap,))
                assert torch.equal(out_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert (out_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_attn_h" in sym:
            kv = _kv_of(prog)
            pool = kv_pools[kv]
            splits = int(prog.geometry["num_splits"])
            pt = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
            if not is_live:
                cl = torch.tensor([128], dtype=torch.int32, device=dev)
                cu = torch.tensor([0, cap], dtype=torch.int32, device=dev)
                a_c = torch.empty((cap, heads, 512), dtype=torch.bfloat16, device=dev)
                l_c = torch.empty((cap, heads), dtype=torch.float32, device=dev)
                prog.launch(q_in_128[:cap], pool, pt, cl, cu, a_c, l_c, big_scratch, scalars=(cap, 1, 2, splits, g_base.softmax_scale))
                assert torch.isfinite(a_c).all() and a_c.abs().max() > 0

                # Exact 5-row reference for _live comparison (same cache_seqlen=64, block=5)
                cu5 = torch.tensor([0, live_n_row], dtype=torch.int32, device=dev)
                cl64 = torch.tensor([64], dtype=torch.int32, device=dev)
                a_5 = torch.empty((live_n_row, heads, 512), dtype=torch.bfloat16, device=dev)
                l_5 = torch.empty((live_n_row, heads), dtype=torch.float32, device=dev)
                prog.launch(q_in_128[:live_n_row], pool, pt, cl64, cu5, a_5, l_5, big_scratch, scalars=(live_n_row, 1, 2, splits, g_base.softmax_scale))
                exact_ref_cache[base_sym] = (a_5.clone(), l_5.clone())

                # 1-row launch
                cu1 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
                a_1 = torch.empty((1, heads, 512), dtype=torch.bfloat16, device=dev)
                l_1 = torch.empty((1, heads), dtype=torch.float32, device=dev)
                prog.launch(q_in_128[:1], pool, pt, cl64, cu1, a_1, l_1, big_scratch, scalars=(1, 1, 2, splits, g_base.softmax_scale))
                assert torch.isfinite(a_1).all() and a_1.abs().max() > 0

                # Width invariance on m128 fp8 attention (all 128 independent 1-row requests vs prefixes 1..=128)
                if cap == 128 and kv == "fp8":
                    pt_128 = torch.tensor([[0, 1]], dtype=torch.int32, device=dev).expand(128, -1).contiguous()
                    cl_128 = torch.full((128,), 64, dtype=torch.int32, device=dev)
                    cu_128 = torch.arange(0, 129, dtype=torch.int32, device=dev)
                    a_all = torch.empty((128, heads, 512), dtype=torch.bfloat16, device=dev)
                    l_all = torch.empty((128, heads), dtype=torch.float32, device=dev)
                    prog.launch(q_in_128, pool, pt_128, cl_128, cu_128, a_all, l_all, big_scratch, scalars=(128, 128, 2, splits, g_base.softmax_scale))
                    for w in _WIDTHS_1_TO_128:
                        aw = torch.empty((w, heads, 512), dtype=torch.bfloat16, device=dev)
                        lw = torch.empty((w, heads), dtype=torch.float32, device=dev)
                        prog.launch(q_in_128[:w], pool, pt_128[:w], cl_128[:w], cu_128[: w + 1], aw, lw, big_scratch, scalars=(w, w, 2, splits, g_base.softmax_scale))
                        assert torch.equal(aw, a_all[:w]) and torch.equal(lw, l_all[:w])
            else:
                q_p = q_in_128[:cap].clone()
                q_p[live_n_row:] = float("nan")
                pt2 = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device=dev)
                cl2 = torch.tensor([64, 64], dtype=torch.int32, device=dev)
                cu2 = torch.tensor([0, live_n_row, cap], dtype=torch.int32, device=dev)
                a_l = torch.full((cap, heads, 512), 42.0, dtype=torch.bfloat16, device=dev)
                l_l = torch.full((cap, heads), 42.0, dtype=torch.float32, device=dev)
                prog.launch(q_p, pool, pt2, cl2, cu2, a_l, l_l, big_scratch, live_t_row, scalars=(cap, 2, 2, splits, g_base.softmax_scale))
                assert torch.equal(a_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert torch.equal(l_l[:live_n_row], exact_ref_cache[base_sym][1])
                assert (a_l[live_n_row:] == 42.0).all() and (l_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_router_" in sym:
            if not is_live:
                id_c = torch.empty((cap, g_base.top_k), dtype=torch.int32, device=dev)
                wt_c = torch.empty((cap, g_base.top_k), dtype=torch.float32, device=dev)
                prog.launch(x_buf[:cap], w_gate, r_bias, id_c, wt_c, big_scratch, scalars=(cap,))
                assert torch.isfinite(wt_c).all() and (wt_c > 0).all()
                id_1 = torch.empty((1, g_base.top_k), dtype=torch.int32, device=dev)
                wt_1 = torch.empty((1, g_base.top_k), dtype=torch.float32, device=dev)
                prog.launch(x_buf[:1], w_gate, r_bias, id_1, wt_1, big_scratch, scalars=(1,))
                assert torch.equal(id_1[0], id_c[0]) and torch.equal(wt_1[0], wt_c[0])
                exact_ref_cache[base_sym] = (id_c[:live_n_row].clone(), wt_c[:live_n_row].clone())
            else:
                x_p = x_buf[:cap].clone()
                x_p[live_n_row:] = float("nan")
                id_l = torch.full((cap, g_base.top_k), -777, dtype=torch.int32, device=dev)
                wt_l = torch.full((cap, g_base.top_k), 42.0, dtype=torch.float32, device=dev)
                prog.launch(x_p, w_gate, r_bias, id_l, wt_l, big_scratch, live_t_row, scalars=(cap,))
                assert torch.equal(id_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert torch.equal(wt_l[:live_n_row], exact_ref_cache[base_sym][1])
                assert (id_l[live_n_row:] == -777).all() and (wt_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_moe_grouped_" in sym:
            assert not is_live
            w_g1, w_u1 = w_gu[:, : g_base.moe_inter].contiguous(), w_gu[:, g_base.moe_inter :].contiguous()
            none = torch.empty(0, dtype=torch.uint8, device=dev)
            out_c = torch.empty((cap, h), dtype=torch.bfloat16, device=dev)
            prog.launch(x_buf[:cap], ids_128[:cap], wts_128[:cap], w_g1, none, w_u1, none, w_dn, none, out_c, big_scratch, scalars=(cap,))
            assert torch.isfinite(out_c).all() and out_c.abs().max() > 0
            out_1 = torch.empty((1, h), dtype=torch.bfloat16, device=dev)
            prog.launch(x_buf[:1], ids_128[:1], wts_128[:1], w_g1, none, w_u1, none, w_dn, none, out_1, big_scratch, scalars=(1,))
            assert torch.equal(out_1[0], out_c[0])

        elif "_moe_" in sym:
            if not is_live:
                out_c = torch.empty((cap, h), dtype=torch.bfloat16, device=dev)
                prog.launch(x_buf[:cap], ids_128[:cap], wts_128[:cap], w_gu, w_dn, out_c, big_scratch, scalars=(cap,))
                assert torch.isfinite(out_c).all() and out_c.abs().max() > 0
                out_1 = torch.empty((1, h), dtype=torch.bfloat16, device=dev)
                prog.launch(x_buf[:1], ids_128[:1], wts_128[:1], w_gu, w_dn, out_1, big_scratch, scalars=(1,))
                assert torch.equal(out_1[0], out_c[0])
                exact_ref_cache[base_sym] = (out_c[:live_n_row].clone(),)
            else:
                x_p = x_buf[:cap].clone()
                x_p[live_n_row:] = float("nan")
                ids_p = ids_128[:cap].clone()
                ids_p[live_n_row:] = 999_999  # OOB expert if tail is ever read
                out_l = torch.full((cap, h), 42.0, dtype=torch.bfloat16, device=dev)
                prog.launch(x_p, ids_p, wts_128[:cap], w_gu, w_dn, out_l, big_scratch, live_t_row, scalars=(cap,))
                assert torch.equal(out_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert (out_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_shared_ffn_" in sym:
            if not is_live:
                out_c = torch.empty((cap, h), dtype=torch.bfloat16, device=dev)
                prog.launch(x_buf[:cap], sh_gu, sh_dn, out_c, big_scratch, scalars=(cap,))
                assert torch.isfinite(out_c).all() and out_c.abs().max() > 0
                out_1 = torch.empty((1, h), dtype=torch.bfloat16, device=dev)
                prog.launch(x_buf[:1], sh_gu, sh_dn, out_1, big_scratch, scalars=(1,))
                assert torch.equal(out_1[0], out_c[0])
                exact_ref_cache[base_sym] = (out_c[:live_n_row].clone(),)
            else:
                x_p = x_buf[:cap].clone()
                x_p[live_n_row:] = float("nan")
                out_l = torch.full((cap, h), 42.0, dtype=torch.bfloat16, device=dev)
                prog.launch(x_p, sh_gu, sh_dn, out_l, big_scratch, live_t_row, scalars=(cap,))
                assert torch.equal(out_l[:live_n_row], exact_ref_cache[base_sym][0])
                assert (out_l[live_n_row:] == 42.0).all()
                live_checked += 1

        elif "_markov_greedy_" in sym:
            if not is_live:
                d_c = torch.empty((cap, g_base.block_size), dtype=torch.int32, device=dev)
                prog.launch(base_logits[:cap], w1, w2, anchors[:cap], d_c, big_scratch, scalars=(cap,))
                assert ((d_c >= 0) & (d_c < g_base.vocab_size)).all()
                d_1 = torch.empty((1, g_base.block_size), dtype=torch.int32, device=dev)
                prog.launch(base_logits[:1], w1, w2, anchors[:1], d_1, big_scratch, scalars=(1,))
                assert torch.equal(d_1[0], d_c[0])
                exact_ref_cache[base_sym] = (d_c[:live_n_seq].clone(),)
            else:
                bl_p = base_logits[:cap].clone()
                bl_p[live_n_seq:] = float("nan")
                anc_p = anchors[:cap].clone()
                anc_p[live_n_seq:] = 999_999_999  # OOB vocab index if tail is ever touched
                d_l = torch.full((cap, g_base.block_size), -777, dtype=torch.int32, device=dev)
                prog.launch(bl_p, w1, w2, anc_p, d_l, big_scratch, live_t_seq, scalars=(cap,))
                assert torch.equal(d_l[:live_n_seq], exact_ref_cache[base_sym][0])
                assert (d_l[live_n_seq:] == -777).all()
                live_checked += 1

        elif "_confidence_" in sym:
            if not is_live:
                c_c = torch.empty((cap, g_base.block_size), dtype=torch.float32, device=dev)
                r_c = torch.empty((cap, g_base.block_size), dtype=torch.float32, device=dev)
                prog.launch(hidden_s[:cap], w1, conf_w, conf_b, anchors[:cap], drafts_in_64[:cap], c_c, r_c, scalars=(cap,))
                assert torch.isfinite(c_c).all() and ((c_c >= 0.0) & (c_c <= 1.0)).all()
                c_1 = torch.empty((1, g_base.block_size), dtype=torch.float32, device=dev)
                r_1 = torch.empty((1, g_base.block_size), dtype=torch.float32, device=dev)
                prog.launch(hidden_s[:1], w1, conf_w, conf_b, anchors[:1], drafts_in_64[:1], c_1, r_1, scalars=(1,))
                assert torch.equal(c_1[0], c_c[0]) and torch.equal(r_1[0], r_c[0])
                exact_ref_cache[base_sym] = (c_c[:live_n_seq].clone(), r_c[:live_n_seq].clone())
            else:
                h_p = hidden_s[:cap].clone()
                h_p[live_n_seq:] = float("nan")
                anc_p = anchors[:cap].clone()
                anc_p[live_n_seq:] = 999_999_999
                c_l = torch.full((cap, g_base.block_size), 42.0, dtype=torch.float32, device=dev)
                r_l = torch.full((cap, g_base.block_size), 42.0, dtype=torch.float32, device=dev)
                prog.launch(h_p, w1, conf_w, conf_b, anc_p, drafts_in_64[:cap], c_l, r_l, live_t_seq, scalars=(cap,))
                assert torch.equal(c_l[:live_n_seq], exact_ref_cache[base_sym][0])
                assert torch.equal(r_l[:live_n_seq], exact_ref_cache[base_sym][1])
                assert (c_l[live_n_seq:] == 42.0).all() and (r_l[live_n_seq:] == 42.0).all()
                live_checked += 1

        else:
            raise AssertionError(f"Unhandled inventory entry: {sym}")

    torch.cuda.synchronize()
    assert launched == 81
    assert live_checked == 37
    print(f"[Full Inventory h={heads}] launched={launched}/81 live_poison_checked={live_checked}/37 PASSED")
    del kv_pools, w_gu, w_dn, base_logits, big_scratch
    torch.cuda.empty_cache()
