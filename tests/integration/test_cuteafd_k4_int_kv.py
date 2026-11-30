"""GPU K4 Int64 big-PID (> 2^31 / stride), masked-slot sentinel, empty-shard combine, and TP2 parity tests.

Exercises the real K4 TP2 / ContextSplit / DSA integer KV AOT kernels on GPU:
- compile_mla_paged_staging_gather_aot (big-PID > 2^31, masked table=-1 sentinels, fail-closed invalid tags)
- compile_sparse_mla_partial_aot + compile_lse_combine2_aot across GLM53, GLM53_FLASH, ML4 RoPE/NoPE
  (big-PID > 2^31, empty-shard NaN-poisoned partial safety, spec==decode, frozen resolution, graph replay)
- compile_kimi_sparse_mla_partial_aot & compile_hy4_mla_dsa_partial_aot (big-PID > 2^31, empty shard,
  -1 padded indices, base-2 LSE combine parity, graph replay)
- TP2 head-sharded rank-norm / rank-pack writers across GLM53, GLM53_FLASH, Kimi, Hy4, ML4
  (TP2 vs TP1 byte-identity, big-PID > 2^31 writes, masked slot=-1 sentinel protection)
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard as _frozen
from b12x.attention._shared.kv_int_quant import (
    pack_mla_record_torch,
    parse_mla_kv_cache,
    unpack_mla_record_torch,
)
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH
from b12x.integration.cuteafd.context_split import (
    compile_lse_combine2_aot,
    compile_mla_paged_staging_gather_aot,
    compile_sparse_mla_partial_aot,
)
from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
from b12x.integration.cuteafd.glmf_split import compile_glmf_stage_aot
from b12x.integration.cuteafd.hy4_mla import (
    Hy4MlaGeometry,
    compile_hy4_mla_dsa_partial_aot,
    compile_hy4_mla_rank_norm_pack_aot,
)
from b12x.integration.cuteafd.kimi_dsa import compile_kimi_sparse_mla_partial_aot
from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry
from b12x.integration.cuteafd.kimi_split import compile_kimi_mla_rank_norm_aot
from b12x.integration.cuteafd.mistral_large4 import (
    ML4,
    compile_rank_pack_aot,
    nope_attention as ml4_nope_attention,
    rope_attention as ml4_rope_attention,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().reshape(-1), b.float().reshape(-1), dim=0
        ).item()
    )


def _rel_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(torch.linalg.vector_norm(af - bf).item() / max(torch.linalg.vector_norm(bf).item(), 1e-12))


def _fp32_mla_oracle(
    q: torch.Tensor,
    decoded_kv: torch.Tensor,
    softmax_scale: float,
    sink: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 MLA attention over [N, 512+rope] keys for a single query row [H, 512+rope]."""
    if decoded_kv.shape[0] == 0:
        return torch.zeros((q.shape[0], 512), dtype=torch.float32, device=q.device)
    scores = torch.matmul(q.float(), decoded_kv.float().T) * softmax_scale
    if sink is not None:
        with_sink = torch.cat([scores, sink.float()[:, None]], dim=-1)
        probs = torch.softmax(with_sink, dim=-1)[:, :-1]
    else:
        probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, decoded_kv[:, :512].float())


def _pack_records_gpu(
    n_slots: int,
    kv_cache: str,
    rope_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create random packed K1 MLA records [n_slots, record_bytes] and exact unpacked FP32 [n_slots, 512+rope_dim]."""
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    lat = torch.randn((n_slots, 512), dtype=torch.bfloat16, device=device) * 0.3
    rope = torch.randn((n_slots, rope_dim), dtype=torch.bfloat16, device=device) * 0.3 if rope_dim else None
    recs = pack_mla_record_torch(lat, rope, lay)
    dec_lat, dec_rope = unpack_mla_record_torch(recs, lay)
    decoded = torch.cat([dec_lat, dec_rope], dim=-1).float() if rope_dim else dec_lat.float()
    return recs, decoded


# =============================================================================
# 1. K4 Paged Staging Gather: Big-PID (> 2^31), Masked Slots (-1), Fail-Closed
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize(
    "kv_cache,rope_dim",
    [
        ("i8:bf16", 64),
        ("i8:i8", 64),
        ("i4:bf16", 64),
        ("i4:i8", 64),
        ("i8", 0),
        ("i4", 0),
    ],
)
def test_k4_paged_staging_gather_int64_big_pid_and_masked_slots(kv_cache: str, rope_dim: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(201 + rope_dim)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    page_rows = 64
    page_bytes = page_rows * lay.record_bytes

    # Park live pages strictly past the 2^31 byte boundary!
    high_page = torch.iinfo(torch.int32).max // page_bytes + 4
    assert high_page * page_bytes > torch.iinfo(torch.int32).max
    live_pages = 6

    pool = torch.empty((high_page + live_pages + 2, page_bytes), dtype=torch.uint8, device=dev)
    try:
        # Poison low pages so any Int32 offset wraparound copies 0xEE and fails loudly!
        pool[:4].fill_(0xEE)
        # Fill high live pages with distinct deterministic byte patterns (including all metadata & padding bytes).
        src_data = torch.randint(1, 250, (live_pages, page_bytes), dtype=torch.uint8, device=dev)
        pool[high_page : high_page + live_pages] = src_data

        prog = compile_mla_paged_staging_gather_aot(kv_cache=kv_cache, rope_dim=rope_dim, page_rows=page_rows)

        # Interleaved rank-sharded gather (stride=2, offset=rank) WITH masked -1 entries!
        sentinel = 0xA5
        staging = torch.full((12, page_bytes), sentinel, dtype=torch.uint8, device=dev)
        table_r0 = torch.tensor([high_page + 5, -1, high_page + 2, -1, high_page + 0, high_page + 3], dtype=torch.int32, device=dev)
        table_r1 = torch.tensor([-1, high_page + 4, -1, high_page + 1, -1, -1], dtype=torch.int32, device=dev)

        with _frozen(f"k4 gather {kv_cache} rope={rope_dim}"):
            # Exercise multiple live row counts including partial tail page (e.g. rows=1, 65, 6*64)
            prog.launch(pool, table_r0, staging, scalars=(1, 2, 0))
            staging.fill_(sentinel)
            prog.launch(pool, table_r0, staging, scalars=(live_pages * page_rows, 2, 0))
            prog.launch(pool, table_r1, staging, scalars=(live_pages * page_rows, 2, 1))
        torch.cuda.synchronize(dev)

        # Verify every valid slot matches its exact high page byte-for-byte, and every -1 masked slot kept 0xA5!
        for col in range(live_pages):
            for rank, tbl in ((0, table_r0), (1, table_r1)):
                dst_idx = col * 2 + rank
                pid = int(tbl[col].item())
                if pid < 0:
                    assert bool((staging[dst_idx] == sentinel).all().item()), f"masked col={col} rank={rank} modified!"
                else:
                    assert torch.equal(staging[dst_idx], src_data[pid - high_page])

        # CUDA graph capture/replay + in-place table mutation!
        tbl_dyn = torch.tensor([high_page + 1, -1, high_page + 4, high_page + 0], dtype=torch.int32, device=dev)
        st_dyn = torch.full((4, page_bytes), sentinel, dtype=torch.uint8, device=dev)
        prog.launch(pool, tbl_dyn, st_dyn, scalars=(4 * page_rows, 1, 0))
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            prog.launch(pool, tbl_dyn, st_dyn, scalars=(4 * page_rows, 1, 0))
        tbl_dyn.copy_(torch.tensor([-1, high_page + 5, -1, high_page + 2], dtype=torch.int32, device=dev))
        st_dyn.fill_(sentinel)
        g.replay()
        torch.cuda.synchronize(dev)
        del g
        assert bool((st_dyn[0] == sentinel).all().item())
        assert torch.equal(st_dyn[1], src_data[5])
        assert bool((st_dyn[2] == sentinel).all().item())
        assert torch.equal(st_dyn[3], src_data[2])
    finally:
        del pool
        torch.cuda.empty_cache()


def test_k4_paged_staging_gather_fail_closed_invalid_format() -> None:
    """Close Review #67 nit: invalid kv_cache / rope_dim combinations must fail closed."""
    for bad_tag, rope in (("fp8:i8", 64), ("bf16:i8", 64), ("i8:i8", 0), ("i4:i8", 0), ("unknown", 64)):
        with pytest.raises(ValueError):
            compile_mla_paged_staging_gather_aot(kv_cache=bad_tag, rope_dim=rope)


# =============================================================================
# 2. K4 Sparse MLA Partial + LSE Combine2 (GLM53 / GLM53_FLASH / ML4):
#    Big-PID (> 2^31), Empty-Shard NaN Safety, Spec==Decode, Frozen, Graph
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize(
    "geom_kind,kv_cache",
    [
        ("glm53", "i8:bf16"),
        ("glm53", "i4:i8"),
        ("glmf", "i8"),
        ("glmf", "i4"),
        ("ml4_rope", "i8:i8"),
        ("ml4_nope", "i4"),
    ],
)
def test_k4_sparse_mla_partial_and_combine_big_pid_empty_shard_and_graph(geom_kind: str, kv_cache: str) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(202)

    if geom_kind == "glm53":
        g, rope_dim = GLM53, 64
    elif geom_kind == "glmf":
        g, rope_dim = GLM53_FLASH, 0
    elif geom_kind == "ml4_rope":
        g, rope_dim = ml4_rope_attention(), 64
    else:
        g, rope_dim = ml4_nope_attention(), 0

    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    page_rows = g.page_rows
    page_bytes = page_rows * lay.record_bytes
    head_count = g.heads // 2
    max_rows = 8
    live_rows = 4

    # Park live pages strictly past 2^31 bytes!
    high_page = torch.iinfo(torch.int32).max // page_bytes + 4
    assert high_page * page_bytes > torch.iinfo(torch.int32).max
    live_pages = 8
    n_tok = live_pages * page_rows  # 512 live tokens split across rank 0 and rank 1

    recs, decoded = _pack_records_gpu(n_tok, kv_cache, rope_dim, dev)
    pool = torch.empty((high_page + live_pages + 2, page_bytes), dtype=torch.uint8, device=dev)
    try:
        pool[:4].fill_(0xFF)  # Poison low pages!
        pool[high_page : high_page + live_pages] = recs.view(live_pages, page_bytes)

        p_part = compile_sparse_mla_partial_aot(
            g, max_rows=max_rows, head_begin=head_count, head_count=head_count, num_splits=4, kv_cache=kv_cache
        )
        p_comb = compile_lse_combine2_aot(heads=head_count, has_sink=False)
        topk = int(getattr(g, "sparse_topk", g.index_topk))

        q = torch.randn((max_rows, g.heads, g.latent_dim), dtype=torch.bfloat16, device=dev) * 0.25
        # High physical token slots for rank 0 (even pages) and rank 1 (odd pages)
        r0_slots = torch.cat(
            [torch.arange((high_page + p) * page_rows, (high_page + p + 1) * page_rows, dtype=torch.int32, device=dev)
             for p in range(0, live_pages, 2)]
        )
        r1_slots = torch.cat(
            [torch.arange((high_page + p) * page_rows, (high_page + p + 1) * page_rows, dtype=torch.int32, device=dev)
             for p in range(1, live_pages, 2)]
        )
        # Rows:
        #   row 0: rank 0 non-empty (192), rank 1 EMPTY (0) -> empty-shard safety!
        #   row 1: rank 0 EMPTY (0), rank 1 non-empty (128) -> opposite empty shard!
        #   row 2: BOTH empty (0, 0) -> exact zero output!
        #   row 3: BOTH non-empty (256, 256) with permuted high slots & -1 tail padding!
        idx0 = torch.full((max_rows, topk), -1, dtype=torch.int32, device=dev)
        idx1 = torch.full((max_rows, topk), -1, dtype=torch.int32, device=dev)
        len0 = torch.tensor([192, 0, 0, 256, 0, 0, 0, 0], dtype=torch.int32, device=dev)
        len1 = torch.tensor([0, 128, 0, 256, 0, 0, 0, 0], dtype=torch.int32, device=dev)
        idx0[0, :192] = r0_slots[:192]
        idx1[1, :128] = r1_slots[:128]
        idx0[3, :256] = r0_slots[torch.randperm(256, device=dev)]
        idx1[3, :256] = r1_slots[torch.randperm(256, device=dev)]

        dummy = torch.empty((1,), dtype=torch.uint8, device=dev)
        dummy_i = torch.zeros((max_rows, 1), dtype=torch.int32, device=dev)
        dummy_l = torch.zeros((max_rows,), dtype=torch.int32, device=dev)
        sink_unused = torch.zeros((head_count,), dtype=torch.float32, device=dev)

        o0 = torch.full((max_rows, head_count, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        l0 = torch.full((max_rows, head_count), float("nan"), dtype=torch.float32, device=dev)
        o1 = torch.full((max_rows, head_count, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        l1 = torch.full((max_rows, head_count), float("nan"), dtype=torch.float32, device=dev)
        out = torch.full((max_rows, head_count, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        scr = torch.full((p_part.scratch_bytes(max_rows)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)

        with _frozen(f"k4 sparse partial {geom_kind} {kv_cache}"):
            for r in (1, live_rows):
                o0.fill_(float("nan"))
                l0.fill_(float("nan"))
                o1.fill_(float("nan"))
                l1.fill_(float("nan"))
                out.fill_(float("nan"))
                scr.fill_(0xFF)
                p_part.launch(q, pool, idx0, len0, dummy, dummy_i, dummy_l, o0, l0, scr, scalars=(r,))
                scr.fill_(0xFF)
                p_part.launch(q, pool, idx1, len1, dummy, dummy_i, dummy_l, o1, l1, scr, scalars=(r,))
                p_comb.launch(o0, l0, o1, l1, sink_unused, out, scalars=(r,))
        torch.cuda.synchronize(dev)

        # Tail canaries untouched; empty shards emitted exact -inf LSE & 0 output!
        assert torch.isnan(out[live_rows:]).all()
        assert bool((l1[0] == float("-inf")).all().item()) and bool((o1[0] == 0).all().item())
        assert bool((l0[1] == float("-inf")).all().item()) and bool((o0[1] == 0).all().item())
        assert bool((out[2] == 0).all().item())

        # Explicitly poison empty-shard outputs with NaN and re-run lse_combine2 to prove NaN partials are never read!
        o1[0].fill_(float("nan"))
        o0[1].fill_(float("nan"))
        o0[2].fill_(float("nan"))
        o1[2].fill_(float("nan"))
        out_poison = torch.full_like(out, float("nan"))
        p_comb.launch(o0, l0, o1, l1, sink_unused, out_poison, scalars=(live_rows,))
        torch.cuda.synchronize(dev)
        assert torch.equal(out_poison[:live_rows].view(torch.uint16), out[:live_rows].view(torch.uint16))

        # Verify parity against full-context FP32 Torch oracle on the high head slice [head_count:]!
        base_slot = high_page * page_rows
        for r in (0, 1, 3):
            s0 = idx0[r, : int(len0[r].item())].long() - base_slot
            s1 = idx1[r, : int(len1[r].item())].long() - base_slot
            union_rel = torch.cat([s0, s1], dim=0)
            ref = _fp32_mla_oracle(q[r, head_count:], decoded[union_rel], g.softmax_scale)
            assert torch.isfinite(out[r]).all() and torch.count_nonzero(out[r]) > 0
            assert _cosine(out[r], ref) > 0.9999
            assert _rel_rmse(out[r], ref) < 0.008

        # Strict spec == decode bitwise invariance (row 3 run alone == row 3 in batch)!
        o0_1 = torch.full((1, head_count, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        l0_1 = torch.full((1, head_count), float("nan"), dtype=torch.float32, device=dev)
        p_part.launch(
            q[3:4].contiguous(), pool, idx0[3:4].contiguous(), len0[3:4].contiguous(),
            dummy, dummy_i[:1], dummy_l[:1], o0_1, l0_1, scr, scalars=(1,),
        )
        torch.cuda.synchronize(dev)
        assert torch.equal(o0_1[0].view(torch.uint16), o0[3].view(torch.uint16))
        assert torch.equal(l0_1[0], l0[3])

        # CUDA graph replay + in-place mutation!
        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            p_part.launch(q, pool, idx0, len0, dummy, dummy_i, dummy_l, o0, l0, scr, scalars=(live_rows,))
            p_part.launch(q, pool, idx1, len1, dummy, dummy_i, dummy_l, o1, l1, scr, scalars=(live_rows,))
            p_comb.launch(o0, l0, o1, l1, sink_unused, out, scalars=(live_rows,))
        q[:live_rows].copy_(torch.randn((live_rows, g.heads, g.latent_dim), dtype=torch.bfloat16, device=dev) * 0.25)
        out.fill_(float("nan"))
        g_cap.replay()
        torch.cuda.synchronize(dev)
        del g_cap

        o0_e, l0_e = torch.empty_like(o0), torch.empty_like(l0)
        o1_e, l1_e = torch.empty_like(o1), torch.empty_like(l1)
        out_e = torch.empty_like(out)
        p_part.launch(q, pool, idx0, len0, dummy, dummy_i, dummy_l, o0_e, l0_e, scr, scalars=(live_rows,))
        p_part.launch(q, pool, idx1, len1, dummy, dummy_i, dummy_l, o1_e, l1_e, scr, scalars=(live_rows,))
        p_comb.launch(o0_e, l0_e, o1_e, l1_e, sink_unused, out_e, scalars=(live_rows,))
        torch.cuda.synchronize(dev)
        assert torch.equal(out[:live_rows].view(torch.uint16), out_e[:live_rows].view(torch.uint16))
    finally:
        del pool
        torch.cuda.empty_cache()


# =============================================================================
# 3. K4 Kimi & Hy4 DSA Partials: Big-PID (> 2^31), Empty Shard, Masked -1
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i4:i8"])
def test_k4_kimi_and_hy4_dsa_partial_int64_big_pid_empty_shard_and_graph(kv_cache: str) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(203)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    rec_bytes = lay.record_bytes

    # Park live page_size=1 token slots strictly past 2^31 bytes!
    high_slot = torch.iinfo(torch.int32).max // rec_bytes + 64
    assert high_slot * rec_bytes > torch.iinfo(torch.int32).max
    n_tok = 384

    recs, decoded = _pack_records_gpu(n_tok, kv_cache, 64, dev)
    pool = torch.empty((high_slot + n_tok + 16, rec_bytes), dtype=torch.uint8, device=dev)
    try:
        pool[:16].fill_(0xFF)
        pool[high_slot : high_slot + n_tok] = recs

        # Shared high-slot page tables for rank 0 and rank 1 + empty shard row!
        live_rows = 3
        pt0 = torch.full((live_rows, 2048), -1, dtype=torch.int32, device=dev)
        pt1 = torch.full((live_rows, 2048), -1, dtype=torch.int32, device=dev)
        len0 = torch.tensor([160, 0, 192], dtype=torch.int32, device=dev)
        len1 = torch.tensor([0, 128, 192], dtype=torch.int32, device=dev)
        pt0[0, :160] = high_slot + torch.arange(0, 160, dtype=torch.int32, device=dev)
        pt1[1, :128] = high_slot + torch.arange(192, 320, dtype=torch.int32, device=dev)
        pt0[2, :192] = high_slot + torch.randperm(192, dtype=torch.int32, device=dev)
        pt1[2, :192] = high_slot + 192 + torch.randperm(192, dtype=torch.int32, device=dev)
        cu_q = torch.arange(live_rows + 1, dtype=torch.int32, device=dev)

        # --- 3a. Kimi sparse MLA partial (heads=96, head_begin=48, head_count=48) ---
        g_kimi = KimiMlaGeometry(name="kimi_k31_mla", norm_eps=1e-5, kv_cache=kv_cache)
        p_kimi = compile_kimi_sparse_mla_partial_aot(g_kimi, max_rows=8, head_begin=48, row_chunk_size=64)
        p_kcomb = compile_lse_combine2_aot(heads=48, has_sink=False)
        q_k = torch.randn((live_rows, 96, 576), dtype=torch.bfloat16, device=dev) * 0.25
        ko0 = torch.full((live_rows, 48, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        kl0 = torch.full((live_rows, 48), float("nan"), dtype=torch.float32, device=dev)
        ko1 = torch.full((live_rows, 48, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        kl1 = torch.full((live_rows, 48), float("nan"), dtype=torch.float32, device=dev)
        kout = torch.full((live_rows, 48, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        kscr = torch.full((p_kimi.scratch_bytes(8)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)
        ksink = torch.zeros((48,), dtype=torch.float32, device=dev)

        with _frozen(f"k4 kimi sparse partial {kv_cache}"):
            p_kimi.launch(q_k, pool, pt0, len0, cu_q, ko0, kl0, kscr, scalars=(live_rows, 2048, 4))
            p_kimi.launch(q_k, pool, pt1, len1, cu_q, ko1, kl1, kscr, scalars=(live_rows, 2048, 4))
            p_kcomb.launch(ko0, kl0, ko1, kl1, ksink, kout, scalars=(live_rows,))
        torch.cuda.synchronize(dev)

        assert bool((kl1[0] == float("-inf")).all().item()) and bool((ko1[0] == 0).all().item())
        assert bool((kl0[1] == float("-inf")).all().item()) and bool((ko0[1] == 0).all().item())
        for r in range(live_rows):
            u_rel = torch.cat(
                [pt0[r, : int(len0[r].item())].long() - high_slot, pt1[r, : int(len1[r].item())].long() - high_slot]
            )
            ref = _fp32_mla_oracle(q_k[r, 48:], decoded[u_rel], g_kimi.softmax_scale)
            assert torch.isfinite(kout[r]).all() and _cosine(kout[r], ref) > 0.9999

        # --- 3b. Hy4 DSA partial (heads=32, head_begin=16, head_count=16, with sink combine + graph replay!) ---
        g_hy4 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
        p_hy4 = compile_hy4_mla_dsa_partial_aot(g_hy4, max_rows=8, head_begin=16, head_count=16, num_splits=16, row_chunk_size=64)
        p_hcomb = compile_lse_combine2_aot(heads=16, has_sink=True)
        q_h = torch.randn((live_rows, 32, 576), dtype=torch.bfloat16, device=dev) * 0.25
        hsink = torch.randn((16,), dtype=torch.float32, device=dev) * 0.4
        ho0 = torch.full((live_rows, 16, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        hl0 = torch.full((live_rows, 16), float("nan"), dtype=torch.float32, device=dev)
        ho1 = torch.full((live_rows, 16, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        hl1 = torch.full((live_rows, 16), float("nan"), dtype=torch.float32, device=dev)
        hout = torch.full((live_rows, 16, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        hscr = torch.full((p_hy4.scratch_bytes(8)["scratch"],), 0xFF, dtype=torch.uint8, device=dev)

        with _frozen(f"k4 hy4 dsa partial {kv_cache}"):
            p_hy4.launch(q_h, pool, pt0, len0, cu_q, ho0, hl0, hscr, scalars=(live_rows, 2048, 4))
            p_hy4.launch(q_h, pool, pt1, len1, cu_q, ho1, hl1, hscr, scalars=(live_rows, 2048, 4))
            p_hcomb.launch(ho0, hl0, ho1, hl1, hsink, hout, scalars=(live_rows,))
        torch.cuda.synchronize(dev)

        assert bool((hl1[0] == float("-inf")).all().item()) and bool((ho1[0] == 0).all().item())
        assert bool((hl0[1] == float("-inf")).all().item()) and bool((ho0[1] == 0).all().item())
        for r in range(live_rows):
            u_rel = torch.cat(
                [pt0[r, : int(len0[r].item())].long() - high_slot, pt1[r, : int(len1[r].item())].long() - high_slot]
            )
            ref = _fp32_mla_oracle(q_h[r, 16:], decoded[u_rel], g_hy4.softmax_scale, sink=hsink)
            assert torch.isfinite(hout[r]).all() and _cosine(hout[r], ref) > 0.9999

        # CUDA graph capture/replay on Hy4 DSA partial + sink combine
        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            p_hy4.launch(q_h, pool, pt0, len0, cu_q, ho0, hl0, hscr, scalars=(live_rows, 2048, 4))
            p_hy4.launch(q_h, pool, pt1, len1, cu_q, ho1, hl1, hscr, scalars=(live_rows, 2048, 4))
            p_hcomb.launch(ho0, hl0, ho1, hl1, hsink, hout, scalars=(live_rows,))
        q_h.copy_(torch.randn((live_rows, 32, 576), dtype=torch.bfloat16, device=dev) * 0.25)
        hout.fill_(float("nan"))
        g_cap.replay()
        torch.cuda.synchronize(dev)
        del g_cap
        ho0_e, hl0_e = torch.empty_like(ho0), torch.empty_like(hl0)
        ho1_e, hl1_e = torch.empty_like(ho1), torch.empty_like(hl1)
        hout_e = torch.empty_like(hout)
        p_hy4.launch(q_h, pool, pt0, len0, cu_q, ho0_e, hl0_e, hscr, scalars=(live_rows, 2048, 4))
        p_hy4.launch(q_h, pool, pt1, len1, cu_q, ho1_e, hl1_e, hscr, scalars=(live_rows, 2048, 4))
        p_hcomb.launch(ho0_e, hl0_e, ho1_e, hl1_e, hsink, hout_e, scalars=(live_rows,))
        torch.cuda.synchronize(dev)
        assert torch.equal(hout.view(torch.uint16), hout_e.view(torch.uint16))
    finally:
        del pool
        torch.cuda.empty_cache()


# =============================================================================
# 4. K4 TP2 Rank-Norm / Rank-Pack Writers: Big-PID (> 2^31), Masked-Slot (-1)
#    Sentinels, and TP2 vs TP1 Byte Identity across GLM / GLMF / Kimi / Hy4 / ML4
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i4:i8"])
def test_k4_tp2_rope_rank_writers_big_pid_masked_sentinels_and_byte_identity(kv_cache: str) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(204)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    page_rows = 64
    page_bytes = page_rows * lay.record_bytes
    high_page = torch.iinfo(torch.int32).max // page_bytes + 4
    assert high_page * page_bytes > torch.iinfo(torch.int32).max

    n_rows = 12
    base_slot = high_page * page_rows
    # Mix valid high slots across page boundaries (0, 63, 64, 127) and -1 masked rows!
    slots = torch.tensor(
        [base_slot + 5, -1, base_slot + 63, base_slot + 64, -1, base_slot + 127,
         base_slot + 0, -1, base_slot + 31, base_slot + 99, -1, base_slot + 77],
        dtype=torch.int64,
        device=dev,
    )
    all_masked = torch.full((n_rows,), -1, dtype=torch.int64, device=dev)
    written_rel = {int(s.item()) - base_slot for s in slots if int(s.item()) >= 0}
    positions = torch.arange(n_rows, dtype=torch.int64, device=dev) + 17
    cos_sin = torch.randn((128, 64), dtype=torch.float32, device=dev) * 0.5
    inv_freq = (1.0 / (10_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))).contiguous()
    thw = positions[:, None].expand(n_rows, 3).contiguous()

    pool_a = torch.empty((high_page + 2, page_bytes), dtype=torch.uint8, device=dev)
    pool_b = torch.empty((high_page + 2, page_bytes), dtype=torch.uint8, device=dev)
    try:
        def _reset():
            pool_a[:2].fill_(0xFF)
            pool_b[:2].fill_(0xFF)
            pool_a[high_page:].fill_(0xA5)
            pool_b[high_page:].fill_(0xA5)

        def _check(label: str):
            assert bool((pool_a[:2] == 0xFF).all().item()), f"{label}: low page corrupted!"
            assert bool((pool_b[:2] == 0xFF).all().item()), f"{label}: low page corrupted!"
            assert torch.equal(pool_a[high_page:], pool_b[high_page:]), f"{label}: TP2 != TP1 bytes!"
            flat = pool_a[high_page:].view(2 * page_rows, lay.record_bytes)
            for idx in range(2 * page_rows):
                if idx not in written_rel:
                    assert bool((flat[idx] == 0xA5).all().item()), f"{label}: masked/unwritten slot {idx} modified!"

        # 4a. GLM53 rank_pack: TP1 (heads=64) == TP2 (heads=32)
        _reset()
        qkv = torch.randn((n_rows, GLM53.qkv_a_width), dtype=torch.bfloat16, device=dev) * 0.4
        qn = torch.randn((GLM53.q_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        kn = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        qr_a = torch.empty((n_rows, GLM53.q_lora_rank), dtype=torch.bfloat16, device=dev)
        qr_b = torch.empty_like(qr_a)
        p_glm_tp1 = compile_glm_attention_stage_aot(GLM53, stage="rank_pack", max_rows=16, kv_cache=kv_cache)
        p_glm_tp2 = compile_glm_attention_stage_aot(replace(GLM53, heads=32), stage="rank_pack", max_rows=16, kv_cache=kv_cache)
        p_glm_tp1.launch(qkv, qn, kn, positions, slots, cos_sin, qr_a, pool_a, scalars=(n_rows,))
        p_glm_tp2.launch(qkv, qn, kn, positions, slots, cos_sin, qr_b, pool_b, scalars=(n_rows,))
        torch.cuda.synchronize(dev)
        _check("glm53")
        # All-masked (-1) batch leaves every high slot untouched!
        pool_a[high_page:].fill_(0xA5)
        p_glm_tp2.launch(qkv, qn, kn, positions, all_masked, cos_sin, qr_a, pool_a, scalars=(n_rows,))
        torch.cuda.synchronize(dev)
        assert bool((pool_a[high_page:] == 0xA5).all().item())

        # 4b. ML4 RoPE rank_pack: TP1 (heads=64) == TP2 (heads=32)
        _reset()
        kv_ml4 = torch.randn((n_rows, 576), dtype=torch.bfloat16, device=dev) * 0.4
        p_ml4_tp1 = compile_rank_pack_aot(ML4, rope=True, max_rows=16, kv_cache=kv_cache)
        p_ml4_tp2 = compile_rank_pack_aot(replace(ML4, heads=32), rope=True, max_rows=16, kv_cache=kv_cache)
        p_ml4_tp1.launch(kv_ml4, kn, positions, slots, cos_sin, pool_a, scalars=(n_rows,))
        p_ml4_tp2.launch(kv_ml4, kn, positions, slots, cos_sin, pool_b, scalars=(n_rows,))
        torch.cuda.synchronize(dev)
        _check("ml4_rope")

        # 4c. Kimi rank_norm: TP1 (heads=96) == TP2 (heads=48)
        _reset()
        gk1 = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
        gk2 = KimiMlaGeometry(heads=48, kv_cache=kv_cache)
        qa_k = torch.randn((n_rows, 1536), dtype=torch.bfloat16, device=dev) * 0.4
        kva_k = torch.randn((n_rows, 576), dtype=torch.bfloat16, device=dev) * 0.4
        qn_k = torch.randn((1536,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        qr_ka = torch.empty((n_rows, 1536), dtype=torch.bfloat16, device=dev)
        qr_kb = torch.empty_like(qr_ka)
        p_k1 = compile_kimi_mla_rank_norm_aot(gk1, max_rows=16)
        p_k2 = compile_kimi_mla_rank_norm_aot(gk2, max_rows=16)
        sk = torch.empty((p_k1.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
        p_k1.launch(qa_k, kva_k, qn_k, kn, slots, qr_ka, pool_a.view(-1, 64, lay.record_bytes), sk, scalars=(n_rows,))
        p_k2.launch(qa_k, kva_k, qn_k, kn, slots, qr_kb, pool_b.view(-1, 64, lay.record_bytes), sk, scalars=(n_rows,))
        torch.cuda.synchronize(dev)
        _check("kimi")

        # 4d. Hy4 rank_norm_pack: TP1 (heads=32) == TP2 (heads=16)
        _reset()
        gh1 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
        gh2 = Hy4MlaGeometry(heads=16, window_size=None, kv_cache=kv_cache)
        qa_h = torch.randn((n_rows, 1024), dtype=torch.bfloat16, device=dev) * 0.4
        qn_h = torch.randn((1024,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        qr_ha = torch.empty((n_rows, 1024), dtype=torch.bfloat16, device=dev)
        qr_hb = torch.empty_like(qr_ha)
        p_h1 = compile_hy4_mla_rank_norm_pack_aot(gh1)
        p_h2 = compile_hy4_mla_rank_norm_pack_aot(gh2)
        p_h1.launch(qa_h, kva_k, qn_h, kn, slots, thw, inv_freq, qr_ha, pool_a.view(-1, 64, lay.record_bytes), scalars=(n_rows,))
        p_h2.launch(qa_h, kva_k, qn_h, kn, slots, thw, inv_freq, qr_hb, pool_b.view(-1, 64, lay.record_bytes), scalars=(n_rows,))
        torch.cuda.synchronize(dev)
        _check("hy4")
    finally:
        del pool_a, pool_b
        torch.cuda.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", ["i8", "i4"])
def test_k4_tp2_nope_rank_writers_big_pid_masked_sentinels_and_byte_identity(kv_cache: str) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(205)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=0)
    page_rows = 64
    page_bytes = page_rows * lay.record_bytes
    high_page = torch.iinfo(torch.int32).max // page_bytes + 4
    assert high_page * page_bytes > torch.iinfo(torch.int32).max

    n_rows = 12
    base_slot = high_page * page_rows
    slots = torch.tensor(
        [base_slot + 5, -1, base_slot + 63, base_slot + 64, -1, base_slot + 127,
         base_slot + 0, -1, base_slot + 31, base_slot + 99, -1, base_slot + 77],
        dtype=torch.int64,
        device=dev,
    )
    written_rel = {int(s.item()) - base_slot for s in slots if int(s.item()) >= 0}
    positions = torch.arange(n_rows, dtype=torch.int64, device=dev)
    cos_sin_unused = torch.zeros((4, 64), dtype=torch.float32, device=dev)
    kn = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0

    pool_a = torch.empty((high_page + 2, page_bytes), dtype=torch.uint8, device=dev)
    pool_b = torch.empty((high_page + 2, page_bytes), dtype=torch.uint8, device=dev)
    try:
        # GLMF rank_norm: TP1 (heads=64) == TP2 (heads=32)
        pool_a[:2].fill_(0xFF)
        pool_b[:2].fill_(0xFF)
        pool_a[high_page:].fill_(0xA5)
        pool_b[high_page:].fill_(0xA5)
        qa = torch.randn((n_rows, GLM53_FLASH.q_lora_rank), dtype=torch.bfloat16, device=dev) * 0.4
        kva = torch.randn((n_rows, 512), dtype=torch.bfloat16, device=dev) * 0.4
        qn = torch.randn((GLM53_FLASH.q_lora_rank,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        qra = torch.empty_like(qa)
        qrb = torch.empty_like(qa)
        pf1 = compile_glmf_stage_aot(GLM53_FLASH, stage="rank_norm", max_rows=16, kv_cache=kv_cache)
        pf2 = compile_glmf_stage_aot(replace(GLM53_FLASH, heads=32), stage="rank_norm", max_rows=16, kv_cache=kv_cache)
        sf = torch.empty((pf1.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
        pf1.launch(qa, kva, qn, kn, slots, qra, pool_a, sf, scalars=(n_rows,))
        pf2.launch(qa, kva, qn, kn, slots, qrb, pool_b, sf, scalars=(n_rows,))
        torch.cuda.synchronize(dev)
        assert bool((pool_a[:2] == 0xFF).all().item()) and bool((pool_b[:2] == 0xFF).all().item())
        assert torch.equal(pool_a[high_page:], pool_b[high_page:])
        flat = pool_a[high_page:].view(2 * page_rows, lay.record_bytes)
        for idx in range(2 * page_rows):
            if idx not in written_rel:
                assert bool((flat[idx] == 0xA5).all().item())

        # ML4 NoPE rank_pack: TP1 (heads=64) == TP2 (heads=32)
        pool_a[:2].fill_(0xFF)
        pool_b[:2].fill_(0xFF)
        pool_a[high_page:].fill_(0xA5)
        pool_b[high_page:].fill_(0xA5)
        pm1 = compile_rank_pack_aot(ML4, rope=False, max_rows=16, kv_cache=kv_cache)
        pm2 = compile_rank_pack_aot(replace(ML4, heads=32), rope=False, max_rows=16, kv_cache=kv_cache)
        pm1.launch(kva, kn, positions, slots, cos_sin_unused, pool_a, scalars=(n_rows,))
        pm2.launch(kva, kn, positions, slots, cos_sin_unused, pool_b, scalars=(n_rows,))
        torch.cuda.synchronize(dev)
        assert bool((pool_a[:2] == 0xFF).all().item()) and bool((pool_b[:2] == 0xFF).all().item())
        assert torch.equal(pool_a[high_page:], pool_b[high_page:])
        flat = pool_a[high_page:].view(2 * page_rows, lay.record_bytes)
        for idx in range(2 * page_rows):
            if idx not in written_rel:
                assert bool((flat[idx] == 0xA5).all().item())
    finally:
        del pool_a, pool_b
        torch.cuda.empty_cache()
