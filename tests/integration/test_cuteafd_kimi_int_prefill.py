"""Oracle, multi-regime, CUDA graph replay, and Int64 big-PID tests for DenseMlaIntPrefillKernel."""

from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.kv_int_quant import (
    pack_mla_record_torch,
    parse_mla_kv_cache,
    unpack_mla_record_torch,
)
from b12x.integration.cuteafd.kimi_mla import (
    KimiMlaGeometry,
    compile_kimi_dense_mla_aot,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _rel_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    num = torch.linalg.vector_norm(af - bf).item()
    den = max(torch.linalg.vector_norm(bf).item(), 1e-12)
    return num / den


def _dense_oracle(
    q: torch.Tensor,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    kv_cache: str,
    softmax_scale: float,
):
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    total_rows, heads, _ = q.shape
    batch = cache_seqlens.shape[0]
    flat_u8 = cache.view(torch.uint8).reshape(-1, lay.record_bytes)
    out = torch.zeros((total_rows, heads, 512), dtype=torch.float32, device=q.device)
    lse = torch.full((total_rows, heads), float("-inf"), dtype=torch.float32, device=q.device)

    for b in range(batch):
        q0 = int(cu_seqlens_q[b].item())
        q1 = int(cu_seqlens_q[b + 1].item())
        q_len = q1 - q0
        kv_len = int(cache_seqlens[b].item())
        if kv_len <= 0 or q_len <= 0:
            continue
        pos = torch.arange(kv_len, device=q.device, dtype=torch.int64)
        pages = page_table[b, pos // 64].long()
        slots = pages * 64 + (pos % 64)
        recs = flat_u8[slots]
        lat, rope = unpack_mla_record_torch(recs, lay)
        kv = torch.cat([lat, rope], dim=-1).float()
        for qi in range(q_len):
            row = q0 + qi
            hi = kv_len - q_len + qi + 1
            if hi <= 0:
                continue
            k_slice = kv[:hi]
            v_slice = k_slice[:, :512]
            scores = torch.matmul(q[row].float(), k_slice.transpose(0, 1)) * softmax_scale
            lse[row] = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
            out[row] = torch.matmul(probs, v_slice)
    return out, lse


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
@pytest.mark.parametrize("rows,prefix", [(1, 19), (2, 47), (3, 129), (4, 64), (17, 200), (64, 150), (65, 96), (130, 140)])
def test_kimi_int_prefill_regimes_oracle(kv_cache, rows, prefix):
    torch.manual_seed(701 + rows)
    g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_kimi_dense_mla_aot(g, max_rows=256, max_context=512, mode="extend")
    assert prog.geometry["native_int_prefill"] == kv_cache
    assert prog.geometry["num_splits"] == 1
    assert prog.scratch_bytes(256)["scratch"] == 0

    ctx = prefix + rows
    width = (ctx + 63) // 64
    num_pages = width + 4
    lat = torch.randn((num_pages * 64, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    rope = torch.randn((num_pages * 64, 64), dtype=torch.bfloat16, device="cuda") * 0.5
    cache = pack_mla_record_torch(lat, rope, lay).view(num_pages, 64, lay.record_bytes).contiguous()

    perm = torch.randperm(num_pages, dtype=torch.int32, device="cuda")[:width].unsqueeze(0).contiguous()
    q = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    seqlens = torch.tensor([ctx], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((rows, g.heads), dtype=torch.float32, device="cuda")
    scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")

    prog.launch(q, cache, perm, seqlens, cu, attn, lse, scratch, scalars=(rows, 1, width, 1))
    oracle, oracle_lse = _dense_oracle(
        q, cache, perm, seqlens, cu, kv_cache=kv_cache, softmax_scale=g.softmax_scale
    )
    assert torch.isfinite(attn).all()
    assert torch.isfinite(lse).all()
    assert _cosine(attn, oracle) > 0.9999
    assert _rel_rmse(attn, oracle) < 0.008
    torch.testing.assert_close(lse, oracle_lse, atol=3e-3, rtol=5e-4)


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_kimi_int_prefill_varlen_batch_and_tp48(kv_cache):
    torch.manual_seed(702)
    g = KimiMlaGeometry(heads=48, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_kimi_dense_mla_aot(g, max_rows=128, max_context=512, mode="extend")

    num_pages = 16
    lat = torch.randn((num_pages * 64, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    rope = torch.randn((num_pages * 64, 64), dtype=torch.bfloat16, device="cuda") * 0.5
    cache = pack_mla_record_torch(lat, rope, lay).view(num_pages, 64, lay.record_bytes).contiguous()

    # Batch 3 hits unequal q_len (1, 3, 67) across 3-stage pair + quad paths
    q_lens = [1, 3, 67]
    kv_lens = [21, 95, 193]
    total_q = sum(q_lens)
    max_w = (max(kv_lens) + 63) // 64
    page_table = torch.randint(0, num_pages, (3, max_w), dtype=torch.int32, device="cuda")
    seqlens = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1, 4, 71], dtype=torch.int32, device="cuda")
    q = torch.randn((total_q, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    attn = torch.empty((total_q, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((total_q, g.heads), dtype=torch.float32, device="cuda")
    scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")

    prog.launch(q, cache, page_table, seqlens, cu, attn, lse, scratch, scalars=(total_q, 3, max_w, 1))
    oracle, oracle_lse = _dense_oracle(
        q, cache, page_table, seqlens, cu, kv_cache=kv_cache, softmax_scale=g.softmax_scale
    )
    assert torch.isfinite(attn).all()
    assert _cosine(attn, oracle) > 0.9999
    assert _rel_rmse(attn, oracle) < 0.008
    torch.testing.assert_close(lse, oracle_lse, atol=3e-3, rtol=5e-4)


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i4:i8"])
def test_kimi_int_prefill_int64_big_pid_and_graph_replay(kv_cache):
    from b12x._lib.runtime_control import kernel_resolution_guard

    torch.manual_seed(703)
    g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    page_bytes = 64 * lay.record_bytes
    min_pages = (1 << 31) // page_bytes + 4
    high_page = min_pages - 2
    assert high_page * page_bytes > (1 << 31)

    cache = torch.empty((min_pages, 64, lay.record_bytes), dtype=torch.uint8, device="cuda")
    lat = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    rope = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda") * 0.5
    cache[high_page] = pack_mla_record_torch(lat, rope, lay)

    prog = compile_kimi_dense_mla_aot(g, max_rows=128, max_context=512, mode="extend")
    rows = 70
    q = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    pt = torch.tensor([[high_page]], dtype=torch.int32, device="cuda")
    seqlens = torch.tensor([64], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((rows, g.heads), dtype=torch.float32, device="cuda")
    scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")

    prog.launch(q, cache, pt, seqlens, cu, attn, lse, scratch, scalars=(rows, 1, 1, 1))
    torch.cuda.synchronize()
    oracle, _ = _dense_oracle(
        q, cache, pt, seqlens, cu, kv_cache=kv_cache, softmax_scale=g.softmax_scale
    )
    assert torch.isfinite(attn).all()
    assert _cosine(attn, oracle) > 0.9999

    with kernel_resolution_guard("kimi_int_prefill_frozen"):
        # Live row counts inside the same capacity domain must reuse the frozen compiled callable.
        for live_rows in (3, 17, 65, 96):
            q_live = torch.randn((live_rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
            cu_live = torch.tensor([0, live_rows], dtype=torch.int32, device="cuda")
            attn_live = torch.empty((live_rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
            lse_live = torch.empty((live_rows, g.heads), dtype=torch.float32, device="cuda")
            prog.launch(q_live, cache, pt, seqlens, cu_live, attn_live, lse_live, scratch, scalars=(live_rows, 1, 1, 1))
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(q, cache, pt, seqlens, cu, attn, lse, scratch, scalars=(rows, 1, 1, 1))
        torch.cuda.synchronize()

        q.normal_(0.0, 0.3)
        mem_pre = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == mem_pre

        attn_eager = torch.empty_like(attn)
        lse_eager = torch.empty_like(lse)
        prog.launch(q, cache, pt, seqlens, cu, attn_eager, lse_eager, scratch, scalars=(rows, 1, 1, 1))
        assert torch.equal(attn, attn_eager)
        assert torch.equal(lse, lse_eager)

    del cache
    torch.cuda.empty_cache()


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_kimi_int_prefill_adversarial_magnitude_and_poisoned_tail(kv_cache):
    """Range-safety & accuracy gate for huge (|x|=1e5), tiny (|x|=1e-5), zero, and poisoned tails."""
    torch.manual_seed(709)
    g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_kimi_dense_mla_aot(g, max_rows=128, max_context=512, mode="extend")

    # 3 pages (192 slots); active ctx=133, slots [133..192) stay 0xFF-poisoned on tail page.
    num_pages = 3
    ctx = 133
    pt = torch.tensor([[2, 0, 1]], dtype=torch.int32, device="cuda")

    def _exact_f32_lat(packed: torch.Tensor) -> torch.Tensor:
        sc = packed[:, lay.latent_scales_offset : lay.latent_scales_offset + 16].view(torch.float16).float()
        if lay.content_fmt == "i4":
            raw = packed[:, : lay.latent_payload_bytes]
            codes = torch.stack([(raw & 0xF).float(), (raw >> 4).float()], dim=-1).reshape(-1, 8, 64)
            zp_b = packed[:, lay.latent_zps_offset : lay.latent_zps_offset + 4]
            zps = torch.stack([(zp_b & 0xF).float(), (zp_b >> 4).float()], dim=-1).reshape(-1, 8)
        else:
            codes = packed[:, : lay.latent_payload_bytes].float().reshape(-1, 8, 64)
            zps = packed[:, lay.latent_zps_offset : lay.latent_zps_offset + 8].float()
        return ((codes - zps.unsqueeze(-1)) * sc.unsqueeze(-1)).reshape(-1, 512)

    def _run_case(rows: int, q: torch.Tensor, lat: torch.Tensor, rope: torch.Tensor, *, saturated: bool):
        packed = pack_mla_record_torch(lat, rope, lay)
        cache = torch.full((num_pages, 64, lay.record_bytes), 0xFF, dtype=torch.uint8, device="cuda")
        # Write only the active causal positions [0..ctx) according to page table pt.
        pos = torch.arange(ctx, device="cuda", dtype=torch.int64)
        pages = pt[0, pos // 64].long()
        offsets = pos % 64
        cache[pages, offsets] = packed[:ctx]

        cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
        seqlens = torch.tensor([ctx], dtype=torch.int32, device="cuda")
        attn = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        lse = torch.empty((rows, g.heads), dtype=torch.float32, device="cuda")
        scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        prog.launch(q, cache, pt, seqlens, cu, attn, lse, scratch, scalars=(rows, 1, 3, 1))
        torch.cuda.synchronize()

        assert torch.isfinite(attn).all(), f"Kimi {kv_cache} rows={rows}: non-finite attn"
        assert torch.isfinite(lse).all(), f"Kimi {kv_cache} rows={rows}: non-finite lse"
        assert attn.abs().max().item() > 0.0

        oracle, _ = _dense_oracle(
            q, cache, pt, seqlens, cu, kv_cache=kv_cache, softmax_scale=g.softmax_scale
        )
        if not saturated:
            cos = _cosine(attn, oracle)
            rmse = _rel_rmse(attn, oracle)
            assert cos > 0.9999, f"Kimi {kv_cache} rows={rows}: cos={cos:.6f}, rmse={rmse:.6f}"
            assert rmse < 0.008, f"Kimi {kv_cache} rows={rows}: rmse={rmse:.6f}"
            # Verify LSE against exact F32 K1 dequant (kernels multiply t0 * s0 in FP32 without BF16 rounding).
            _, rope_u = unpack_mla_record_torch(packed, lay)
            kv_ex = torch.cat([_exact_f32_lat(packed), rope_u.float()], dim=-1)
            oracle_lse = torch.empty((rows, g.heads), dtype=torch.float32, device="cuda")
            for qi in range(rows):
                hi = ctx - rows + qi + 1
                oracle_lse[qi] = torch.logsumexp(
                    torch.matmul(q[qi].float(), kv_ex[:hi].T) * g.softmax_scale, dim=-1
                )
            torch.testing.assert_close(lse, oracle_lse, atol=3e-3, rtol=5e-4)
        else:
            # At |Q|=1e5, |K|=1e5 (scores ~1e10), exclude razor-thin argmax near-ties (<2% margin).
            lu, ru = unpack_mla_record_torch(packed, lay)
            kv_all = torch.cat([lu, ru], dim=-1).float()
            untied = torch.zeros((rows, g.heads), dtype=torch.bool, device="cuda")
            for qi in range(rows):
                hi = ctx - rows + qi + 1
                top2 = (torch.matmul(q[qi].float(), kv_all[:hi].T) * g.softmax_scale).topk(2, dim=-1).values
                untied[qi] = ((top2[:, 0] - top2[:, 1]) / top2[:, 0].abs().clamp_min(1e-6)) > 0.02
            assert untied.sum().item() > (rows * g.heads) // 2
            cos = _cosine(attn[untied], oracle[untied])
            rmse = _rel_rmse(attn[untied], oracle[untied])
            assert cos > 0.9999, f"Kimi {kv_cache} rows={rows} untied: cos={cos:.6f}, rmse={rmse:.6f}"
            assert rmse < 0.008, f"Kimi {kv_cache} rows={rows} untied: rmse={rmse:.6f}"

    for rows in (2, 66):
        # Case A: |K| = 1e5 (scale_fp16 ~ 392), zeros, and mixed 1e5/1e-3 in same 64-dim group; Q ~ 1e-5.
        lat_a = torch.randn((ctx, 512), dtype=torch.bfloat16, device="cuda") * 1e5
        rope_a = torch.randn((ctx, 64), dtype=torch.bfloat16, device="cuda") * 1e5
        lat_a[16:32].zero_()
        rope_a[16:32].zero_()
        lat_a[32:64, 2:] *= 1e-8  # dims 0..1 stay ~1e5 while dims 2..511 drop to ~1e-3
        q_a = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 1e-5
        q_a[:, 0].zero_()
        _run_case(rows, q_a, lat_a, rope_a, saturated=False)

        # Case B: |Q| = 1e5 (exercises FP16 Q normalization + mixed head scales), |K| = 1e-5.
        lat_b = torch.randn((ctx, 512), dtype=torch.bfloat16, device="cuda") * 1e-5
        rope_b = torch.randn((ctx, 64), dtype=torch.bfloat16, device="cuda") * 1e-5
        q_b = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 1e5
        q_b[:, 1::4, 2:] *= 1e-8
        q_b[:, 3].zero_()
        _run_case(rows, q_b, lat_b, rope_b, saturated=False)

        # Case C: both |Q| = 1e5 and |K| = 1e5 (saturation & range-safety gate).
        lat_c = torch.randn((ctx, 512), dtype=torch.bfloat16, device="cuda") * 1e5
        rope_c = torch.randn((ctx, 64), dtype=torch.bfloat16, device="cuda") * 1e5
        q_c = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 1e5
        _run_case(rows, q_c, lat_c, rope_c, saturated=True)
