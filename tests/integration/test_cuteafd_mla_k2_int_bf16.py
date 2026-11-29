"""K2 MLA i8/i4/BF16 readers + writers, ML4 draft BF16, byte-identity, Int64 big-PID, and graph replay tests."""

from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.kv_int_quant import (
    pack_mla_record_torch,
    parse_mla_kv_cache,
    unpack_mla_record_torch,
)
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH
from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
from b12x.integration.cuteafd.glmf_split import compile_glmf_stage_aot
from b12x.integration.cuteafd.kimi_mla import (
    KimiMlaGeometry,
    MlaDraftGeometry,
    compile_kimi_dense_mla_aot,
    compile_mla_draft_producer_aot,
)
from b12x.integration.cuteafd.kimi_split import compile_kimi_mla_rank_norm_aot
from b12x.integration.cuteafd.mistral_large4 import (
    ML4,
    Ml4DraftGeometry,
    compile_draft_attention_aot,
    compile_draft_producer_aot,
    compile_rank_pack_aot,
    compile_sparse_mla_aot,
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


def _rmsnorm_glm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (weight.float() * (xf * inv).to(torch.bfloat16).float()).to(torch.bfloat16)


def _rope_glm_ref(k_rope: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    cs = cos_sin[positions]  # [rows, 64] f32: cos(32) | sin(32)
    cos = cs[:, :32]
    sin = cs[:, 32:]
    even = k_rope[:, 0::2].float()
    odd = k_rope[:, 1::2].float()
    out0 = (even * cos - odd * sin).to(torch.bfloat16)
    out1 = (odd * cos + even * sin).to(torch.bfloat16)
    return torch.cat([out0, out1], dim=-1)


def _sparse_mla_fp32_oracle(
    q: torch.Tensor,
    cache_u8: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    *,
    kv_cache: str,
    page_rows: int,
    softmax_scale: float,
    rope_dim: int,
) -> torch.Tensor:
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    rows, heads, _ = q.shape
    num_pages = cache_u8.shape[0]
    flat = cache_u8.view(num_pages * page_rows, lay.record_bytes)
    if lay.content_fmt == "bf16":
        kv_all = flat.view(torch.bfloat16).view(num_pages * page_rows, 512 + rope_dim).float()
    else:
        lat, rope = unpack_mla_record_torch(flat, lay)
        kv_all = torch.cat([lat, rope], dim=-1).float() if rope_dim > 0 else lat.float()

    out = torch.zeros((rows, heads, 512), dtype=torch.float32, device=q.device)
    for r in range(rows):
        ln = int(lengths[r].item())
        if ln <= 0:
            continue
        idx = indices[r, :ln]
        valid = idx >= 0
        if not valid.any():
            continue
        idx_v = idx[valid].long()
        k = kv_all[idx_v]
        v = k[:, :512]
        scores = torch.matmul(q[r].float(), k.transpose(0, 1)) * softmax_scale
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.matmul(probs, v)
    return out


def _dense_mla_fp32_oracle(
    q: torch.Tensor,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    kv_cache: str,
    page_rows: int,
    softmax_scale: float,
    window_size: int | None = None,
    noncausal_block: bool = False,
    block_window: bool = False,
) -> torch.Tensor:
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    total_rows, heads, _ = q.shape
    batch = cache_seqlens.shape[0]
    flat_u8 = cache.view(torch.uint8).reshape(-1, lay.record_bytes)
    out = torch.zeros((total_rows, heads, 512), dtype=torch.float32, device=q.device)

    for b in range(batch):
        q0 = int(cu_seqlens_q[b].item())
        q1 = int(cu_seqlens_q[b + 1].item())
        q_len = q1 - q0
        kv_len = int(cache_seqlens[b].item())
        if kv_len <= 0 or q_len <= 0:
            continue
        pos = torch.arange(kv_len, device=q.device, dtype=torch.int64)
        pages = page_table[b, pos // page_rows].long()
        slots = pages * page_rows + (pos % page_rows)
        recs = flat_u8[slots]
        if lay.content_fmt == "bf16":
            kv = recs.view(torch.bfloat16).reshape(kv_len, 576).float()
        else:
            lat, rope = unpack_mla_record_torch(recs, lay)
            kv = torch.cat([lat, rope], dim=-1).float()
        for qi in range(q_len):
            row = q0 + qi
            if block_window and window_size is not None:
                lo = max(0, kv_len - q_len - window_size)
                hi = kv_len
            elif noncausal_block:
                lo = max(0, kv_len - window_size) if window_size is not None else 0
                hi = kv_len
            else:
                hi = kv_len - q_len + qi + 1
                lo = max(0, hi - window_size) if window_size is not None else 0
            if hi <= lo:
                continue
            k_slice = kv[lo:hi]
            v_slice = k_slice[:, :512]
            scores = torch.matmul(q[row].float(), k_slice.transpose(0, 1)) * softmax_scale
            probs = torch.softmax(scores, dim=-1)
            out[row] = torch.matmul(probs, v_slice)
    return out


# =============================================================================
# 1. Writer Byte-Identity Gate (prefill == decode == verify == K1 Torch oracle)
# =============================================================================


@pytest.mark.parametrize("kv_cache", ["bf16", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_glm53_rank_pack_byte_identity_and_oracle(kv_cache):
    torch.manual_seed(101)
    g = GLM53
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=32, kv_cache=kv_cache)

    rows_max = 16
    qkv = torch.randn((rows_max, g.qkv_a_width), dtype=torch.bfloat16, device="cuda") * 0.7
    q_norm = torch.randn((g.q_lora_rank,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0
    kv_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0
    positions = torch.arange(rows_max, dtype=torch.int64, device="cuda") + 7
    cos_sin = torch.randn((64, 64), dtype=torch.float32, device="cuda") * 0.7
    slots = torch.arange(rows_max, dtype=torch.int64, device="cuda")

    def _run(n_rows: int) -> torch.Tensor:
        q_resid = torch.empty((n_rows, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
        cache = torch.full((2, g.page_rows * lay.record_bytes), 0xA5, dtype=torch.uint8, device="cuda")
        prog.launch(
            qkv[:n_rows].contiguous(),
            q_norm,
            kv_norm,
            positions[:n_rows].contiguous(),
            slots[:n_rows].contiguous(),
            cos_sin,
            q_resid,
            cache,
            scalars=(n_rows,),
        )
        return cache.view(2 * g.page_rows, lay.record_bytes)[:n_rows].clone()

    rec_decode = _run(1)
    rec_verify = _run(4)
    rec_prefill = _run(rows_max)
    assert torch.equal(rec_decode[0], rec_verify[0]), f"GLM53 {kv_cache}: decode != verify"
    assert torch.equal(rec_verify, rec_prefill[:4]), f"GLM53 {kv_cache}: verify != prefill"

    lat_ref = _rmsnorm_glm_ref(qkv[:, g.q_lora_rank : g.q_lora_rank + 512], kv_norm, g.norm_eps)
    rope_ref = _rope_glm_ref(qkv[:, g.q_lora_rank + 512 :], positions, cos_sin)
    if lay.content_fmt == "bf16":
        oracle = torch.cat([lat_ref, rope_ref], dim=-1).view(torch.uint8)
    else:
        oracle = pack_mla_record_torch(lat_ref, rope_ref, lay)
    assert torch.equal(rec_prefill, oracle), f"GLM53 {kv_cache}: GPU writer != K1 Torch oracle"


@pytest.mark.parametrize("kv_cache", ["bf16", "i8", "i4"])
def test_glmf_nope_rank_norm_byte_identity_and_oracle(kv_cache):
    torch.manual_seed(102)
    g = GLM53_FLASH
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=0)
    prog = compile_glmf_stage_aot(g, stage="rank_norm", max_rows=32, kv_cache=kv_cache)

    rows_max = 16
    q_a = torch.randn((rows_max, g.q_lora_rank), dtype=torch.bfloat16, device="cuda") * 0.7
    kv_a = torch.randn((rows_max, 512), dtype=torch.bfloat16, device="cuda") * 0.7
    q_norm = torch.randn((g.q_lora_rank,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0
    kv_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.5 + 1.0
    slots = torch.arange(rows_max, dtype=torch.int64, device="cuda")

    def _run(n_rows: int) -> torch.Tensor:
        q_resid = torch.empty((n_rows, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
        cache = torch.full((2, g.page_rows * lay.record_bytes), 0x5A, dtype=torch.uint8, device="cuda")
        scratch = torch.empty((prog.scratch_bytes(n_rows)["scratch"],), dtype=torch.uint8, device="cuda")
        prog.launch(
            q_a[:n_rows].contiguous(),
            kv_a[:n_rows].contiguous(),
            q_norm,
            kv_norm,
            slots[:n_rows].contiguous(),
            q_resid,
            cache,
            scratch,
            scalars=(n_rows,),
        )
        return cache.view(2 * g.page_rows, lay.record_bytes)[:n_rows].clone()

    rec_decode = _run(1)
    rec_verify = _run(4)
    rec_prefill = _run(rows_max)
    assert torch.equal(rec_decode[0], rec_verify[0])
    assert torch.equal(rec_verify, rec_prefill[:4])

    lat_ref = _rmsnorm_glm_ref(kv_a, kv_norm, g.norm_eps)
    oracle = lat_ref.view(torch.uint8) if lay.content_fmt == "bf16" else pack_mla_record_torch(lat_ref, None, lay)
    assert torch.equal(rec_prefill, oracle), f"GLMF {kv_cache}: GPU writer != K1 Torch oracle"


@pytest.mark.parametrize(
    "rope,kv_cache",
    [(True, "bf16"), (True, "i8:i8"), (True, "i4:bf16"), (False, "bf16"), (False, "i8"), (False, "i4")],
)
def test_ml4_rank_pack_byte_identity_and_oracle(rope, kv_cache):
    torch.manual_seed(103)
    rope_dim = 64 if rope else 0
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    prog = compile_rank_pack_aot(ML4, rope=rope, max_rows=16, kv_cache=kv_cache)

    rows_max = 12
    kv = torch.randn((rows_max, 512 + rope_dim), dtype=torch.bfloat16, device="cuda") * 0.8
    kv_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.4 + 1.0
    positions = torch.arange(rows_max, dtype=torch.int64, device="cuda") + 3
    cos_sin = torch.randn((64, 64), dtype=torch.float32, device="cuda") * 0.6
    slots = torch.arange(rows_max, dtype=torch.int64, device="cuda")

    def _run(n_rows: int) -> torch.Tensor:
        cache = torch.full((2, ML4.page_rows * lay.record_bytes), 0x3C, dtype=torch.uint8, device="cuda")
        prog.launch(
            kv[:n_rows].contiguous(),
            kv_norm,
            positions[:n_rows].contiguous(),
            slots[:n_rows].contiguous(),
            cos_sin,
            cache,
            scalars=(n_rows,),
        )
        return cache.view(2 * ML4.page_rows, lay.record_bytes)[:n_rows].clone()

    r1, r4, r12 = _run(1), _run(4), _run(rows_max)
    assert torch.equal(r1[0], r4[0])
    assert torch.equal(r4, r12[:4])

    lat_ref = _rmsnorm_glm_ref(kv[:, :512], kv_norm, ML4.norm_eps)
    rope_ref = _rope_glm_ref(kv[:, 512:], positions, cos_sin) if rope else None
    if lay.content_fmt == "bf16":
        oracle = (torch.cat([lat_ref, rope_ref], dim=-1) if rope else lat_ref).view(torch.uint8)
    else:
        oracle = pack_mla_record_torch(lat_ref, rope_ref, lay)
    assert torch.equal(r12, oracle)


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_kimi_rank_norm_byte_identity_and_oracle(kv_cache):
    torch.manual_seed(104)
    g = KimiMlaGeometry(kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_kimi_mla_rank_norm_aot(g, max_rows=16)

    rows_max = 12
    q_a = torch.randn((rows_max, 1536), dtype=torch.bfloat16, device="cuda") * 0.6
    kv_a = torch.randn((rows_max, 576), dtype=torch.bfloat16, device="cuda") * 0.6
    q_norm = torch.randn((1536,), dtype=torch.bfloat16, device="cuda") * 0.3 + 1.0
    kv_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.3 + 1.0
    slots = torch.arange(rows_max, dtype=torch.int64, device="cuda")

    def _run(n_rows: int) -> torch.Tensor:
        q_resid = torch.empty((n_rows, 1536), dtype=torch.bfloat16, device="cuda")
        cache = torch.full((2, 64, lay.record_bytes), 0xC3, dtype=torch.uint8, device="cuda")
        scratch = torch.empty((prog.scratch_bytes(n_rows)["scratch"],), dtype=torch.uint8, device="cuda")
        prog.launch(
            q_a[:n_rows].contiguous(),
            kv_a[:n_rows].contiguous(),
            q_norm,
            kv_norm,
            slots[:n_rows].contiguous(),
            q_resid,
            cache,
            scratch,
            scalars=(n_rows,),
        )
        return cache.view(128, lay.record_bytes)[:n_rows].clone()

    r1, r4, r12 = _run(1), _run(4), _run(rows_max)
    assert torch.equal(r1[0], r4[0])
    assert torch.equal(r4, r12[:4])

    lat_ref = _rmsnorm_glm_ref(kv_a[:, :512], kv_norm, g.norm_eps)
    rope_ref = kv_a[:, 512:]
    oracle = pack_mla_record_torch(lat_ref, rope_ref, lay)
    assert torch.equal(r12, oracle)


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:i8"])
def test_kimi_draft_producer_rotary_int_oracle(kv_cache):
    torch.manual_seed(105)
    g = MlaDraftGeometry(kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_mla_draft_producer_aot(g, max_rows=8)

    rows = 4
    x = torch.randn((rows, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.2
    slots = torch.arange(rows, dtype=torch.int64, device="cuda")
    positions = torch.tensor([5, 19, 42, 100], dtype=torch.int64, device="cuda")
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64.0))
    w_qkv_a = torch.randn((g.qkv_a_width, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.02
    q_a_norm = torch.ones((1536,), dtype=torch.bfloat16, device="cuda")
    kv_a_norm = torch.ones((512,), dtype=torch.bfloat16, device="cuda")
    w_q_b = torch.randn((g.heads * 192, 1536), dtype=torch.bfloat16, device="cuda") * 0.02
    w_uk = torch.randn((g.heads, 512, 128), dtype=torch.bfloat16, device="cuda") * 0.02
    cache = torch.full((2, 64, lay.record_bytes), 0x77, dtype=torch.uint8, device="cuda")
    query = torch.empty((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda")
    q_resid = torch.empty((rows, 1536), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(rows)["scratch"],), dtype=torch.uint8, device="cuda")
    factor = 1.0

    prog.launch(
        x, slots, positions, inv_freq, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_uk,
        cache, query, q_resid, scratch,
        scalars=(factor, rows),
    )

    g_bf16 = MlaDraftGeometry(kv_cache="bf16")
    prog_bf16 = compile_mla_draft_producer_aot(g_bf16, max_rows=8)
    cache_bf16 = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device="cuda")
    query_bf16 = torch.empty_like(query)
    q_resid_bf16 = torch.empty_like(q_resid)
    prog_bf16.launch(
        x, slots, positions, inv_freq, w_qkv_a, q_a_norm, kv_a_norm, w_q_b, w_uk,
        cache_bf16, query_bf16, q_resid_bf16, scratch,
        scalars=(factor, rows),
    )

    assert torch.equal(query, query_bf16)
    recs_bf16 = cache_bf16.view(128, 576)[:rows]
    oracle = pack_mla_record_torch(recs_bf16[:, :512], recs_bf16[:, 512:], lay)
    got = cache.view(128, lay.record_bytes)[:rows]
    assert torch.equal(got, oracle), f"Kimi draft producer {kv_cache}: GPU != K1 oracle"


@pytest.mark.parametrize("heads,kv_cache", [(64, "bf16"), (32, "bf16"), (64, "i8:bf16"), (64, "i4:i8")])
def test_ml4_draft_producer_bf16_and_int(heads, kv_cache):
    torch.manual_seed(106)
    g = Ml4DraftGeometry(heads=heads, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    assert g.record_bytes == lay.record_bytes
    if kv_cache == "bf16":
        assert g.record_bytes == 1152
    prog = compile_draft_producer_aot(g, max_rows=8)

    rows = 4
    x = torch.randn((rows, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.2
    slots = torch.arange(rows, dtype=torch.int64, device="cuda")
    positions = torch.tensor([1, 7, 13, 29], dtype=torch.int64, device="cuda")
    cos_sin = torch.randn((64, 64), dtype=torch.float32, device="cuda") * 0.5
    unit_s = torch.zeros((heads,), dtype=torch.bfloat16, device="cuda")
    unit_b = torch.ones((heads,), dtype=torch.bfloat16, device="cuda")
    w_q = torch.randn((heads * 128, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.02
    w_kv_a = torch.randn((576, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.02
    kv_a_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0
    w_uk = torch.randn((heads, 512, 64), dtype=torch.bfloat16, device="cuda") * 0.02
    if kv_cache == "bf16":
        cache = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device="cuda")
    else:
        cache = torch.full((2, 64, lay.record_bytes), 0xEE, dtype=torch.uint8, device="cuda")
    query = torch.empty((rows, heads, 576), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(rows)["scratch"],), dtype=torch.uint8, device="cuda")

    prog.launch(
        x, slots, positions, cos_sin, unit_s, unit_b, w_q, w_kv_a, kv_a_norm, w_uk,
        cache, query, scratch,
        scalars=(rows,),
    )

    if kv_cache == "bf16":
        cache1 = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device="cuda")
        query1 = torch.empty((1, heads, 576), dtype=torch.bfloat16, device="cuda")
        prog.launch(
            x[:1].contiguous(), slots[:1].contiguous(), positions[:1].contiguous(),
            cos_sin, unit_s, unit_b, w_q, w_kv_a, kv_a_norm, w_uk,
            cache1, query1, scratch,
            scalars=(1,),
        )
        assert torch.equal(cache1[0, 0], cache[0, 0])
        assert torch.isfinite(cache[0, :rows]).all()
        assert cache[0, :rows].abs().max().item() > 0.0
    else:
        g_bf = Ml4DraftGeometry(heads=heads, kv_cache="bf16")
        prog_bf = compile_draft_producer_aot(g_bf, max_rows=8)
        cache_bf = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device="cuda")
        query_bf = torch.empty_like(query)
        prog_bf.launch(
            x, slots, positions, cos_sin, unit_s, unit_b, w_q, w_kv_a, kv_a_norm, w_uk,
            cache_bf, query_bf, scratch,
            scalars=(rows,),
        )
        recs_bf = cache_bf.view(128, 576)[:rows]
        oracle = pack_mla_record_torch(recs_bf[:, :512], recs_bf[:, 512:], lay)
        assert torch.equal(cache.view(128, lay.record_bytes)[:rows], oracle)


# =============================================================================
# 2. Reader FP32 Oracle Gate + NaN-Poisoned Masked Slots + spec == decode
# =============================================================================


@pytest.mark.parametrize("route", ["decode", "prefill"])
@pytest.mark.parametrize("kv_cache", ["bf16", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_glm53_sparse_mla_reader_oracle(route, kv_cache):
    torch.manual_seed(201)
    g = GLM53
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_glm_sparse_mla_aot(g, route=route, max_rows=8, kv_cache=kv_cache)

    num_pages = 8
    total_slots = num_pages * g.page_rows
    lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    rope = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 0.5
    if lay.content_fmt == "bf16":
        recs = torch.cat([lat, rope], dim=-1).view(torch.uint8)
    else:
        recs = pack_mla_record_torch(lat, rope, lay)
    cache = recs.view(num_pages, g.page_rows * lay.record_bytes).contiguous()
    cache[0, : lay.record_bytes].fill_(0xFF)

    rows = 4
    q = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    indices = torch.full((rows, g.index_topk), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([137, 64, 311, 25], dtype=torch.int32, device="cuda")
    for r in range(rows):
        ln = int(lengths[r].item())
        indices[r, :ln] = torch.randint(1, total_slots, (ln,), dtype=torch.int32, device="cuda")
        if ln > 10:
            indices[r, 3] = -1
            indices[r, 7] = -1

    out = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(8)["scratch"],), dtype=torch.uint8, device="cuda")
    if route == "decode":
        prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows, 8))
    else:
        prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows,))

    oracle = _sparse_mla_fp32_oracle(
        q, cache, indices, lengths, kv_cache=kv_cache, page_rows=g.page_rows,
        softmax_scale=g.softmax_scale, rope_dim=64,
    )
    assert torch.isfinite(out).all()
    assert out.abs().max().item() > 0.0
    cos = _cosine(out, oracle)
    rmse = _rel_rmse(out, oracle)
    assert cos > 0.9999, f"GLM53 {route} {kv_cache}: cos={cos:.6f}, rmse={rmse:.6f}"
    assert rmse < 0.008, f"GLM53 {route} {kv_cache}: rmse={rmse:.6f}"

    if route == "decode":
        out1 = torch.empty((1, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        prog.launch(
            q[:1].contiguous(), cache, indices[:1].contiguous(), lengths[:1].contiguous(),
            out1, scratch, scalars=(1, 8),
        )
        assert torch.equal(out1[0], out[0]), f"GLM53 decode {kv_cache}: spec != decode bitwise!"


@pytest.mark.parametrize("route", ["decode", "prefill"])
@pytest.mark.parametrize("kv_cache", ["bf16", "i8", "i4"])
def test_glmf_nope_sparse_mla_reader_oracle(route, kv_cache):
    torch.manual_seed(202)
    g = GLM53_FLASH
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=0)
    prog = compile_glm_sparse_mla_aot(g, route=route, max_rows=8, kv_cache=kv_cache)

    num_pages = 8
    total_slots = num_pages * g.page_rows
    lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    recs = lat.view(torch.uint8) if lay.content_fmt == "bf16" else pack_mla_record_torch(lat, None, lay)
    cache = recs.view(num_pages, g.page_rows * lay.record_bytes).contiguous()
    cache[0, : lay.record_bytes].fill_(0xFF)

    rows = 4
    q = torch.randn((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda") * 0.3
    indices = torch.full((rows, g.sparse_topk), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([145, 73, 290, 19], dtype=torch.int32, device="cuda")
    for r in range(rows):
        ln = int(lengths[r].item())
        indices[r, :ln] = torch.randint(1, total_slots, (ln,), dtype=torch.int32, device="cuda")

    out = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(8)["scratch"],), dtype=torch.uint8, device="cuda")
    if route == "decode":
        prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows, 8))
    else:
        prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows,))

    oracle = _sparse_mla_fp32_oracle(
        q, cache, indices, lengths, kv_cache=kv_cache, page_rows=g.page_rows,
        softmax_scale=g.softmax_scale, rope_dim=0,
    )
    assert torch.isfinite(out).all()
    assert _cosine(out, oracle) > 0.9999
    assert _rel_rmse(out, oracle) < 0.008

    if route == "decode":
        out1 = torch.empty((1, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        prog.launch(
            q[:1].contiguous(), cache, indices[:1].contiguous(), lengths[:1].contiguous(),
            out1, scratch, scalars=(1, 8),
        )
        assert torch.equal(out1[0], out[0])


@pytest.mark.parametrize(
    "rope,kv_cache",
    [(True, "bf16"), (True, "i8:i8"), (True, "i4:i8"), (False, "bf16"), (False, "i8"), (False, "i4")],
)
def test_ml4_sparse_mla_reader_oracle(rope, kv_cache):
    torch.manual_seed(203)
    rope_dim = 64 if rope else 0
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    for route in ("decode", "prefill"):
        prog = compile_sparse_mla_aot(ML4, rope=rope, route=route, max_rows=4, kv_cache=kv_cache)
        num_pages = 6
        total_slots = num_pages * ML4.page_rows
        lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
        rp = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 0.5 if rope else None
        if lay.content_fmt == "bf16":
            recs = (torch.cat([lat, rp], dim=-1) if rope else lat).view(torch.uint8)
        else:
            recs = pack_mla_record_torch(lat, rp, lay)
        cache = recs.view(num_pages, ML4.page_rows * lay.record_bytes).contiguous()
        q = torch.randn((2, ML4.heads, 512 + rope_dim), dtype=torch.bfloat16, device="cuda") * 0.3
        indices = torch.full((2, ML4.index_topk), -1, dtype=torch.int32, device="cuda")
        lengths = torch.tensor([111, 200], dtype=torch.int32, device="cuda")
        for r in range(2):
            ln = int(lengths[r].item())
            indices[r, :ln] = torch.randint(0, total_slots, (ln,), dtype=torch.int32, device="cuda")
        out = torch.empty((2, ML4.heads, 512), dtype=torch.bfloat16, device="cuda")
        scratch = torch.empty((prog.scratch_bytes(4)["scratch"],), dtype=torch.uint8, device="cuda")
        if route == "decode":
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(2, 4))
        else:
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(2,))
        oracle = _sparse_mla_fp32_oracle(
            q, cache, indices, lengths, kv_cache=kv_cache, page_rows=ML4.page_rows,
            softmax_scale=ML4.softmax_scale, rope_dim=rope_dim,
        )
        assert torch.isfinite(out).all()
        assert _cosine(out, oracle) > 0.9999


@pytest.mark.parametrize(
    "heads,kv_cache",
    [(64, "bf16"), (32, "bf16"), (64, "i8:bf16"), (64, "i8:i8"), (64, "i4:bf16"), (64, "i4:i8")],
)
def test_ml4_draft_attention_reader_oracle(heads, kv_cache):
    torch.manual_seed(204)
    g = Ml4DraftGeometry(heads=heads, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_draft_attention_aot(g, max_rows=8, max_context=2048)

    num_pages = 8
    total_slots = num_pages * 64
    lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    rope = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 0.5
    if lay.content_fmt == "bf16":
        cache = torch.cat([lat, rope], dim=-1).view(num_pages, 64, 576).contiguous()
    else:
        cache = pack_mla_record_torch(lat, rope, lay).view(num_pages, 64, lay.record_bytes).contiguous()

    rows = 4
    q = torch.randn((rows, heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    page_table = torch.tensor([[3, 1, 5, 0, 7, 2]], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([340], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(8)["scratch"],), dtype=torch.uint8, device="cuda")

    prog.launch(
        q, cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch,
        scalars=(rows, 1, page_table.shape[1], prog.geometry["num_splits"], g.softmax_scale),
    )

    oracle = _dense_mla_fp32_oracle(
        q, cache, page_table, cache_seqlens, cu_seqlens_q,
        kv_cache=kv_cache, page_rows=64, softmax_scale=g.softmax_scale,
        window_size=g.window_size, noncausal_block=True, block_window=True,
    )
    assert torch.isfinite(attn).all()
    assert _cosine(attn, oracle) > 0.9999
    assert _rel_rmse(attn, oracle) < 0.008


@pytest.mark.parametrize("mode", ["decode", "extend"])
@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_kimi_dense_mla_reader_oracle(mode, kv_cache):
    torch.manual_seed(205)
    g = KimiMlaGeometry(kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_kimi_dense_mla_aot(g, max_rows=8, max_context=2048, mode=mode)

    num_pages = 8
    total_slots = num_pages * 64
    lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    rope = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 0.5
    cache = pack_mla_record_torch(lat, rope, lay).view(num_pages, 64, lay.record_bytes).contiguous()

    rows = 4
    q = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    if mode == "decode":
        batch = rows
        page_table = torch.tensor(
            [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [5, 2, 7, 1, 0], [6, 0, 3, 2, 1]],
            dtype=torch.int32, device="cuda",
        )
        cache_seqlens = torch.tensor([275, 192, 305, 65], dtype=torch.int32, device="cuda")
        cu_seqlens_q = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
    else:
        batch = 1
        page_table = torch.tensor([[2, 5, 1, 7, 0]], dtype=torch.int32, device="cuda")
        cache_seqlens = torch.tensor([280], dtype=torch.int32, device="cuda")
        cu_seqlens_q = torch.tensor([0, rows], dtype=torch.int32, device="cuda")

    attn = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((rows, g.heads), dtype=torch.float32, device="cuda")
    scratch = torch.empty((max(1, prog.scratch_bytes(8)["scratch"]),), dtype=torch.uint8, device="cuda")
    splits = prog.geometry["num_splits"] if mode == "decode" else 1
    prog.launch(
        q, cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch,
        scalars=(rows, batch, page_table.shape[1], splits),
    )

    oracle = _dense_mla_fp32_oracle(
        q, cache, page_table, cache_seqlens, cu_seqlens_q,
        kv_cache=kv_cache, page_rows=64, softmax_scale=g.softmax_scale,
    )
    assert torch.isfinite(attn).all()
    assert _cosine(attn, oracle) > 0.9999
    assert _rel_rmse(attn, oracle) < 0.008

    if mode == "decode":
        attn1 = torch.empty((1, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        lse1 = torch.empty((1, g.heads), dtype=torch.float32, device="cuda")
        prog.launch(
            q[:1].contiguous(), cache, page_table[:1].contiguous(), cache_seqlens[:1].contiguous(),
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"), attn1, lse1, scratch,
            scalars=(1, 1, page_table.shape[1], splits),
        )
        assert torch.equal(attn1[0], attn[0])


# =============================================================================
# 3. 64-bit Addressing (Int64 Big-PID Past 2^31 / stride) Gate
# =============================================================================


@pytest.mark.parametrize("kv_cache", ["bf16", "i8:i8"])
def test_glm53_sparse_mla_int64_big_pid(kv_cache):
    torch.manual_seed(301)
    g = GLM53
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    page_bytes = g.page_rows * lay.record_bytes
    min_pages = (1 << 31) // page_bytes + 4
    cache = torch.empty((min_pages, page_bytes), dtype=torch.uint8, device="cuda")
    high_page = min_pages - 2
    assert high_page * page_bytes > (1 << 31)

    writer = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache=kv_cache)
    n_tok = 32
    qkv = torch.randn((n_tok, g.qkv_a_width), dtype=torch.bfloat16, device="cuda") * 0.6
    q_norm = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device="cuda")
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(n_tok, dtype=torch.int64, device="cuda") + 10
    cos_sin = torch.randn((64, 64), dtype=torch.float32, device="cuda") * 0.5
    slots = torch.arange(n_tok, dtype=torch.int64, device="cuda") + high_page * g.page_rows
    q_resid = torch.empty((n_tok, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
    writer.launch(qkv, q_norm, kv_norm, positions, slots, cos_sin, q_resid, cache, scalars=(n_tok,))

    lat_ref = _rmsnorm_glm_ref(qkv[:, g.q_lora_rank : g.q_lora_rank + 512], kv_norm, g.norm_eps)
    rope_ref = _rope_glm_ref(qkv[:, g.q_lora_rank + 512 :], positions, cos_sin)
    oracle_rec = (
        torch.cat([lat_ref, rope_ref], dim=-1).view(torch.uint8)
        if lay.content_fmt == "bf16"
        else pack_mla_record_torch(lat_ref, rope_ref, lay)
    )
    written = cache[high_page].view(g.page_rows, lay.record_bytes)[:n_tok]
    assert torch.equal(written, oracle_rec)

    q = torch.randn((2, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    indices = torch.full((2, g.index_topk), -1, dtype=torch.int32, device="cuda")
    indices[:, :n_tok] = slots.to(torch.int32).unsqueeze(0)
    lengths = torch.tensor([n_tok, n_tok], dtype=torch.int32, device="cuda")

    if lay.content_fmt == "bf16":
        kv_f32 = written.view(torch.bfloat16).view(n_tok, 576).float()
    else:
        lat_u, rope_u = unpack_mla_record_torch(written, lay)
        kv_f32 = torch.cat([lat_u, rope_u], dim=-1).float()
    ref_scores = torch.matmul(q.float(), kv_f32.transpose(0, 1)) * g.softmax_scale
    ref_out = torch.matmul(torch.softmax(ref_scores, dim=-1), kv_f32[:, :512])

    for route in ("decode", "prefill"):
        prog = compile_glm_sparse_mla_aot(g, route=route, max_rows=4, kv_cache=kv_cache)
        out = torch.empty((2, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        scratch = torch.empty((prog.scratch_bytes(4)["scratch"],), dtype=torch.uint8, device="cuda")
        if route == "decode":
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(2, 4))
        else:
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(2,))
        assert torch.isfinite(out).all()
        assert _cosine(out, ref_out) > 0.9999
    del cache
    torch.cuda.empty_cache()


@pytest.mark.parametrize("kv_cache", ["bf16", "i8:bf16"])
def test_dense_mla_int64_big_pid(kv_cache):
    torch.manual_seed(302)
    g = Ml4DraftGeometry(heads=64, kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    page_bytes = 64 * lay.record_bytes
    min_pages = (1 << 31) // page_bytes + 4
    high_page = min_pages - 2
    assert high_page * page_bytes > (1 << 31)

    if kv_cache == "bf16":
        cache = torch.empty((min_pages, 64, 576), dtype=torch.bfloat16, device="cuda")
        lat = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda") * 0.5
        rope = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda") * 0.5
        cache[high_page] = torch.cat([lat, rope], dim=-1)
        kv_f32 = cache[high_page].float()
    else:
        cache = torch.empty((min_pages, 64, lay.record_bytes), dtype=torch.uint8, device="cuda")
        lat = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda") * 0.5
        rope = torch.randn((64, 64), dtype=torch.bfloat16, device="cuda") * 0.5
        cache[high_page] = pack_mla_record_torch(lat, rope, lay)
        lat_u, rope_u = unpack_mla_record_torch(cache[high_page], lay)
        kv_f32 = torch.cat([lat_u, rope_u], dim=-1).float()

    prog = compile_draft_attention_aot(g, max_rows=4, max_context=1024)
    q = torch.randn((2, 64, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    page_table = torch.tensor([[high_page]], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([48], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    attn = torch.empty((2, 64, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((2, 64), dtype=torch.float32, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(4)["scratch"],), dtype=torch.uint8, device="cuda")
    prog.launch(
        q, cache, page_table, cache_seqlens, cu_seqlens_q, attn, lse, scratch,
        scalars=(2, 1, 1, 1, g.softmax_scale),
    )

    scores = torch.matmul(q.float(), kv_f32[:48].transpose(0, 1)) * g.softmax_scale
    ref = torch.matmul(torch.softmax(scores, dim=-1), kv_f32[:48, :512])
    assert torch.isfinite(attn).all()
    assert _cosine(attn, ref) > 0.9999
    del cache
    torch.cuda.empty_cache()


# =============================================================================
# 4. CUDA Graph Capture/Replay + Frozen Resolution Reuse Gate
# =============================================================================


def test_cuda_graph_capture_replay_and_live_count_reuse():
    from b12x._lib.runtime_control import kernel_resolution_guard

    torch.manual_seed(401)
    g = GLM53
    kv_cache = "i8:i8"
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_glm_sparse_mla_aot(g, route="decode", max_rows=8, kv_cache=kv_cache)

    num_pages = 4
    total_slots = num_pages * g.page_rows
    lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.5
    rope = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 0.5
    cache = pack_mla_record_torch(lat, rope, lay).view(num_pages, g.page_rows * lay.record_bytes).contiguous()

    q = torch.randn((4, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.3
    indices = torch.randint(0, total_slots, (4, g.index_topk), dtype=torch.int32, device="cuda")
    lengths = torch.tensor([120, 80, 200, 50], dtype=torch.int32, device="cuda")
    out = torch.empty((4, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(8)["scratch"],), dtype=torch.uint8, device="cuda")

    new_lengths = torch.tensor([60, 150, 33, 190], dtype=torch.int32, device="cuda")
    prog.launch(q, cache, indices, lengths, out, scratch, scalars=(4, 8))
    torch.cuda.synchronize()

    # Re-compiling with the same static geometry/capacity hits the compiled cache.
    prog_again = compile_glm_sparse_mla_aot(g, route="decode", max_rows=8, kv_cache=kv_cache)
    assert prog_again.compiled is prog.compiled

    with kernel_resolution_guard("k2_frozen_reuse"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(4, 8))
        torch.cuda.synchronize()

        q.normal_(0.0, 0.3)
        lengths.copy_(new_lengths)
        mem_pre_replay = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == mem_pre_replay

        out_eager = torch.empty((4, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        prog.launch(q, cache, indices, lengths, out_eager, scratch, scalars=(4, 8))
        assert torch.equal(out, out_eager)
        for live_rows in (2, 1):
            out_sub = torch.empty((live_rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
            prog.launch(
                q[:live_rows].contiguous(),
                cache,
                indices[:live_rows].contiguous(),
                lengths[:live_rows].contiguous(),
                out_sub,
                scratch,
                scalars=(live_rows, 8),
            )
            assert torch.equal(out_sub, out_eager[:live_rows])


# =============================================================================
# 5. R2 Review Gates: Unsupported Format Rejection, Cross-Program Byte-Identity
#    with Scattered/Page-Crossing/-1 Slots, and Heavy-Tailed Outlier Oracles
# =============================================================================


def test_mla_kv_cache_rejects_unsupported_rope_and_canonicalizes():
    from b12x.attention._shared.kv_int_quant import canonical_mla_kv_cache
    from b12x.integration.cuteafd._glm_kernels import GlmRankNormPackKV
    from b12x.integration.cuteafd.kimi_mla import CausalMlaDraftGeometry, MlaDraftGeometry

    for bad in ("fp8:i8", "bf16:i8", "fp8:i4", "bf16:i4", "i8:fp8"):
        with pytest.raises(ValueError):
            parse_mla_kv_cache(bad, latent_dim=512, rope_dim=64)
        with pytest.raises(ValueError):
            GlmRankNormPackKV(q_rank=2048, eps=1e-5, kv_cache=bad)
        with pytest.raises(ValueError):
            KimiMlaGeometry(kv_cache=bad)
        with pytest.raises(ValueError):
            MlaDraftGeometry(kv_cache=bad)
        with pytest.raises(ValueError):
            CausalMlaDraftGeometry(kv_cache=bad)
        with pytest.raises(ValueError):
            Ml4DraftGeometry(kv_cache=bad)

    assert canonical_mla_kv_cache("i8", rope_dim=64) == "i8:bf16"
    assert canonical_mla_kv_cache("i4", rope_dim=64) == "i4:bf16"
    assert canonical_mla_kv_cache("fp8:bf16", rope_dim=64) == "fp8"
    assert canonical_mla_kv_cache("bf16:bf16", rope_dim=64) == "bf16"
    assert KimiMlaGeometry(kv_cache="i8") == KimiMlaGeometry(kv_cache="i8:bf16")
    assert KimiMlaGeometry(kv_cache="fp8:bf16") == KimiMlaGeometry(kv_cache="fp8")
    assert Ml4DraftGeometry(kv_cache="i4").kv_cache == "i4:bf16"
    assert Ml4DraftGeometry(kv_cache="bf16:bf16").kv_cache == "bf16"


@pytest.mark.parametrize("kv_cache", ["bf16", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_glm53_cross_program_writer_byte_identity_scattered_slots(kv_cache):
    """Real cross-program byte-identity gate: glm_producer (W8 decode vs W8 prefill vs BF16)
    == glm_stage rank_pack with page-crossing, out-of-order, and -1 masked slots."""
    from b12x.integration.cuteafd.glm_attention import compile_glm_producer_aot

    torch.manual_seed(501)
    g = GLM53
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    n_pages = 4
    n_tok = 16
    # Scattered across all 4 pages, crossing page boundaries (63/64, 127/128, 191/192) + -1 masked slots.
    slots = torch.tensor(
        [131, -1, 63, 64, 192, 5, -1, 127, 128, 255, 0, 191, 77, -1, 200, 12],
        dtype=torch.int64,
        device="cuda",
    )
    positions = torch.arange(n_tok, dtype=torch.int64, device="cuda") + 33
    cos_sin = torch.randn((128, 64), dtype=torch.float32, device="cuda") * 0.5
    x = torch.randn((n_tok, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.6
    # Exact 1-hot embedding: w_qkv_a[r, r] = 1.0 -> x @ w_qkv_a.T == x[:, :qkv_a_width] bit-exact across all GEMMs.
    w_qkv_a = torch.zeros((g.qkv_a_width, g.hidden), dtype=torch.bfloat16, device="cuda")
    w_qkv_a[torch.arange(g.qkv_a_width, device="cuda"), torch.arange(g.qkv_a_width, device="cuda")] = 1.0
    w_qkv_a_fp8 = w_qkv_a.to(torch.float8_e4m3fn)
    w_qkv_a_sc = torch.ones(((g.qkv_a_width + 127) // 128, (g.hidden + 127) // 128), dtype=torch.float32, device="cuda")
    w_qkv_a_ksc = torch.ones(((g.hidden + 127) // 128, g.qkv_a_width), dtype=torch.float32, device="cuda")
    q_norm = torch.randn((g.q_lora_rank,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0
    kv_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0
    w_q_b = torch.zeros((g.heads * g.qk_head_dim, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
    w_q_b_fp8 = w_q_b.to(torch.float8_e4m3fn)
    w_q_b_sc = torch.ones(((g.heads * g.qk_head_dim + 127) // 128, (g.q_lora_rank + 127) // 128), dtype=torch.float32, device="cuda")
    w_uk = torch.zeros((g.heads, 512, g.qk_nope_dim), dtype=torch.bfloat16, device="cuda")
    w_uk_fp8 = w_uk.to(torch.float8_e4m3fn)
    w_uk_sc = torch.ones((g.heads, 512, g.qk_nope_dim // 64), dtype=torch.float32, device="cuda")

    sentinel = torch.full((n_pages, g.page_rows * lay.record_bytes), 0xA5, dtype=torch.uint8, device="cuda")
    cache_stage = sentinel.clone()
    cache_prod_bf16 = sentinel.clone()
    cache_prod_w8_dec = sentinel.clone()
    cache_prod_w8_pre = sentinel.clone()

    qkv = x[:, : g.qkv_a_width].contiguous()
    q_resid = torch.empty((n_tok, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
    query = torch.empty((n_tok, g.heads, g.latent_dim), dtype=torch.bfloat16, device="cuda")

    p_stage = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=32, kv_cache=kv_cache)
    p_stage.launch(qkv, q_norm, kv_norm, positions, slots, cos_sin, q_resid, cache_stage, scalars=(n_tok,))

    p_bf16 = compile_glm_producer_aot(g, max_rows=32, fp8=False, kv_cache=kv_cache)
    s_bf16 = torch.empty((p_bf16.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device="cuda")
    p_bf16.launch(
        x, positions, slots, cos_sin, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk,
        cache_prod_bf16, query, q_resid, s_bf16, scalars=(n_tok,),
    )

    p_w8_dec = compile_glm_producer_aot(g, max_rows=32, fp8_only="decode", kv_cache=kv_cache)
    s_w8_dec = torch.empty((p_w8_dec.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device="cuda")
    p_w8_dec.launch(
        x, positions, slots, cos_sin, w_qkv_a_fp8, w_qkv_a_sc, q_norm, kv_norm,
        w_q_b_fp8, w_q_b_sc, w_uk_fp8, w_uk_sc, cache_prod_w8_dec, query, q_resid, s_w8_dec,
        scalars=(n_tok,),
    )

    p_w8_pre = compile_glm_producer_aot(g, max_rows=32, fp8_only="prefill", kv_cache=kv_cache)
    s_w8_pre = torch.empty((p_w8_pre.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device="cuda")
    p_w8_pre.launch(
        x, positions, slots, cos_sin, w_qkv_a_fp8, w_qkv_a_ksc, q_norm, kv_norm,
        w_q_b_fp8, w_q_b_sc, w_uk_fp8, w_uk_sc, cache_prod_w8_pre, query, q_resid, s_w8_pre,
        scalars=(n_tok, 0),
    )
    torch.cuda.synchronize()

    assert torch.equal(cache_prod_bf16, cache_stage)
    assert torch.equal(cache_prod_w8_dec, cache_stage)
    assert torch.equal(cache_prod_w8_pre, cache_stage)
    # Untouched slots (including masked -1 rows) must keep sentinel 0xA5 untouched.
    written_set = {int(s.item()) for s in slots if int(s.item()) >= 0}
    flat = cache_stage.view(n_pages * g.page_rows, lay.record_bytes)
    for idx in range(n_pages * g.page_rows):
        if idx not in written_set:
            assert (flat[idx] == 0xA5).all()


@pytest.mark.parametrize("kv_cache", ["bf16", "i8", "i4"])
def test_glmf_cross_program_writer_byte_identity_scattered_slots(kv_cache):
    """Real cross-program byte-identity gate: glmf_mla_producer (BF16 & W8 decode/prefill)
    == glmf_stage rank_norm (TP2 seam) with page-crossing, out-of-order, and -1 slots."""
    from b12x.integration.cuteafd.glmf import compile_glmf_mla_producer_aot

    torch.manual_seed(502)
    g = GLM53_FLASH
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=0)
    n_pages = 4
    n_tok = 16
    slots = torch.tensor(
        [131, -1, 63, 64, 192, 5, -1, 127, 128, 255, 0, 191, 77, -1, 200, 12],
        dtype=torch.int64,
        device="cuda",
    )
    x = torch.randn((n_tok, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.6
    w_qkv_a = torch.zeros((g.qkv_a_width, g.hidden), dtype=torch.bfloat16, device="cuda")
    w_qkv_a[torch.arange(g.qkv_a_width, device="cuda"), torch.arange(g.qkv_a_width, device="cuda")] = 1.0
    q_norm = torch.randn((g.q_lora_rank,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0
    kv_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0
    w_q_b = torch.zeros((g.heads * g.qk_head_dim, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
    w_uk = torch.zeros((g.heads, 512, g.qk_nope_dim), dtype=torch.bfloat16, device="cuda")

    sentinel = torch.full((n_pages, g.page_rows * lay.record_bytes), 0xA5, dtype=torch.uint8, device="cuda")
    cache_stage = sentinel.clone()
    cache_prod = sentinel.clone()

    q_a = x[:, : g.q_lora_rank].contiguous()
    kv_a = x[:, g.q_lora_rank : g.qkv_a_width].contiguous()
    q_resid = torch.empty((n_tok, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
    query = torch.empty((n_tok, g.heads, g.latent_dim), dtype=torch.bfloat16, device="cuda")

    p_stage = compile_glmf_stage_aot(g, stage="rank_norm", max_rows=32, kv_cache=kv_cache)
    s_stage = torch.empty((p_stage.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device="cuda")
    p_stage.launch(q_a, kv_a, q_norm, kv_norm, slots, q_resid, cache_stage, s_stage, scalars=(n_tok,))

    p_prod = compile_glmf_mla_producer_aot(g, max_rows=32, fp8=False, kv_cache=kv_cache)
    s_prod = torch.empty((p_prod.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device="cuda")
    p_prod.launch(x, slots, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk, cache_prod, query, q_resid, s_prod, scalars=(n_tok,))
    torch.cuda.synchronize()

    assert torch.equal(cache_prod, cache_stage)
    written_set = {int(s.item()) for s in slots if int(s.item()) >= 0}
    flat = cache_stage.view(n_pages * g.page_rows, lay.record_bytes)
    for idx in range(n_pages * g.page_rows):
        if idx not in written_set:
            assert (flat[idx] == 0xA5).all()


@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_kimi_cross_program_writer_byte_identity_scattered_slots(kv_cache):
    """Real cross-program byte-identity gate: kimi_mla_producer == kimi_mla_rank_norm
    with page-crossing, out-of-order, and -1 masked slots."""
    from b12x.integration.cuteafd.kimi_mla import compile_kimi_mla_producer_aot

    torch.manual_seed(503)
    g = KimiMlaGeometry(kv_cache=kv_cache)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    n_pages = 4
    n_tok = 16
    slots = torch.tensor(
        [131, -1, 63, 64, 192, 5, -1, 127, 128, 255, 0, 191, 77, -1, 200, 12],
        dtype=torch.int64,
        device="cuda",
    )
    x = torch.randn((n_tok, g.hidden), dtype=torch.bfloat16, device="cuda") * 0.6
    w_qkv_a = torch.zeros((g.qkv_a_width, g.hidden), dtype=torch.bfloat16, device="cuda")
    w_qkv_a[torch.arange(g.qkv_a_width, device="cuda"), torch.arange(g.qkv_a_width, device="cuda")] = 1.0
    q_norm = torch.randn((g.q_lora_rank,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0
    kv_norm = torch.randn((512,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0
    w_q_b = torch.zeros((g.heads * 192, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
    w_uk = torch.zeros((g.heads, 512, 128), dtype=torch.bfloat16, device="cuda")

    sentinel = torch.full((n_pages, 64, lay.record_bytes), 0xA5, dtype=torch.uint8, device="cuda")
    cache_stage = sentinel.clone()
    cache_prod = sentinel.clone()

    q_a = x[:, : g.q_lora_rank].contiguous()
    kv_a = x[:, g.q_lora_rank : g.qkv_a_width].contiguous()
    q_resid = torch.empty((n_tok, g.q_lora_rank), dtype=torch.bfloat16, device="cuda")
    query = torch.empty((n_tok, g.heads, 576), dtype=torch.bfloat16, device="cuda")

    p_stage = compile_kimi_mla_rank_norm_aot(g, max_rows=32)
    s_stage = torch.empty((p_stage.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device="cuda")
    p_stage.launch(q_a, kv_a, q_norm, kv_norm, slots, q_resid, cache_stage, s_stage, scalars=(n_tok,))

    p_prod = compile_kimi_mla_producer_aot(g, max_rows=32)
    s_prod = torch.empty((p_prod.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device="cuda")
    p_prod.launch(x, slots, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk, cache_prod, query, q_resid, s_prod, scalars=(n_tok,))
    torch.cuda.synchronize()

    assert torch.equal(cache_prod, cache_stage)
    written_set = {int(s.item()) for s in slots if int(s.item()) >= 0}
    flat = cache_stage.view(n_pages * 64, lay.record_bytes)
    for idx in range(n_pages * 64):
        if idx not in written_set:
            assert (flat[idx] == 0xA5).all()


@pytest.mark.parametrize("kv_cache", ["bf16", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_heavy_tailed_outlier_channels_and_long_context_oracle(kv_cache):
    """Heavy-tailed outlier channels (25x-50x spikes + exact zero rows) + 1024-candidate context."""
    torch.manual_seed(601)
    g = GLM53
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    num_pages = 20
    total_slots = num_pages * g.page_rows
    lat = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 0.25
    rope = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 0.25
    # Inject heavy-tailed outlier channels & exact zero rows.
    outlier_cols = [3, 63, 64, 191, 256, 383, 448, 511]
    lat[:, outlier_cols] *= 30.0
    rope[:, [0, 17, 63]] *= 25.0
    lat[::47].zero_()
    rope[::47].zero_()

    recs = (
        torch.cat([lat, rope], dim=-1).view(torch.uint8)
        if lay.content_fmt == "bf16"
        else pack_mla_record_torch(lat, rope, lay)
    )
    cache = recs.view(num_pages, g.page_rows * lay.record_bytes).contiguous()

    rows = 2
    q = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 0.2
    indices = torch.full((rows, g.index_topk), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([1024, 777], dtype=torch.int32, device="cuda")
    indices[0, :1024] = torch.randint(0, total_slots, (1024,), dtype=torch.int32, device="cuda")
    indices[1, :777] = torch.randint(0, total_slots, (777,), dtype=torch.int32, device="cuda")

    oracle = _sparse_mla_fp32_oracle(
        q, cache, indices, lengths, kv_cache=kv_cache, page_rows=g.page_rows,
        softmax_scale=g.softmax_scale, rope_dim=64,
    )
    for route in ("decode", "prefill"):
        prog = compile_glm_sparse_mla_aot(g, route=route, max_rows=4, kv_cache=kv_cache)
        out = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        scratch = torch.empty((prog.scratch_bytes(4)["scratch"],), dtype=torch.uint8, device="cuda")
        if route == "decode":
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows, 4))
        else:
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows,))
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        assert _cosine(out, oracle) > 0.9999
        assert _rel_rmse(out, oracle) < 0.008


@pytest.mark.parametrize("route", ["decode", "prefill"])
@pytest.mark.parametrize("kv_cache", ["i8:bf16", "i8:i8", "i4:bf16", "i4:i8"])
def test_glm53_sparse_mla_extreme_magnitudes_and_poisoned_slots(route, kv_cache):
    """Range-safety & accuracy gate for |x|=1e5, |x|=1e-5, zeros, mixed groups, and 0xFF slot 0."""
    torch.manual_seed(602)
    g = GLM53
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    prog = compile_glm_sparse_mla_aot(g, route=route, max_rows=8, kv_cache=kv_cache)

    num_pages = 4
    total_slots = num_pages * g.page_rows
    rows = 4
    indices = torch.full((rows, g.index_topk), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([137, 64, 193, 25], dtype=torch.int32, device="cuda")
    for r in range(rows):
        ln = int(lengths[r].item())
        indices[r, :ln] = torch.randint(1, total_slots, (ln,), dtype=torch.int32, device="cuda")
        if ln > 10:
            indices[r, 3] = -1
            indices[r, 7] = -1

    def _run_case(q: torch.Tensor, lat: torch.Tensor, rope: torch.Tensor, *, saturated: bool = False):
        recs = pack_mla_record_torch(lat, rope, lay)
        cache = recs.view(num_pages, g.page_rows * lay.record_bytes).contiguous()
        cache[0, : lay.record_bytes].fill_(0xFF)
        out = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
        scratch = torch.empty((prog.scratch_bytes(8)["scratch"],), dtype=torch.uint8, device="cuda")
        if route == "decode":
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows, 8))
        else:
            prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows,))
        oracle = _sparse_mla_fp32_oracle(
            q, cache, indices, lengths, kv_cache=kv_cache, page_rows=g.page_rows,
            softmax_scale=g.softmax_scale, rope_dim=64,
        )
        assert torch.isfinite(out).all(), f"GLM53 {route} {kv_cache}: non-finite out"
        assert out.abs().max().item() > 0.0
        if not saturated:
            cos = _cosine(out, oracle)
            rmse = _rel_rmse(out, oracle)
            assert cos > 0.9999, f"GLM53 {route} {kv_cache}: cos={cos:.6f}, rmse={rmse:.6f}"
            assert rmse < 0.008, f"GLM53 {route} {kv_cache}: rmse={rmse:.6f}"
        else:
            lu, ru = unpack_mla_record_torch(cache.view(total_slots, lay.record_bytes), lay)
            kv_all = torch.cat([lu, ru], dim=-1).float()
            untied = torch.zeros((rows, g.heads), dtype=torch.bool, device="cuda")
            for r in range(rows):
                ln = int(lengths[r].item())
                idx_v = indices[r, :ln][indices[r, :ln] >= 0].long()
                top2 = (torch.matmul(q[r].float(), kv_all[idx_v].T) * g.softmax_scale).topk(2, dim=-1).values
                untied[r] = ((top2[:, 0] - top2[:, 1]) / top2[:, 0].abs().clamp_min(1e-6)) > 0.02
            assert untied.sum().item() > (rows * g.heads) // 2
            cos = _cosine(out[untied], oracle[untied])
            rmse = _rel_rmse(out[untied], oracle[untied])
            assert cos > 0.9999, f"GLM53 {route} {kv_cache} untied: cos={cos:.6f}, rmse={rmse:.6f}"
            assert rmse < 0.008, f"GLM53 {route} {kv_cache} untied: rmse={rmse:.6f}"
        if route == "decode":
            out1 = torch.empty((1, g.heads, 512), dtype=torch.bfloat16, device="cuda")
            prog.launch(
                q[:1].contiguous(), cache, indices[:1].contiguous(), lengths[:1].contiguous(),
                out1, scratch, scalars=(1, 8),
            )
            assert torch.equal(out1[0], out[0]), f"GLM53 decode {kv_cache}: spec != decode bitwise!"

    # Case A: |K| = 1e5, exact zeros, and mixed 1e5/1e-3 inside same 64-dim group; Q ~ 1e-5.
    lat_a = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 1e5
    rope_a = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 1e5
    lat_a[::11].zero_()
    rope_a[::11].zero_()
    lat_a[1::3, 2:] *= 1e-8
    q_a = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 1e-5
    q_a[:, 0].zero_()
    _run_case(q_a, lat_a, rope_a)

    # Case B: |Q| = 1e5, |K| = 1e-5.
    lat_b = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 1e-5
    rope_b = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 1e-5
    q_b = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 1e5
    q_b[:, 3].zero_()
    _run_case(q_b, lat_b, rope_b)

    # Case C: |Q| = 1e5 and |K| = 1e5.
    lat_c = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 1e5
    rope_c = torch.randn((total_slots, 64), dtype=torch.bfloat16, device="cuda") * 1e5
    q_c = torch.randn((rows, g.heads, 576), dtype=torch.bfloat16, device="cuda") * 1e5
    _run_case(q_c, lat_c, rope_c, saturated=True)


@pytest.mark.parametrize("route", ["decode", "prefill"])
@pytest.mark.parametrize("kv_cache", ["i8", "i4"])
def test_glmf_sparse_mla_extreme_magnitudes_and_poisoned_slots(route, kv_cache):
    """Range-safety & accuracy gate for GLMF NoPE |x|=1e5, |x|=1e-5, zeros, and 0xFF slot 0."""
    torch.manual_seed(603)
    g = GLM53_FLASH
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=0)
    prog = compile_glm_sparse_mla_aot(g, route=route, max_rows=8, kv_cache=kv_cache)

    num_pages = 4
    total_slots = num_pages * g.page_rows
    rows = 4
    indices = torch.full((rows, g.sparse_topk), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([145, 73, 199, 19], dtype=torch.int32, device="cuda")
    for r in range(rows):
        ln = int(lengths[r].item())
        indices[r, :ln] = torch.randint(1, total_slots, (ln,), dtype=torch.int32, device="cuda")
        if ln > 10:
            indices[r, 4] = -1

    lat_a = torch.randn((total_slots, 512), dtype=torch.bfloat16, device="cuda") * 1e5
    lat_a[::13].zero_()
    lat_a[1::3, 2:] *= 1e-8
    recs = pack_mla_record_torch(lat_a, None, lay)
    cache = recs.view(num_pages, g.page_rows * lay.record_bytes).contiguous()
    cache[0, : lay.record_bytes].fill_(0xFF)
    q_a = torch.randn((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda") * 1e-5
    out = torch.empty((rows, g.heads, 512), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty((prog.scratch_bytes(8)["scratch"],), dtype=torch.uint8, device="cuda")
    if route == "decode":
        prog.launch(q_a, cache, indices, lengths, out, scratch, scalars=(rows, 8))
    else:
        prog.launch(q_a, cache, indices, lengths, out, scratch, scalars=(rows,))
    oracle = _sparse_mla_fp32_oracle(
        q_a, cache, indices, lengths, kv_cache=kv_cache, page_rows=g.page_rows,
        softmax_scale=g.softmax_scale, rope_dim=0,
    )
    assert torch.isfinite(out).all()
    assert out.abs().max().item() > 0.0
    assert _cosine(out, oracle) > 0.9999
    assert _rel_rmse(out, oracle) < 0.008
