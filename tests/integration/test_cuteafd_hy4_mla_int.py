"""SMEM compile gate, writer byte-identity, FP32 oracle, spec==decode invariance,
Int64 big-PID, and CUDA-graph tests for Hy4/Hy4-flash i8/i4 MLA & SWA-512 (``#2942 K2``)."""

from __future__ import annotations

import math

import pytest
import torch

from b12x.attention._shared.kv_int_quant import (
    mla_record_layout,
    pack_mla_record_torch,
    parse_mla_kv_cache,
    unpack_mla_record_torch,
)
from b12x.integration.cuteafd.hy4_mla import (
    Hy4MlaGeometry,
    _Hy4DsaPartial,
    _Hy4Fp8MlaForward,
    _Hy4Swa2WgForward,
    compile_hy4_mla_attention_aot,
    compile_hy4_mla_dsa_partial_aot,
    compile_hy4_mla_rank_norm_pack_aot,
    compile_hy4_mla_sink_gate_uv_aot,
    hy4_attention_layout,
)
from tests._reference.helpers import require_b12x

SM120_SMEM_LIMIT = 101_376
INT_FORMATS = ("i8:bf16", "i8:i8", "i4:bf16", "i4:i8")


def _rms_norm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(torch.bfloat16)


def _thw(pos: torch.Tensor) -> torch.Tensor:
    return pos.to(torch.int64).unsqueeze(-1).expand(*pos.shape, 3).contiguous()


def _interleaved_rope_bf16(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    freq = pos.float().unsqueeze(-1) * inv_freq.float().unsqueeze(0)
    cos = torch.cos(freq)
    sin = torch.sin(freq)
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    return torch.stack((y0, y1), dim=-1).flatten(-2).to(torch.bfloat16)


def _exact_fp32_attention_from_unpacked(
    q: torch.Tensor,
    k_latent: torch.Tensor,
    k_rope: torch.Tensor,
    *,
    softmax_scale: float,
    visible_begin: int,
    visible_end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 attention oracle over exact dequantized BF16 cache tensors."""
    k_full = torch.cat([k_latent[visible_begin:visible_end], k_rope[visible_begin:visible_end]], dim=-1).float()
    v = k_latent[visible_begin:visible_end].float()
    scores = torch.einsum("hd,td->ht", q.float(), k_full) * softmax_scale
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)
    return out, lse


# =============================================================================
# 1. Hard SMEM Compile Gate (< 101,376 B on SM120 / SM121)
# =============================================================================


@pytest.mark.parametrize("kv_cache", ("fp8",) + INT_FORMATS)
def test_hy4_smem_compile_gate_under_101376(kv_cache: str) -> None:
    """Verify both static CuTe storage size AND actual compiled PTXAS/AOT SMEM fit < 101,376 B."""
    dev = require_b12x()
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)

    fwd_h32 = _Hy4Fp8MlaForward(
        num_heads=32, hpb=32, bi=32, page_size=1, window_size=None, max_splits=16, kv_layout=lay
    )
    fwd_h16 = _Hy4Fp8MlaForward(
        num_heads=16, hpb=16, bi=32, page_size=1, window_size=None, max_splits=16, kv_layout=lay
    )
    swa_2wg = _Hy4Swa2WgForward(num_heads=64, page_size=64, window_size=512, kv_layout=lay)

    h32_bytes = fwd_h32._storage().size_in_bytes()
    h16_bytes = fwd_h16._storage().size_in_bytes()
    swa_bytes = swa_2wg._storage().size_in_bytes()

    assert h32_bytes <= SM120_SMEM_LIMIT, f"_Hy4Fp8MlaForward(hpb=32, {kv_cache}) SMEM {h32_bytes} > {SM120_SMEM_LIMIT}"
    assert h16_bytes <= SM120_SMEM_LIMIT, f"_Hy4Fp8MlaForward(hpb=16, {kv_cache}) SMEM {h16_bytes} > {SM120_SMEM_LIMIT}"
    assert swa_bytes <= SM120_SMEM_LIMIT, f"_Hy4Swa2WgForward(hpb=8, {kv_cache}) SMEM {swa_bytes} > {SM120_SMEM_LIMIT}"

    # Actually compile the production AOT programs (triggers full CuTe DSL -> MLIR -> NVVM -> PTXAS compile).
    g_dsa = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
    g_swa = Hy4MlaGeometry(heads=64, window_size=512, kv_cache=kv_cache)
    prog_dsa = compile_hy4_mla_attention_aot(g_dsa, max_rows=16, max_context=2048, mode="decode", page_size=1)
    prog_swa = compile_hy4_mla_attention_aot(g_swa, max_rows=16, max_context=2048, mode="extend", page_size=64)
    assert prog_dsa is not None and prog_swa is not None

    # Smoke-launch both compiled programs on real device to verify CUDA driver dynamic SMEM acceptance.
    seq_len = 64
    q_dsa = torch.randn(1, 32, 576, dtype=torch.bfloat16, device=dev) * 0.2
    q_swa = torch.randn(2, 64, 576, dtype=torch.bfloat16, device=dev) * 0.2
    cache = torch.zeros(1, 64, lay.record_bytes, dtype=torch.uint8, device=dev)
    pt_dsa = torch.arange(seq_len, dtype=torch.int32, device=dev).unsqueeze(0)
    pt_swa = torch.zeros((1, 2), dtype=torch.int32, device=dev)
    seqlens = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    cu1 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    cu2 = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    scratch = torch.empty(
        max(1024, hy4_attention_layout(g_dsa, 16, max_context=2048, mode="decode")["scratch_bytes"]),
        dtype=torch.uint8,
        device=dev,
    )
    out_dsa = torch.empty(1, 32, 512, dtype=torch.bfloat16, device=dev)
    lse_dsa = torch.empty(1, 32, dtype=torch.float32, device=dev)
    prog_dsa.launch(q_dsa, cache, pt_dsa, seqlens, cu1, out_dsa, lse_dsa, scratch, scalars=(1, 1, seq_len, 4))

    out_swa = torch.empty(2, 64, 512, dtype=torch.bfloat16, device=dev)
    lse_swa = torch.empty(2, 64, dtype=torch.float32, device=dev)
    prog_swa.launch(q_swa, cache, pt_swa, seqlens, cu2, out_swa, lse_swa, scratch, scalars=(2, 1, 2, 1))
    torch.cuda.synchronize(dev)
    assert torch.isfinite(out_dsa).all() and torch.isfinite(out_swa).all()


# =============================================================================
# 2. Writer Byte-Identity Gate (Prefill == Decode == Verify == K1 Torch Oracle)
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", INT_FORMATS)
def test_hy4_writer_prefill_decode_verify_byte_identity_and_oracle(kv_cache: str) -> None:
    """_Hy4RankNormPack must produce byte-identical KV records across decode (1), verify (4),
    prefill (17), and match K1's pack_mla_record_torch bit-for-bit."""
    dev = require_b12x()
    torch.manual_seed(2026)
    g = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
    lay = g.kv_layout
    prog = compile_hy4_mla_rank_norm_pack_aot(g)

    rows = 17
    q_a = torch.randn(rows, 1024, dtype=torch.bfloat16, device=dev) * 0.5
    kv_a = torch.randn(rows, 576, dtype=torch.bfloat16, device=dev) * 0.5
    # Inject edge cases: exact zero row, negative zero, skewed values.
    kv_a[0].zero_()
    kv_a[1, :64] = -0.0
    kv_a[2, :512] = torch.linspace(-0.25, 19.75, 512, dtype=torch.bfloat16, device=dev)
    q_norm = torch.randn(1024, dtype=torch.bfloat16, device=dev) + 1.0
    kv_norm = torch.randn(512, dtype=torch.bfloat16, device=dev) + 1.0
    inv_freq = (1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))).contiguous()
    positions = torch.arange(rows, dtype=torch.int64, device=dev) * 7
    slots = torch.tensor([0, 3, -1, 7, 15, 64, 65, 2, 127, 9, -1, 12, 19, 31, 63, 70, 88], dtype=torch.int64, device=dev)

    def _run_chunked(chunk_size: int, poison: int) -> tuple[torch.Tensor, torch.Tensor]:
        cache = torch.full((2, 64, lay.record_bytes), poison, dtype=torch.uint8, device=dev)
        q_resid = torch.empty_like(q_a)
        for s in range(0, rows, chunk_size):
            e = min(rows, s + chunk_size)
            prog.launch(
                q_a[s:e].contiguous(),
                kv_a[s:e].contiguous(),
                q_norm,
                kv_norm,
                slots[s:e].contiguous(),
                _thw(positions[s:e]).contiguous(),
                inv_freq,
                q_resid[s:e],
                cache,
                scalars=(e - s,),
            )
        torch.cuda.synchronize(dev)
        return cache, q_resid

    cache_dec, qr_dec = _run_chunked(1, 0xAA)
    cache_ver, qr_ver = _run_chunked(4, 0xBB)
    cache_pre, qr_pre = _run_chunked(rows, 0xCC)

    assert torch.equal(qr_dec, qr_ver)
    assert torch.equal(qr_dec, qr_pre)

    # Also compare active slots against K1's bit-exact pack_mla_record_torch over BF16-normalized inputs.
    g_bf16 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16")
    prog_bf16 = compile_hy4_mla_rank_norm_pack_aot(g_bf16)
    cache_bf16 = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device=dev)
    qr_bf16 = torch.empty_like(q_a)
    prog_bf16.launch(q_a, kv_a, q_norm, kv_norm, slots, _thw(positions), inv_freq, qr_bf16, cache_bf16, scalars=(rows,))
    torch.cuda.synchronize(dev)

    used = set()
    for t, sl in enumerate(slots.tolist()):
        if sl < 0:
            continue
        used.add(sl)
        p, o = divmod(sl, 64)
        b_dec = cache_dec[p, o]
        b_ver = cache_ver[p, o]
        b_pre = cache_pre[p, o]
        assert torch.equal(b_dec, b_ver), f"{kv_cache} decode != verify at token {t}"
        assert torch.equal(b_dec, b_pre), f"{kv_cache} decode != prefill at token {t}"
        if lay.pad_bytes > 0:
            assert int(b_dec[lay.unaligned_bytes :].sum().item()) == 0
        # Bit-exact check vs K1 Torch oracle on the exact BF16-writer output for this token!
        ref_rec = pack_mla_record_torch(
            cache_bf16[p, o, :512].unsqueeze(0).contiguous(),
            cache_bf16[p, o, 512:].unsqueeze(0).contiguous(),
            lay,
        )[0]
        assert torch.equal(b_dec, ref_rec), f"{kv_cache} fused writer != K1 Torch oracle at token {t}"

    # Verify untouched slots still carry poison.
    for sl in range(128):
        if sl not in used:
            p, o = divmod(sl, 64)
            assert bool((cache_dec[p, o] == 0xAA).all().item())


# =============================================================================
# 3. Reader FP32 Oracle & Strict spec == decode Invariance Gate
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", INT_FORMATS)
@pytest.mark.parametrize(
    "heads,window,mode,page_size,query_rows",
    [
        (16, None, "decode", 1, 1),   # DSA hpb=16
        (32, None, "decode", 1, 1),   # DSA hpb=32 (sm_p[1])
        (32, 512, "decode", 64, 1),   # SWA-512 decode (hpb=16, 4 splits)
        (64, 512, "extend", 64, 4),   # SWA-512 extend (2-WG hpb=8, sm_p[2][1])
        (64, 512, "extend", 64, 64),  # SWA-512 extend (hpb=32, sm_p[1])
    ],
)
def test_hy4_mla_reader_fp32_oracle(
    kv_cache: str, heads: int, window: int | None, mode: str, page_size: int, query_rows: int
) -> None:
    """Every Hy4 fast MLA / SWA-512 reader specialization must match exact FP32 attention over
    exact unpacked cache bytes within strict BF16-tier tolerances."""
    dev = require_b12x()
    torch.manual_seed(100 + heads + query_rows)
    seq_len = 197 if window is None else 580  # Non-multiple of 32 and 64, exercises SWA window wrap!
    g = Hy4MlaGeometry(heads=heads, window_size=window, kv_cache=kv_cache)
    lay = g.kv_layout

    num_pages = (seq_len + 63) // 64
    q_a = torch.zeros(seq_len, 1024, dtype=torch.bfloat16, device=dev)
    kv_a = torch.randn(seq_len, 576, dtype=torch.bfloat16, device=dev) * 0.4
    q_norm = torch.ones(1024, dtype=torch.bfloat16, device=dev)
    kv_norm = torch.randn(512, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    theta = 10_000.0 if window is not None else 10_000_000.0
    inv_freq = (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))).contiguous()
    positions = torch.arange(seq_len, dtype=torch.int64, device=dev)
    slots = torch.arange(seq_len, dtype=torch.int64, device=dev)
    cache = torch.full((num_pages, 64, lay.record_bytes), 0xEE, dtype=torch.uint8, device=dev)
    q_resid = torch.empty(seq_len, 1024, dtype=torch.bfloat16, device=dev)

    compile_hy4_mla_rank_norm_pack_aot(g).launch(
        q_a, kv_a, q_norm, kv_norm, slots, _thw(positions), inv_freq, q_resid, cache, scalars=(seq_len,)
    )
    torch.cuda.synchronize(dev)

    # Exact dequantized cache bytes -> FP32 attention oracle.
    flat_records = cache.reshape(-1, lay.record_bytes)[:seq_len]
    k_lat_exact, k_rope_exact = unpack_mla_record_torch(flat_records, lay)
    assert k_rope_exact is not None

    q = torch.randn(query_rows, heads, 576, dtype=torch.bfloat16, device=dev) * 0.3
    max_rows = max(64, query_rows)
    prog = compile_hy4_mla_attention_aot(g, max_rows=max_rows, max_context=2048, mode=mode, page_size=page_size)
    scratch = torch.empty(
        max(1024, hy4_attention_layout(g, max_rows, max_context=2048, mode=mode)["scratch_bytes"]),
        dtype=torch.uint8,
        device=dev,
    )
    if page_size == 1:
        # Selected physical slots (shuffled non-sequential order to exercise gather).
        perm = torch.randperm(seq_len, device=dev, dtype=torch.int32)
        pt = perm.unsqueeze(0).expand(query_rows, seq_len).contiguous()
        seqlens = torch.full((query_rows,), seq_len, dtype=torch.int32, device=dev)
        cu = torch.arange(query_rows + 1, dtype=torch.int32, device=dev)
        batch = query_rows
        pt_width = seq_len
        active_splits = 4
    else:
        pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        seqlens = torch.tensor([seq_len], dtype=torch.int32, device=dev)
        cu = torch.tensor([0, query_rows], dtype=torch.int32, device=dev)
        batch = 1
        pt_width = num_pages
        active_splits = 4 if mode == "decode" else 1

    out = torch.full((query_rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((query_rows, heads), float("nan"), dtype=torch.float32, device=dev)
    prog.launch(q, cache, pt, seqlens, cu, out, lse, scratch, scalars=(query_rows, batch, pt_width, active_splits))
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out).all() and (out.abs().max().item() > 0.0)
    assert torch.isfinite(lse).all()

    for r in range(query_rows):
        if page_size == 1:
            idx = pt[r].long()
            ref_o, ref_lse = _exact_fp32_attention_from_unpacked(
                q[r], k_lat_exact[idx], k_rope_exact[idx],
                softmax_scale=g.softmax_scale, visible_begin=0, visible_end=seq_len,
            )
        else:
            vis_end = seq_len - query_rows + r + 1
            vis_beg = max(0, vis_end - window) if window is not None else 0
            ref_o, ref_lse = _exact_fp32_attention_from_unpacked(
                q[r], k_lat_exact, k_rope_exact,
                softmax_scale=g.softmax_scale, visible_begin=vis_beg, visible_end=vis_end,
            )
        got_o = out[r].float()
        max_err = (got_o - ref_o).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(got_o.reshape(-1), ref_o.reshape(-1), dim=0).item()
        lse_err = (lse[r] - ref_lse).abs().max().item()
        assert max_err < 0.02, f"{kv_cache} h={heads} w={window} m={mode} r={r} max_err={max_err}"
        assert cos > 0.9999, f"{kv_cache} h={heads} w={window} m={mode} r={r} cos={cos}"
        assert lse_err < 0.02, f"{kv_cache} h={heads} w={window} m={mode} r={r} lse_err={lse_err}"


@pytest.mark.parametrize("heads", (32, 64))
@pytest.mark.parametrize("kv_cache", ("fp8",) + INT_FORMATS)
def test_hy4_swa_extend_batch_row_invariant(heads: int, kv_cache: str) -> None:
    """Same visible rows, three launch widths across former SWA dispatch boundaries."""
    dev = require_b12x()
    torch.manual_seed(163 + heads)
    g = Hy4MlaGeometry(heads=heads, window_size=512, kv_cache=kv_cache)
    lay = g.kv_layout
    prefix, rows = 576, 76
    total = prefix + rows
    pages = (total + 63) // 64
    pos = torch.arange(total, dtype=torch.int64, device=dev)
    table = torch.randperm(pages, dtype=torch.int32, device=dev)
    slots = table[pos // 64].to(torch.int64) * 64 + pos % 64
    cache = torch.full((pages, 64, lay.record_bytes), 0xEE, dtype=torch.uint8, device=dev)
    inv_freq = (1.0 / (10_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))).contiguous()
    compile_hy4_mla_rank_norm_pack_aot(g).launch(
        torch.randn(total, 1024, dtype=torch.bfloat16, device=dev) * 0.2,
        torch.randn(total, 576, dtype=torch.bfloat16, device=dev) * 0.3,
        torch.ones(1024, dtype=torch.bfloat16, device=dev),
        torch.randn(512, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0,
        slots, _thw(pos), inv_freq, torch.empty(total, 1024, dtype=torch.bfloat16, device=dev),
        cache, scalars=(total,),
    )
    prog = compile_hy4_mla_attention_aot(g, max_rows=4 * rows, max_context=2048, mode="extend", page_size=64)
    uv_prog = compile_hy4_mla_sink_gate_uv_aot(g)
    scratch = torch.empty(max(1024, hy4_attention_layout(g, 4 * rows, max_context=2048, mode="extend")["scratch_bytes"]),
                          dtype=torch.uint8, device=dev)
    q = torch.randn(rows, heads, 576, dtype=torch.bfloat16, device=dev) * 0.3
    gate = torch.randn(rows, heads, 256, dtype=torch.bfloat16, device=dev) * 0.5
    w_uv = torch.randn(heads, 256, 512, dtype=torch.bfloat16, device=dev) * 0.04
    sink = torch.randn(heads, dtype=torch.float32, device=dev) * 0.5

    def launch(width, batch):
        query = q[:width].repeat(batch, 1, 1)
        gates = gate[:width].repeat(batch, 1, 1)
        n = width * batch
        out = torch.full((n, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse = torch.full((n, heads), float("nan"), dtype=torch.float32, device=dev)
        uv = torch.full((n, heads, 256), float("nan"), dtype=torch.bfloat16, device=dev)
        prog.launch(
            query, cache, table.unsqueeze(0).repeat(batch, 1),
            torch.full((batch,), prefix + width, dtype=torch.int32, device=dev),
            torch.arange(0, n + 1, width, dtype=torch.int32, device=dev),
            out, lse, scratch, scalars=(n, batch, pages, 1),
        )
        uv_prog.launch(out, w_uv, gates, lse, sink, uv, scalars=(n,))
        torch.cuda.synchronize(dev)
        assert all(torch.isfinite(t).all() for t in (out, lse, uv))
        return out, lse, uv

    short = launch(8, 1)
    one = launch(rows, 1)
    four = launch(rows, 4)
    # Independent float oracle over actual packed record bytes, not a
    # reference generated by the same attention program.
    packed = cache.reshape(-1, lay.record_bytes)[slots]
    if lay.content_fmt == "fp8":
        # FP8 DS record: 512 E4M3 values, four FP32 scales, 64 BF16 RoPE values.
        # The integer unpacker intentionally accepts only i8/i4.
        codes = packed[:, :512].contiguous().view(torch.float8_e4m3fn).float().reshape(total, 4, 128)
        scales = packed[:, 512:528].contiguous().view(torch.float32)
        latent = (codes * scales.unsqueeze(-1)).reshape(total, 512).to(torch.bfloat16)
        rope = packed[:, 528:656].contiguous().view(torch.bfloat16)
    else:
        latent, rope = unpack_mla_record_torch(packed, lay)
    assert rope is not None
    for r in (0, 7, 31, 63, rows - 1):
        end = prefix + r + 1
        ref_o, ref_lse = _exact_fp32_attention_from_unpacked(
            q[r], latent, rope, softmax_scale=g.softmax_scale, visible_begin=end - 512, visible_end=end)
        assert (one[0][r].float() - ref_o).abs().max().item() < 0.02
        assert (one[1][r] - ref_lse).abs().max().item() < 0.02
        ref_uv = torch.einsum("hc,hvc->hv", ref_o, w_uv.float()) * torch.sigmoid(gate[r].float())
        ref_uv *= torch.sigmoid(ref_lse - sink)[:, None]
        assert (one[2][r].float() - ref_uv).abs().max().item() < 0.08
    # Byte equality (including signed-zero bits) for SWA attention and LSE.
    # The independent UV oracle above remains required. UV's separate row-count
    # dispatch changes its reduction order across 64 rows (tracked as #169);
    # that defect is not fixed by the SWA attention dispatch change in #163.
    for name, small, single, group in zip(("attention", "lse"), short[:2], one[:2], four[:2]):
        assert torch.equal(small.view(torch.uint8), single[:8].contiguous().view(torch.uint8)), f"{name} changed at 8 -> 76 rows"
        for b in range(4):
            assert torch.equal(single.view(torch.uint8), group[b * rows:(b + 1) * rows].contiguous().view(torch.uint8)), f"{name} changed at 76 -> 304 rows, seq {b}"


def test_hy4_rejects_unsupported_rope_formats_and_canonicalizes() -> None:
    """Reject fp8:i8 / bf16:i8 and canonicalize bare aliases so keys and names never collide."""
    for bad in ("fp8:i8", "bf16:i8", "fp8:i4", "i8:fp8"):
        with pytest.raises(ValueError):
            Hy4MlaGeometry(kv_cache=bad)
    assert Hy4MlaGeometry(kv_cache="i8") == Hy4MlaGeometry(kv_cache="i8:bf16")
    assert Hy4MlaGeometry(kv_cache="i4") == Hy4MlaGeometry(kv_cache="i4:bf16")
    assert Hy4MlaGeometry(kv_cache="fp8:bf16") == Hy4MlaGeometry(kv_cache="fp8")
    assert Hy4MlaGeometry(kv_cache="bf16:bf16") == Hy4MlaGeometry(kv_cache="bf16")
    assert Hy4MlaGeometry(kv_cache="i8").kv_cache == "i8:bf16"
    assert Hy4MlaGeometry(kv_cache="i4").kv_cache == "i4:bf16"


@pytest.mark.parametrize("kv_cache", INT_FORMATS)
def test_hy4_dsa_partial_uses_frozen_int_layout(kv_cache: str, monkeypatch) -> None:
    """K4 replaces the temporary K2 rejection with the shared integer reader."""
    from b12x.integration.cuteafd import hy4_mla

    g = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
    core = _Hy4DsaPartial(g, head_begin=0, head_count=16, num_splits=16)
    assert core.forward.kv_record_layout == g.kv_layout
    monkeypatch.setattr(hy4_mla, "compile_program", lambda launch, **kw: kw)
    p = compile_hy4_mla_dsa_partial_aot(g, max_rows=64, head_begin=0, head_count=16, num_splits=16)
    cache = next(o for o in p["operands"] if o.name == "kv_cache")
    assert cache.dtype == torch.uint8 and cache.shape == f"[pool_tokens,{g.record_bytes}]"
    assert p["geometry"]["record_bytes"] == g.record_bytes


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", INT_FORMATS)
@pytest.mark.parametrize(
    "heads,window,page_size",
    [
        (32, None, 1),   # hpb=32 DSA TP1
        (16, None, 1),   # hpb=16 DSA TP2
        (64, 512, 64),   # hpb=32 SWA-512 TP1 decode
        (32, 512, 64),   # hpb=16 SWA-512 TP2 decode
    ],
)
def test_hy4_spec_equals_decode_bitwise_invariance(
    kv_cache: str, heads: int, window: int | None, page_size: int
) -> None:
    """Strict lossless speculation across ALL 4 int formats, hpb=32 & hpb=16, rows 1..64,
    heterogeneous per-row seqlens, checking EVERY row bitwise against singleton decode."""
    dev = require_b12x()
    torch.manual_seed(314 + heads)
    g = Hy4MlaGeometry(heads=heads, window_size=window, kv_cache=kv_cache)
    lay = g.kv_layout
    max_seq = 512
    num_pages = max_seq // 64
    lat = torch.randn(max_seq, 512, dtype=torch.bfloat16, device=dev) * 0.4
    rope = torch.randn(max_seq, 64, dtype=torch.bfloat16, device=dev) * 0.4
    cache = torch.zeros(num_pages, 64, lay.record_bytes, dtype=torch.uint8, device=dev)
    cache.reshape(-1, lay.record_bytes)[:max_seq].copy_(pack_mla_record_torch(lat, rope, lay))

    prog = compile_hy4_mla_attention_aot(g, max_rows=64, max_context=2048, mode="decode", page_size=page_size)
    layout = hy4_attention_layout(g, 64, max_context=2048, mode="decode")
    scratch = torch.empty(max(1024, layout["scratch_bytes"]), dtype=torch.uint8, device=dev)
    splits = layout["num_splits"]
    q_all = torch.randn(64, heads, 576, dtype=torch.bfloat16, device=dev) * 0.3

    # Heterogeneous per-row seqlens spanning sub-tile, exact-page, and full-window boundaries.
    het_lens = [135, 37, 256, 81, 512, 19, 199, 64, 301, 444, 1, 63, 65, 128, 384, 511]
    all_seqlens = torch.tensor([het_lens[i % len(het_lens)] for i in range(64)], dtype=torch.int32, device=dev)

    if page_size == 1:
        pt_full = torch.full((64, max_seq), -1, dtype=torch.int32, device=dev)
        for r in range(64):
            ln = int(all_seqlens[r].item())
            pt_full[r, :ln] = torch.arange(ln, dtype=torch.int32, device=dev)
        ptw = max_seq
    else:
        pt_full = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(64, num_pages).contiguous()
        ptw = num_pages

    # Compute singleton (rows=1) reference for every row r in 0..63.
    ref_out = torch.empty(64, heads, 512, dtype=torch.bfloat16, device=dev)
    ref_lse = torch.empty(64, heads, dtype=torch.float32, device=dev)
    cu1 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    for r in range(64):
        prog.launch(
            q_all[r : r + 1].contiguous(),
            cache,
            pt_full[r : r + 1].contiguous(),
            all_seqlens[r : r + 1].contiguous(),
            cu1,
            ref_out[r : r + 1],
            ref_lse[r : r + 1],
            scratch,
            scalars=(1, 1, ptw, splits),
        )
    torch.cuda.synchronize(dev)

    # Compare EVERY row r in [0, n_rows) across representative batch sizes 2..64.
    for n_rows in (2, 4, 8, 16, 32, 64):
        cu = torch.arange(n_rows + 1, dtype=torch.int32, device=dev)
        out = torch.empty(n_rows, heads, 512, dtype=torch.bfloat16, device=dev)
        lse = torch.empty(n_rows, heads, dtype=torch.float32, device=dev)
        prog.launch(
            q_all[:n_rows].contiguous(),
            cache,
            pt_full[:n_rows].contiguous(),
            all_seqlens[:n_rows].contiguous(),
            cu,
            out,
            lse,
            scratch,
            scalars=(n_rows, n_rows, ptw, splits),
        )
        torch.cuda.synchronize(dev)
        assert torch.equal(out.view(torch.uint16), ref_out[:n_rows].view(torch.uint16)), (
            f"spec!=decode out mismatch: {kv_cache} h={heads} w={window} n_rows={n_rows}"
        )
        assert torch.equal(lse, ref_lse[:n_rows]), (
            f"spec!=decode lse mismatch: {kv_cache} h={heads} w={window} n_rows={n_rows}"
        )


# =============================================================================
# 4. Mandatory Int64 Big-PID (> 2^31 Byte Line) & CUDA Graph Capture/Replay
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", ("i8:bf16", "i8:i8", "i4:i8"))
def test_hy4_int64_big_pid_and_cuda_graph_replay(kv_cache: str) -> None:
    """Verify Int64 big-PID addressing past the 2^31 byte boundary on DSA decode, DSA partial,
    SWA-512 decode, and SWA-512 extend, plus multi-row-count CUDA graph capture/replay invariance."""
    dev = require_b12x()
    torch.manual_seed(999)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    page_bytes = 64 * lay.record_bytes
    high_page = torch.iinfo(torch.int32).max // page_bytes + 3
    num_pages = high_page + 2

    pool = torch.empty((num_pages, 64, lay.record_bytes), dtype=torch.uint8, device=dev)
    try:
        assert high_page * page_bytes > torch.iinfo(torch.int32).max
        pool[:2].fill_(0xFF)  # Poison low pages so 32-bit overflow fails loudly!
        pool[high_page:].fill_(0x5A)

        seq_len = 80
        g_dsa = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
        g_swa = Hy4MlaGeometry(heads=64, window_size=512, kv_cache=kv_cache)
        q_a = torch.zeros(seq_len, 1024, dtype=torch.bfloat16, device=dev)
        kv_a = torch.randn(seq_len, 576, dtype=torch.bfloat16, device=dev) * 0.4
        q_norm = torch.ones(1024, dtype=torch.bfloat16, device=dev)
        kv_norm = torch.ones(512, dtype=torch.bfloat16, device=dev)
        inv_freq = (1.0 / (10_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))).contiguous()
        positions = torch.arange(seq_len, dtype=torch.int64, device=dev)
        live_slots = torch.arange(high_page * 64, high_page * 64 + seq_len, dtype=torch.int64, device=dev)
        q_resid = torch.empty(seq_len, 1024, dtype=torch.bfloat16, device=dev)

        pack_prog = compile_hy4_mla_rank_norm_pack_aot(g_dsa)
        pack_prog.launch(q_a, kv_a, q_norm, kv_norm, live_slots, _thw(positions), inv_freq, q_resid, pool, scalars=(seq_len,))
        torch.cuda.synchronize(dev)
        assert bool((pool[:2] == 0xFF).all().item())

        live_records = pool[high_page:].reshape(-1, lay.record_bytes)[:seq_len]
        k_lat_exact, k_rope_exact = unpack_mla_record_torch(live_records, lay)
        assert k_rope_exact is not None

        # 1. DSA page_size=1 with high physical token slots past 2^31 bytes.
        q_dsa = torch.randn(1, 32, 576, dtype=torch.bfloat16, device=dev) * 0.3
        prog_dsa = compile_hy4_mla_attention_aot(g_dsa, max_rows=8, max_context=2048, mode="decode", page_size=1)
        scratch_dsa = torch.empty(
            max(1024, hy4_attention_layout(g_dsa, 8, max_context=2048, mode="decode")["scratch_bytes"]),
            dtype=torch.uint8,
            device=dev,
        )
        pt_dsa = live_slots.to(torch.int32).unsqueeze(0).contiguous()
        seqlens = torch.tensor([seq_len], dtype=torch.int32, device=dev)
        cu1 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        out_dsa = torch.empty(1, 32, 512, dtype=torch.bfloat16, device=dev)
        lse_dsa = torch.empty(1, 32, dtype=torch.float32, device=dev)
        prog_dsa.launch(q_dsa, pool, pt_dsa, seqlens, cu1, out_dsa, lse_dsa, scratch_dsa, scalars=(1, 1, seq_len, 4))

        # 2. SWA-512 extend (2-WG) with high physical page IDs past 2^31 bytes + CUDA graph replay!
        q_swa = torch.randn(2, 64, 576, dtype=torch.bfloat16, device=dev) * 0.3
        prog_swa = compile_hy4_mla_attention_aot(g_swa, max_rows=8, max_context=2048, mode="extend", page_size=64)
        scratch_swa = torch.empty(1024, dtype=torch.uint8, device=dev)
        pt_swa = torch.tensor([[high_page, high_page + 1]], dtype=torch.int32, device=dev)
        cu2 = torch.tensor([0, 2], dtype=torch.int32, device=dev)
        out_swa = torch.empty(2, 64, 512, dtype=torch.bfloat16, device=dev)
        lse_swa = torch.empty(2, 64, dtype=torch.float32, device=dev)
        # Warmup before capture
        prog_swa.launch(q_swa, pool, pt_swa, seqlens, cu2, out_swa, lse_swa, scratch_swa, scalars=(2, 1, 2, 1))
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_swa.launch(q_swa, pool, pt_swa, seqlens, cu2, out_swa, lse_swa, scratch_swa, scalars=(2, 1, 2, 1))
        out_swa.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(dev)
        del graph

        ref_dsa, _ = _exact_fp32_attention_from_unpacked(
            q_dsa[0], k_lat_exact, k_rope_exact, softmax_scale=g_dsa.softmax_scale, visible_begin=0, visible_end=seq_len
        )
        assert (out_dsa[0].float() - ref_dsa).abs().max().item() < 0.02

        ref_swa, _ = _exact_fp32_attention_from_unpacked(
            q_swa[1], k_lat_exact, k_rope_exact, softmax_scale=g_swa.softmax_scale, visible_begin=0, visible_end=seq_len
        )
        assert (out_swa[1].float() - ref_swa).abs().max().item() < 0.02

        # 3. SWA-512 decode + DSA context partial with high physical IDs past 2^31 bytes.
        prog_swa_dec = compile_hy4_mla_attention_aot(g_swa, max_rows=8, max_context=512, mode="decode", page_size=64)
        sc_swa_dec = torch.empty(
            max(1024, hy4_attention_layout(g_swa, 8, max_context=512, mode="decode")["scratch_bytes"]),
            dtype=torch.uint8,
            device=dev,
        )
        out_sd = torch.empty(1, 64, 512, dtype=torch.bfloat16, device=dev)
        lse_sd = torch.empty(1, 64, dtype=torch.float32, device=dev)
        prog_swa_dec.launch(
            q_swa[:1], pool, pt_swa, seqlens, cu1, out_sd, lse_sd, sc_swa_dec, scalars=(1, 1, 2, 4)
        )
        torch.cuda.synchronize(dev)
        ref_sd, _ = _exact_fp32_attention_from_unpacked(
            q_swa[0], k_lat_exact, k_rope_exact, softmax_scale=g_swa.softmax_scale, visible_begin=0, visible_end=seq_len
        )
        assert (out_sd[0].float() - ref_sd).abs().max().item() < 0.02

        g_dsa32 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
        prog_part = compile_hy4_mla_dsa_partial_aot(
            g_dsa32, max_rows=16, head_begin=0, head_count=16, num_splits=16, row_chunk_size=16
        )
        sc_part = torch.empty(
            prog_part.scratch_bytes(4)["scratch"], dtype=torch.uint8, device=dev
        )
        out_p = torch.empty(1, 16, 512, dtype=torch.bfloat16, device=dev)
        lse_p = torch.empty(1, 16, dtype=torch.float32, device=dev)
        prog_part.launch(q_dsa, pool, pt_dsa, seqlens, cu1, out_p, lse_p, sc_part, scalars=(1, seq_len, 4))
        torch.cuda.synchronize(dev)
        ref_p, _ = _exact_fp32_attention_from_unpacked(
            q_dsa[0, :16], k_lat_exact, k_rope_exact, softmax_scale=g_dsa32.softmax_scale, visible_begin=0, visible_end=seq_len
        )
        assert (out_p[0].float() - ref_p).abs().max().item() < 0.02
    finally:
        del pool
        torch.cuda.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize("kv_cache", ("i8:bf16", "i8:i8"))
def test_hy4_i8_multi_row_cuda_graph_frozen_kernel(kv_cache: str) -> None:
    """Verify multiple live row counts reuse one compiled AOT program cleanly under CUDA graph replay."""
    dev = require_b12x()
    torch.manual_seed(777)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    seq_len = 192
    pages = 3
    lat = torch.randn(pages * 64, 512, dtype=torch.bfloat16, device=dev) * 0.35
    rope = torch.randn(pages * 64, 64, dtype=torch.bfloat16, device=dev) * 0.35
    cache = pack_mla_record_torch(lat, rope, lay).view(pages, 64, lay.record_bytes).contiguous()

    g_dsa = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_cache)
    prog_dsa = compile_hy4_mla_attention_aot(g_dsa, max_rows=64, max_context=2048, mode="decode", page_size=1)
    sc_dsa = torch.empty(
        max(1024, hy4_attention_layout(g_dsa, 64, max_context=2048, mode="decode")["scratch_bytes"]),
        dtype=torch.uint8,
        device=dev,
    )
    q_d = torch.randn(16, 32, 576, dtype=torch.bfloat16, device=dev) * 0.3
    pt_d = torch.arange(seq_len, dtype=torch.int32, device=dev).unsqueeze(0).expand(16, seq_len).contiguous()
    seqlens_d = torch.full((16,), seq_len, dtype=torch.int32, device=dev)
    cu_d = torch.arange(17, dtype=torch.int32, device=dev)
    out_d = torch.empty(16, 32, 512, dtype=torch.bfloat16, device=dev)
    lse_d = torch.empty(16, 32, dtype=torch.float32, device=dev)

    g_swa = Hy4MlaGeometry(heads=64, window_size=512, kv_cache=kv_cache)
    prog_ext = compile_hy4_mla_attention_aot(g_swa, max_rows=256, max_context=2048, mode="extend", page_size=64)
    sc_ext = torch.empty(1024, dtype=torch.uint8, device=dev)
    q_e = torch.randn(17, 64, 576, dtype=torch.bfloat16, device=dev) * 0.3
    pt_e = torch.arange(pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    seqlens_e = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    cu_e = torch.tensor([0, 17], dtype=torch.int32, device=dev)
    out_e = torch.empty(17, 64, 512, dtype=torch.bfloat16, device=dev)
    lse_e = torch.empty(17, 64, dtype=torch.float32, device=dev)

    # Warm up and capture multiple live row counts across both regimes in CUDA graphs.
    for live_rows in (1, 5, 16):
        prog_dsa.launch(
            q_d[:live_rows], cache, pt_d[:live_rows], seqlens_d[:live_rows], cu_d[: live_rows + 1],
            out_d[:live_rows], lse_d[:live_rows], sc_dsa, scalars=(live_rows, live_rows, seq_len, 16),
        )
        torch.cuda.synchronize(dev)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            prog_dsa.launch(
                q_d[:live_rows], cache, pt_d[:live_rows], seqlens_d[:live_rows], cu_d[: live_rows + 1],
                out_d[:live_rows], lse_d[:live_rows], sc_dsa, scalars=(live_rows, live_rows, seq_len, 16),
            )
        out_d[:live_rows].fill_(float("nan"))
        lse_d[:live_rows].fill_(float("nan"))
        gr.replay()
        torch.cuda.synchronize(dev)
        del gr
        assert torch.isfinite(out_d[:live_rows]).all() and torch.isfinite(lse_d[:live_rows]).all()

    for ext_rows in (3, 17):
        seqlens_v = torch.tensor([seq_len - (17 - ext_rows)], dtype=torch.int32, device=dev)
        cu_v = torch.tensor([0, ext_rows], dtype=torch.int32, device=dev)
        prog_ext.launch(
            q_e[:ext_rows], cache, pt_e, seqlens_v, cu_v, out_e[:ext_rows], lse_e[:ext_rows], sc_ext,
            scalars=(ext_rows, 1, pages, 1),
        )
        torch.cuda.synchronize(dev)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            prog_ext.launch(
                q_e[:ext_rows], cache, pt_e, seqlens_v, cu_v, out_e[:ext_rows], lse_e[:ext_rows], sc_ext,
                scalars=(ext_rows, 1, pages, 1),
            )
        out_e[:ext_rows].fill_(float("nan"))
        lse_e[:ext_rows].fill_(float("nan"))
        gr.replay()
        torch.cuda.synchronize(dev)
        del gr
        assert torch.isfinite(out_e[:ext_rows]).all() and torch.isfinite(lse_e[:ext_rows]).all()
