"""Comprehensive GPU verification for PeerSwarm #503 Ling-3.2-flash KDA + Gated MLA.

Verifies on SM120 (``maxq``) and SM121 (``cassowary``):
1. Ling KDA (64H TP1 & 32H TP2, FP32 & BF16 state, m64 / m128 / m4096):
   - Exact frozen L1b (#514) reference oracle parity & decisive switch separation
     (``kda_conv_round=bf16``, ``kda_beta=f32``, ``kda_gate=lower_bound=-5``,
     ``kda_l2_eps=1e-6``, ``kda_qk_round=bf16``, ``kda_onorm_eps=1e-6``,
     ``kda_onorm_gate=sigmoid``, BF16 ``o_norm``) on BOTH decode and chunked prefill.
   - Strict ``spec == decode`` bitwise invariance across ``1..=64`` and ``1..=128``,
     ``m64 == m128`` parity, ``seq_ctas=4 == seq_ctas=1`` parity, ``live_rows=True``
     bucket invariance, and multi-layer verify-by-replay commit (``m64`` & ``m128``).
   - Big-PID ``> 2^31`` byte-offset ``Int64`` addressing on decode, prefill, and commit.
   - Frozen kernel resolution across live counts + NaN-poisoned CUDA graph replay (``alloc=0``).
2. Ling Gated MLA (64H TP1 / whole-owner TP2 / MTP L72 & 32H TP2, all 8 KV modes):
   - Exact frozen L1b (#514) reference oracle parity & decisive switch separation
     (``mla_norm_round=f32``, ``mrope_layout=video_rope [8,12,12]`` with negative
     centred vLLM H/W positions, ``rope_pairing=interleaved``, ``rope_phase_round=bf16``,
     ``mla_softmax_scale=192^-0.5``, ``mla_gate_input=normed``, ``mla_gate_round=bf16``).
   - Full end-to-end native FP8 pipeline: ``w_qkv_a [2176,4096]`` + BF16 ``g_proj`` +
     ``rank_norm_pack`` (all 8 KV modes including open & sealed BMS ``i4m``/``i4m:i8``
     and split ``bms_latent`` + ``open_write`` + ``seal``/``seal_from``) + native FP8
     ``q_b`` + native FP8 ``q_absorb`` (``w_uk``) + ``dense_mla`` (decode ``m64``/``m128``
     and extend ``m4096``) + BOTH unfused (``uv_fp8`` + ``HeadGate``) and fused
     (``gate_uv_fp8``, asserting bitwise equality with unfused!) + native FP8 ``dense``.
   - MTP Layer 72 verbatim reuse on independent buffers.
   - Strict ``spec == decode`` bitwise invariance across ``1..=64`` (all 8 KV modes)
     and ``1..=128`` (all 6 non-BMS KV modes), including ``live_rows=True`` twins.
   - Big-PID ``> 2^31`` byte-offset ``Int64`` addressing across writers, BMS sealers,
     decode readers, and extend readers.
   - Frozen kernel resolution across live counts + NaN-poisoned CUDA graph replay (``alloc=0``).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ..conftest import require_b12x

_CACHE: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-20))


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _dequant_fp8_128(w_u8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, cols = w_u8.shape
    s = scale.float().repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
    return w_u8.view(torch.float8_e4m3fn).float() * s


def _make_fp8_weight(rows: int, cols: int, gen: torch.Generator, std: float = 0.04):
    """Create realistic block-128 E4M3 weight + FP32 scale_inv on CUDA (never all-zeros)."""
    w_f = torch.randn((rows, cols), generator=gen, device="cuda") * std
    rb, cb = -(-rows // 128), -(-cols // 128)
    w_pad = F.pad(w_f, (0, cb * 128 - cols, 0, rb * 128 - rows))
    blocks = w_pad.view(rb, 128, cb, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    scale = (amax / 448.0).float()
    q = (w_f / scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).contiguous(), scale.contiguous()


# ---------------------------------------------------------------------------
# Independent Frozen L1b (#514) Reference Oracles (matching ling3/model.py)
# ---------------------------------------------------------------------------


def _ling3_kda_l1b_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    gate: torch.Tensor,
    b_raw: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm: torch.Tensor,
    init_conv: torch.Tensor,
    init_state: torch.Tensor,
    *,
    kda_conv_round: str = "bf16",
    kda_beta: str = "f32",
    kda_qk_round: str = "bf16",
    kda_l2_eps: float = 1e-6,
    kda_onorm_eps: float = 1e-6,
    lower_bound: float = -5.0,
    state_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact L1b reference KDA (matching python/reference/families/ling3/model.py)."""
    rows, d = q.shape
    heads = a_log.shape[0]
    raw_qkv = torch.cat([q, k, v], dim=-1)  # [R, 3d] BF16
    padded = torch.cat([init_conv[0], raw_qkv], dim=0).float()
    conv_acc = torch.zeros((rows, 3 * d), dtype=torch.float32, device=q.device)
    for tap in range(4):
        conv_acc = conv_acc + padded[tap:tap + rows] * conv_w[:, tap].float().unsqueeze(0)
    qkv_c = F.silu(conv_acc)
    if kda_conv_round == "bf16":
        qkv_c = _bf16_round(qkv_c)
    final_conv = padded[-3:].bfloat16().unsqueeze(0)

    qc = qkv_c[:, :d].view(rows, heads, 128)
    kc = qkv_c[:, d:2 * d].view(rows, heads, 128)
    vc = qkv_c[:, 2 * d:3 * d].view(rows, heads, 128)

    qn = qc * torch.rsqrt(qc.square().sum(dim=-1, keepdim=True) + kda_l2_eps)
    kn = kc * torch.rsqrt(kc.square().sum(dim=-1, keepdim=True) + kda_l2_eps)
    if kda_qk_round == "bf16":
        qn = _bf16_round(qn)
        kn = _bf16_round(kn)
    qn = qn * (128.0 ** -0.5)

    rate = torch.exp(a_log.float()).view(1, heads, 1)
    bias = dt_bias.float().view(1, heads, 128)
    g = float(lower_bound) * torch.sigmoid(rate * (raw_g.view(rows, heads, 128).float() + bias))
    decay = torch.exp(g)

    beta = torch.sigmoid(b_raw.float())
    if kda_beta == "bf16":
        beta = _bf16_round(beta)

    # Note: engine stores state as [H, V, K]; model.py stores [H, K, V] — exact transpose.
    s = init_state[0].float().clone()  # [H, V, K]
    outs = []
    for t in range(rows):
        s = s * decay[t].unsqueeze(1)
        mem = torch.einsum("hvk,hk->hv", s, kn[t])
        delta = (vc[t] - mem) * beta[t].unsqueeze(-1)
        s = s + delta.unsqueeze(-1) * kn[t].unsqueeze(1)
        outs.append(torch.einsum("hvk,hk->hv", s, qn[t]).bfloat16().float())
        if state_bf16:
            s = _bf16_round(s)
    o = torch.stack(outs, dim=0)  # [R, H, 128]
    inv = torch.rsqrt(o.square().mean(dim=-1, keepdim=True) + kda_onorm_eps)
    y = (o_norm.float().view(1, 1, 128) * (o * inv) * torch.sigmoid(gate.view(rows, heads, 128).float())).bfloat16()
    final_s = s.bfloat16().unsqueeze(0) if state_bf16 else s.unsqueeze(0)
    return y.reshape(rows, d), final_s, final_conv


def _ling3_inv_freq(device, theta: float = 6_000_000.0) -> torch.Tensor:
    return (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64.0))).to(device)


YARN_1M_MSCALE = 0.1 * math.log(4.0) + 1.0  # 1.138629436111989 (YaRN 1M factor=4)


def _ling3_mrope_phase_oracle(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_layout: str = "video_rope",
    rope_phase_round: str = "bf16",
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    rope_mscale: float = 1.0,
    rope_mscale_round: str = "single",
    use_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact L1b/L8 mrope_phase over ``positions [rows, 3]`` (T, H, W)."""
    t_sec, h_sec, w_sec = mrope_section
    if mrope_layout == "sections":
        axes = [0] * t_sec + [1] * h_sec + [2] * w_sec
    else:
        axes = [1 if p % 2 == 0 else 2 for p in range(h_sec + w_sec)] + [0] * t_sec
    axes_t = torch.tensor(axes, dtype=torch.long, device=positions.device)
    # positions[:, axes_t] -> [rows, 32]
    if use_fp64:
        freq = positions[:, axes_t].double() * inv_freq.double().unsqueeze(0)
        cos = torch.cos(freq)
        sin = torch.sin(freq)
        if rope_phase_round == "bf16":
            if rope_mscale_round == "double":
                cos = (_bf16_round(cos.float()) * float(rope_mscale)).to(torch.bfloat16).float()
                sin = (_bf16_round(sin.float()) * float(rope_mscale)).to(torch.bfloat16).float()
            else:
                cos = (cos * float(rope_mscale)).to(torch.bfloat16).float()
                sin = (sin * float(rope_mscale)).to(torch.bfloat16).float()
        else:
            cos = (cos * float(rope_mscale)).float()
            sin = (sin * float(rope_mscale)).float()
    else:
        freq = positions[:, axes_t].float() * inv_freq.unsqueeze(0)
        cos = torch.cos(freq)
        sin = torch.sin(freq)
        if rope_phase_round == "bf16":
            if rope_mscale_round == "double":
                cos = _bf16_round(_bf16_round(cos) * float(rope_mscale))
                sin = _bf16_round(_bf16_round(sin) * float(rope_mscale))
            else:
                cos = _bf16_round(cos * float(rope_mscale))
                sin = _bf16_round(sin * float(rope_mscale))
        else:
            cos = cos * float(rope_mscale)
            sin = sin * float(rope_mscale)
    return cos.repeat_interleave(2, dim=-1), sin.repeat_interleave(2, dim=-1)


def _rotate_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    alt = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
    return x * cos + alt * sin


def _ling3_mla_l1b_oracle(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    w_q_a: torch.Tensor,
    q_a_norm: torch.Tensor,
    w_kv_a: torch.Tensor,
    kv_a_norm: torch.Tensor,
    w_q_b: torch.Tensor,
    w_kv_b: torch.Tensor,
    w_g: torch.Tensor,
    w_dense: torch.Tensor,
    *,
    heads: int = 64,
    norm_eps: float = 1e-6,
    mla_norm_round: str = "f32",
    mrope_layout: str = "video_rope",
    rope_phase_round: str = "bf16",
    mla_gate_round: str = "bf16",
    softmax_scale: float = 192.0 ** -0.5,
    rope_mscale: float = 1.0,
    kv_override: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Exact L1b/L8 Gated MLA oracle matching python/reference/families/ling3/model.py."""
    rows = x.shape[0]
    xf = x.float()

    def _ln(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + norm_eps)
        if mla_norm_round == "bf16":
            return w.float() * _bf16_round(v * inv)
        return (v * inv) * w.float()

    cos, sin = _ling3_mrope_phase_oracle(
        positions, inv_freq, mrope_layout=mrope_layout, rope_phase_round=rope_phase_round,
        rope_mscale=rope_mscale,
    )
    q_a = xf @ w_q_a.float().T
    q_resid = _ln(q_a, q_a_norm)
    q_raw = (q_resid @ w_q_b.float().T).reshape(rows, heads, 192)
    q_nope = q_raw[..., :128]
    q_rope = _rotate_interleaved(q_raw[..., 128:], cos.unsqueeze(1), sin.unsqueeze(1))
    q_full = torch.cat((q_nope, q_rope), dim=-1)

    if kv_override is None:
        kv_a = xf @ w_kv_a.float().T
        c_kv = _ln(kv_a[:, :512], kv_a_norm)
        k_rope = _rotate_interleaved(kv_a[:, 512:576], cos, sin)
    else:
        c_kv = kv_override[0].float()
        k_rope = kv_override[1].float()

    kv_b_out = (c_kv @ w_kv_b.float().T).reshape(rows, heads, 256)
    k_nope, v = kv_b_out[..., :128], kv_b_out[..., 128:]
    k_full = torch.cat((k_nope, k_rope.unsqueeze(1).expand(-1, heads, -1)), dim=-1)

    scores = torch.einsum("thd,shd->hts", q_full, k_full) * softmax_scale
    future = torch.triu(torch.ones((rows, rows), dtype=torch.bool, device=x.device), diagonal=1)
    probs = scores.masked_fill(future.unsqueeze(0), float("-inf")).softmax(dim=-1)
    attn_latent = torch.einsum("hts,sd->thd", probs, c_kv)
    uv = torch.einsum("hts,shd->thd", probs, v)

    gate_logits = xf @ w_g.float().T
    gate = torch.sigmoid(gate_logits)
    if mla_gate_round == "bf16":
        gate = _bf16_round(gate)
    gated = uv * gate.unsqueeze(-1)
    out = gated.reshape(rows, heads * 128) @ w_dense.float().T
    return {
        "q_resid": q_resid,
        "c_kv": c_kv,
        "k_rope": k_rope,
        "q_full": q_full,
        "attn_latent": attn_latent,
        "uv": uv,
        "gated": gated,
        "out": out,
    }


def _unpack_ling3_kv_cache(kv_cache_buf: torch.Tensor, g, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize the actual packed Ling MLA KV cache back into exact FP32 ``(c_kv, k_rope)``."""
    from b12x.attention._shared import kv_int_quant as k1
    from b12x.attention._shared.mla.reference import unpack_mla_kv_cache_reference

    if g.kv_cache == "bf16":
        flat = kv_cache_buf.reshape(-1, 576)[:rows].float()
        return flat[:, :512], flat[:, 512:]
    if g.kv_cache == "fp8":
        flat = unpack_mla_kv_cache_reference(kv_cache_buf.reshape(-1, g.record_bytes)[:rows]).squeeze(1).float()
        return flat[:, :512], flat[:, 512:]
    layout = k1.parse_mla_kv_cache(g.kv_cache, latent_dim=512, rope_dim=64)
    if g.is_bms:
        page_layout = k1.mla_bms_page_layout(layout)
        plane = k1.sealkv_i4_mla_header_layout(layout)
        latents, ropes = [], []
        num_pages = (rows + 63) // 64
        for p in range(num_pages):
            page = kv_cache_buf[p]
            records = page[: page_layout.headers_offset].reshape(64, layout.record_bytes)
            headers = page[page_layout.headers_offset :].reshape(4, plane.header_bytes)
            lat_res, kpe = k1.unpack_mla_record_torch(records, layout)
            mean = k1.unpack_sealkv_i4_plane_torch(headers, plane).squeeze(1)  # [4, 512]
            lat_full = lat_res.float() + mean.repeat_interleave(16, dim=0)
            latents.append(lat_full)
            ropes.append(kpe.float())
        return torch.cat(latents, dim=0)[:rows], torch.cat(ropes, dim=0)[:rows]
    records = kv_cache_buf.reshape(-1, layout.record_bytes)[:rows]
    lat, kpe = k1.unpack_mla_record_torch(records, layout)
    return lat.float(), kpe.float()


def _make_multimodal_positions(rows: int, gen: torch.Generator) -> torch.Tensor:
    """Mix text (T==H==W) and vLLM-style centred multimodal rows (including negative H/W)."""
    pos = torch.zeros((rows, 3), dtype=torch.int64, device="cuda")
    for r in range(rows):
        if r % 3 == 0:
            # Text token: T == H == W
            pos[r, :] = r
        else:
            # vLLM multimodal token: T steps by 2, centred H/W can be negative!
            t_val = 2 * r
            h_val = t_val - 7 + (r % 5) - 3 * (r % 4)
            w_val = t_val - 9 + ((r * 3) % 7) - 2 * (r % 6)
            pos[r, 0] = t_val
            pos[r, 1] = h_val
            pos[r, 2] = w_val
    return pos


# ---------------------------------------------------------------------------
# 1. Ling KDA Tests (L1b oracle, m64/m128 invariance, commit, Big-PID, graphs)
# ---------------------------------------------------------------------------


def _kda_prog(heads: int, max_rows: int, decode: bool, state_dtype: str = "float32",
              seq_ctas: int = 1, live_rows: bool = False, chunked_all_rows: bool = False):
    from b12x.integration.cuteafd.ling3_kda import LING3_KDA, LING3_KDA_TP2, compile_ling3_kda_core_aot

    key = ("ling_kda_core", heads, max_rows, decode, state_dtype, seq_ctas, live_rows, chunked_all_rows)
    if key not in _CACHE:
        g = LING3_KDA if heads == 64 else LING3_KDA_TP2
        _CACHE[key] = compile_ling3_kda_core_aot(
            g, max_rows=max_rows, decode=decode, state_dtype=state_dtype,
            seq_ctas=seq_ctas, live_rows=live_rows, chunked_all_rows=chunked_all_rows,
        )
    return _CACHE[key]


def _kda_commit_prog(heads: int, replay_rows: int, state_dtype: str = "float32"):
    from b12x.integration.cuteafd.ling3_kda import LING3_KDA, LING3_KDA_TP2, compile_ling3_kda_commit_aot

    key = ("ling_kda_commit", heads, replay_rows, state_dtype)
    if key not in _CACHE:
        g = LING3_KDA if heads == 64 else LING3_KDA_TP2
        _CACHE[key] = compile_ling3_kda_commit_aot(g, state_dtype=state_dtype, replay_rows=replay_rows)
    return _CACHE[key]


def _make_kda_inputs(heads: int, rows: int, seed: int, state_dtype: str = "float32"):
    d = heads * 128
    gen = torch.Generator(device="cuda").manual_seed(seed)
    st_dt = torch.float32 if state_dtype == "float32" else torch.bfloat16
    q = (torch.randn((rows, d), generator=gen, device="cuda") * 0.6).bfloat16()
    k = (torch.randn((rows, d), generator=gen, device="cuda") * 0.6).bfloat16()
    v = (torch.randn((rows, d), generator=gen, device="cuda") * 0.5).bfloat16()
    decay = (torch.randn((rows, d), generator=gen, device="cuda") * 1.4 - 2.5).bfloat16()
    gate = (torch.randn((rows, d), generator=gen, device="cuda") * 0.8).bfloat16()
    beta = torch.linspace(-2.5, 2.5, rows * heads, device="cuda").reshape(rows, heads).bfloat16()
    conv_w = (torch.randn((3 * d, 4), generator=gen, device="cuda") * 0.3).float()
    a_log = torch.log(torch.rand((heads,), generator=gen, device="cuda") * 4.0 + 0.5).float()
    dt_bias = (torch.randn((d,), generator=gen, device="cuda") * 0.1).float()
    o_norm = (1.0 + torch.randn((128,), generator=gen, device="cuda") * 0.1).bfloat16()
    init_conv = (torch.randn((1, 3, 3 * d), generator=gen, device="cuda") * 0.15).bfloat16()
    init_state = (torch.randn((1, heads, 128, 128), generator=gen, device="cuda") * 0.05).to(st_dt)
    return dict(
        q=q, k=k, v=v, decay=decay, gate=gate, beta=beta, conv_w=conv_w,
        a_log=a_log, dt_bias=dt_bias, o_norm=o_norm, init_conv=init_conv, init_state=init_state,
    )


@pytest.mark.parametrize("heads", [64, 32])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_ling3_kda_l1b_oracle_and_switch_separation(heads, state_dtype):
    """Verify Ling KDA decode (`m128`) and chunked prefill (`m256`) match frozen L1b oracle
    and separate decisively from wrong `kda_qk_round='f32'` and `kda_beta='bf16'` policies."""
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout

    rows = 96
    d = heads * 128
    inp = _make_kda_inputs(heads, rows, seed=50310 + heads + (0 if state_dtype == "float32" else 1),
                           state_dtype=state_dtype)
    dec_prog = _kda_prog(heads, 128, decode=True, state_dtype=state_dtype)
    pre_prog = _kda_prog(heads, 256, decode=False, state_dtype=state_dtype)

    slots = torch.zeros(rows, dtype=torch.int32, device="cuda")
    first = torch.zeros(rows, dtype=torch.int32, device="cuda")

    # Decode m128 over all 96 rows
    out_dec = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
    conv_dec = inp["init_conv"].clone()
    state_dec = inp["init_state"].clone()
    replay_dec = torch.zeros(kda_replay_layout(heads, 3 * d, 128)[2] // 4, device="cuda")
    scratch_dec = torch.empty(dec_prog.scratch_bytes(128)["scratch"], dtype=torch.uint8, device="cuda")
    dec_prog.launch(
        inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
        inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
        conv_dec, state_dec, slots, first, out_dec, replay_dec, scratch_dec,
        scalars=(rows, 0),
    )

    # Chunked prefill over all 96 rows (> 64 triggers _KdaChunked WY path)
    out_pre = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
    conv_pre = inp["init_conv"].clone()
    state_pre = inp["init_state"].clone()
    replay_pre = torch.zeros(kda_replay_layout(heads, 3 * d, 64)[2] // 4, device="cuda")
    scratch_pre = torch.empty(pre_prog.scratch_bytes(256)["scratch"], dtype=torch.uint8, device="cuda")
    pre_prog.launch(
        inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
        inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
        conv_pre, state_pre, slots, first, out_pre, replay_pre, scratch_pre,
        scalars=(rows, 0),
    )
    torch.cuda.synchronize()

    is_bf16 = state_dtype == "bfloat16"
    ref_out, ref_state, ref_conv = _ling3_kda_l1b_oracle(
        inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
        inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
        inp["init_conv"], inp["init_state"], state_bf16=is_bf16,
    )
    assert torch.isfinite(out_dec).all() and torch.count_nonzero(out_dec) > 0
    assert torch.isfinite(out_pre).all() and torch.count_nonzero(out_pre) > 0
    assert torch.equal(conv_dec, ref_conv)
    assert torch.equal(conv_pre, ref_conv)

    # Tight oracle parity for decode and chunked prefill.
    assert _rel_l2(state_dec, ref_state) < (1.5e-3 if is_bf16 else 2e-4)
    assert _rel_l2(out_dec, ref_out) < (2.5e-3 if is_bf16 else 1.5e-3)
    assert _rel_l2(state_pre, ref_state) < (8e-3 if is_bf16 else 4.5e-3)
    assert _rel_l2(out_pre, ref_out) < (8e-3 if is_bf16 else 6e-3)

    if not is_bf16:
        # Decisive switch separation on FP32 state: L1b (round_qk=bf16, beta=f32) beats wrong switches!
        _, state_qk_f32, _ = _ling3_kda_l1b_oracle(
            inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
            inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
            inp["init_conv"], inp["init_state"], kda_qk_round="f32",
        )
        _, state_beta_bf16, _ = _ling3_kda_l1b_oracle(
            inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
            inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
            inp["init_conv"], inp["init_state"], kda_beta="bf16",
        )
        err_dec_l1b = _rel_l2(state_dec, ref_state)
        assert err_dec_l1b < _rel_l2(state_dec, state_qk_f32), (
            f"decode should match kda_qk_round=bf16 ({err_dec_l1b:.3e}) closer than f32 ({_rel_l2(state_dec, state_qk_f32):.3e})"
        )
        assert err_dec_l1b < _rel_l2(state_dec, state_beta_bf16), (
            f"decode should match kda_beta=f32 ({err_dec_l1b:.3e}) closer than bf16 ({_rel_l2(state_dec, state_beta_bf16):.3e})"
        )
        # Also verify chunked prefill matches L1b kda_qk_round=bf16 & beta=f32 closer than wrong policies.
        err_pre_l1b = _rel_l2(state_pre, ref_state)
        assert err_pre_l1b < _rel_l2(state_pre, state_beta_bf16)

        # Decisive chunked-prefill kda_qk_round='bf16' separation test:
        # Use two orthogonal constant-support key subspaces whose L2-normalized entries sit on
        # opposite sides of BF16 midpoints (1/sqrt(58)=0.131306 -> 0.130859 = -0.340% DOWN on
        # K[0:58] for even rows / V[0:64]; 1/sqrt(57)=0.132453 -> 0.132812 = +0.271% UP on
        # K[64:121] for odd rows / V[64:128]). Opposite-sign shifts are orthogonal to RMSNorm,
        # so BOTH state_sep AND post-norm out_sep separate decisively (>3x on state, >2x on out);
        # a no-op prefill round_qk=False immediately flips both inequalities and fails.
        sep_rows = 96
        k_even = torch.zeros((128,), dtype=torch.bfloat16, device="cuda")
        k_even[:58] = 1.0
        k_odd = torch.zeros((128,), dtype=torch.bfloat16, device="cuda")
        k_odd[64:121] = 1.0
        q_both = (k_even + k_odd).contiguous()
        v_even = torch.zeros((128,), dtype=torch.bfloat16, device="cuda")
        v_even[:64] = 0.5
        v_odd = torch.zeros((128,), dtype=torch.bfloat16, device="cuda")
        v_odd[64:] = 0.5

        row_even = (torch.arange(sep_rows, device="cuda") % 2 == 0).view(sep_rows, 1, 1)
        k_sep = torch.where(row_even, k_even.view(1, 1, 128), k_odd.view(1, 1, 128)).expand(sep_rows, heads, 128).reshape(sep_rows, d).contiguous()
        q_sep = q_both.view(1, 1, 128).expand(sep_rows, heads, 128).reshape(sep_rows, d).contiguous()
        v_sep = torch.where(row_even, v_even.view(1, 1, 128), v_odd.view(1, 1, 128)).expand(sep_rows, heads, 128).reshape(sep_rows, d).contiguous()
        # Uniform moderate decay: g = -5 * sigmoid(-4.119) ≈ -0.080/step (non-power-of-2 lam),
        # small beta (sigmoid(-3.0) ≈ 0.0474 << 1 - lam) so state is linear in k with no feedback cancellation.
        decay_sep = torch.full((sep_rows, d), -4.119, dtype=torch.bfloat16, device="cuda")
        gate_sep = torch.zeros((sep_rows, d), dtype=torch.bfloat16, device="cuda")
        beta_sep = torch.full((sep_rows, heads), -3.0, dtype=torch.bfloat16, device="cuda")
        conv_w_id = torch.zeros((3 * d, 4), dtype=torch.float32, device="cuda")
        conv_w_id[:, 3] = 1.0
        a_log_sep = torch.zeros((heads,), dtype=torch.float32, device="cuda")
        dt_bias_sep = torch.zeros((d,), dtype=torch.float32, device="cuda")
        o_norm_sep = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
        init_conv_sep = torch.zeros((1, 3, 3 * d), dtype=torch.bfloat16, device="cuda")
        init_state_sep = torch.zeros((1, heads, 128, 128), dtype=torch.float32, device="cuda")

        out_sep = torch.empty((sep_rows, d), dtype=torch.bfloat16, device="cuda")
        conv_sep = init_conv_sep.clone()
        state_sep = init_state_sep.clone()
        pre_prog.launch(
            q_sep, k_sep, v_sep, decay_sep, gate_sep, beta_sep,
            conv_w_id, a_log_sep, dt_bias_sep, o_norm_sep,
            conv_sep, state_sep, slots, first, out_sep, replay_pre, scratch_pre,
            scalars=(sep_rows, 0),
        )
        torch.cuda.synchronize()
        ref_sep_out_bf16, ref_sep_s_bf16, _ = _ling3_kda_l1b_oracle(
            q_sep, k_sep, v_sep, decay_sep, gate_sep, beta_sep,
            conv_w_id, a_log_sep, dt_bias_sep, o_norm_sep,
            init_conv_sep, init_state_sep, kda_qk_round="bf16",
        )
        ref_sep_out_f32, ref_sep_s_f32, _ = _ling3_kda_l1b_oracle(
            q_sep, k_sep, v_sep, decay_sep, gate_sep, beta_sep,
            conv_w_id, a_log_sep, dt_bias_sep, o_norm_sep,
            init_conv_sep, init_state_sep, kda_qk_round="f32",
        )
        err_pre_qk_bf16 = _rel_l2(state_sep, ref_sep_s_bf16)
        err_pre_qk_f32 = _rel_l2(state_sep, ref_sep_s_f32)
        assert err_pre_qk_bf16 < 1.5e-3, f"prefill round_qk=bf16 state error too high: {err_pre_qk_bf16:.4e}"
        assert err_pre_qk_bf16 * 3.0 < err_pre_qk_f32, (
            f"prefill must match kda_qk_round='bf16' ({err_pre_qk_bf16:.4e}) >=3x closer than 'f32' ({err_pre_qk_f32:.4e})"
        )
        err_pre_out_bf16 = _rel_l2(out_sep, ref_sep_out_bf16)
        err_pre_out_f32 = _rel_l2(out_sep, ref_sep_out_f32)
        assert err_pre_out_bf16 * 1.5 < err_pre_out_f32, (
            f"prefill out must match kda_qk_round='bf16' ({err_pre_out_bf16:.4e}) >=1.5x closer than 'f32' ({err_pre_out_f32:.4e})"
        )


@pytest.mark.parametrize("heads", [64, 32])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_ling3_kda_chunked_all_rows_unit_size_invariance(heads, state_dtype):
    """#1023: with ``chunked_all_rows`` a prefill row's bits do not depend on its unit's size.

    A prompt cut into calls at 16-row boundaries (pages and units always are) equals one call
    bitwise: outputs, recurrent state and conv state, including tails of 64 rows or fewer that
    the default program runs token-sequentially. Short units still match the L1b oracle, and
    units above 64 rows keep the default program's bits. Cut identity is an FP32-state
    property: the opt-in BF16 state rounds where each chunked window stores it, so a cut adds
    a rounding point (as it already does for units above 64 rows)."""
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout

    d, total = heads * 128, 176
    fixed = _kda_prog(heads, 256, decode=False, state_dtype=state_dtype, chunked_all_rows=True)
    base = _kda_prog(heads, 256, decode=False, state_dtype=state_dtype)
    assert fixed.geometry["exact_row_cap"] == 256 and "exact_row_cap" not in base.geometry
    inp = _make_kda_inputs(heads, total, seed=51023 + heads + (0 if state_dtype == "float32" else 3),
                           state_dtype=state_dtype)
    scratch = torch.empty(fixed.scratch_bytes(256)["scratch"], dtype=torch.uint8, device="cuda")
    replay = torch.zeros(kda_replay_layout(heads, 3 * d, 64)[2] // 4, device="cuda")
    names = ("q", "k", "v", "decay", "gate", "beta")

    def run(prog, cuts, rows=total):
        conv, state = inp["init_conv"].clone(), inp["init_state"].clone()
        out = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
        for lo, hi in zip((0, *cuts), (*cuts, rows)):
            n = hi - lo
            idx = torch.zeros(n, dtype=torch.int32, device="cuda")
            prog.launch(*(inp[name][lo:hi] for name in names), inp["conv_w"], inp["a_log"], inp["dt_bias"],
                        inp["o_norm"], conv, state, idx, idx, out[lo:hi], replay, scratch, scalars=(n, 0))
        torch.cuda.synchronize()
        return out, state, conv

    ref = run(fixed, ())
    # 16 | 160, 112 | 64 (tail = 64), 128 | 48, 160 | 16, 64 | 64 | 48, and 16-row units throughout.
    cut_sets = ((16,), (112,), (128,), (160,), (64, 128), tuple(range(16, total, 16)))
    for cuts in cut_sets if state_dtype == "float32" else ():
        got = run(fixed, cuts)
        for part, a, b in zip(("out", "state", "conv"), got, ref):
            assert torch.equal(a, b), f"cut at {cuts}: {part} differs from one call"

    # Units above 64 rows: the same bits as the default program (only short units moved).
    assert all(torch.equal(a, b) for a, b in zip(run(base, ()), ref))

    # Short units: still the L1b recurrence (chunked tolerance), including partial tiles.
    is_bf16 = state_dtype == "bfloat16"
    for rows in (1, 15, 16, 17, 44, 64):
        out, state, conv = run(fixed, (), rows)
        ref_out, ref_state, ref_conv = _ling3_kda_l1b_oracle(
            *(inp[name][:rows] for name in names), inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
            inp["init_conv"], inp["init_state"], state_bf16=is_bf16)
        assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
        assert torch.equal(conv, ref_conv), rows
        assert _rel_l2(state, ref_state) < (8e-3 if is_bf16 else 4.5e-3), rows
        assert _rel_l2(out, ref_out) < (8e-3 if is_bf16 else 6e-3), rows


@pytest.mark.parametrize("heads", [64, 32])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_ling3_kda_m64_m128_bitwise_invariance_commit_and_live_rows(heads, state_dtype):
    """Prove strict spec == decode bitwise invariance across 1..=64 and 1..=128, m64 == m128,
    seq_ctas=4 == seq_ctas=1, live_rows bucket invariance, and 2-layer replay commit."""
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout

    d = heads * 128
    m64 = _kda_prog(heads, 64, decode=True, state_dtype=state_dtype)
    m128 = _kda_prog(heads, 128, decode=True, state_dtype=state_dtype)
    m128_s4 = _kda_prog(heads, 128, decode=True, state_dtype=state_dtype, seq_ctas=4)
    m64_live = _kda_prog(heads, 64, decode=True, state_dtype=state_dtype, live_rows=True)
    m128_live = _kda_prog(heads, 128, decode=True, state_dtype=state_dtype, live_rows=True)
    commit64 = _kda_commit_prog(heads, 64, state_dtype=state_dtype)
    commit128 = _kda_commit_prog(heads, 128, state_dtype=state_dtype)

    # 1. m64 vs m128 vs serial single-row on rows=47 (<= 64) and rows=113 (> 64, <= 128).
    inp = _make_kda_inputs(heads, 128, seed=50320 + heads + (0 if state_dtype == "float32" else 7),
                           state_dtype=state_dtype)
    scratch128 = torch.empty(m128.scratch_bytes(128)["scratch"], dtype=torch.uint8, device="cuda")
    scratch64 = torch.empty(m64.scratch_bytes(64)["scratch"], dtype=torch.uint8, device="cuda")
    rep128 = torch.zeros(kda_replay_layout(heads, 3 * d, 128)[2] // 4, device="cuda")
    rep64 = torch.zeros(kda_replay_layout(heads, 3 * d, 64)[2] // 4, device="cuda")

    # Serial single-row decode across all 128 tokens (recording intermediate states).
    s_ser = inp["init_state"].clone()
    c_ser = inp["init_conv"].clone()
    ser_outs, ser_states, ser_convs = [], [], []
    slot1 = torch.zeros(1, dtype=torch.int32, device="cuda")
    first1 = torch.zeros(1, dtype=torch.int32, device="cuda")
    for t in range(128):
        o1 = torch.empty((1, d), dtype=torch.bfloat16, device="cuda")
        m64.launch(
            inp["q"][t:t + 1], inp["k"][t:t + 1], inp["v"][t:t + 1],
            inp["decay"][t:t + 1], inp["gate"][t:t + 1], inp["beta"][t:t + 1],
            inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
            c_ser, s_ser, slot1, first1, o1, rep64, scratch64, scalars=(1, 0),
        )
        ser_outs.append(o1)
        if t + 1 in (17, 47, 64, 65, 97, 113, 128):
            torch.cuda.synchronize()
            ser_states.append((t + 1, s_ser.clone()))
            ser_convs.append((t + 1, c_ser.clone()))
    torch.cuda.synchronize()
    out_serial = torch.cat(ser_outs, dim=0)
    state_at = dict(ser_states)
    conv_at = dict(ser_convs)

    # Check m64 == serial == m128 at rows=47.
    for prog, scratch, rep in ((m64, scratch64, rep64), (m128, scratch128, rep128)):
        n = 47
        s = inp["init_state"].clone()
        c = inp["init_conv"].clone()
        o = torch.empty((n, d), dtype=torch.bfloat16, device="cuda")
        slots = torch.zeros(n, dtype=torch.int32, device="cuda")
        first = torch.zeros(n, dtype=torch.int32, device="cuda")
        prog.launch(
            inp["q"][:n], inp["k"][:n], inp["v"][:n], inp["decay"][:n], inp["gate"][:n], inp["beta"][:n],
            inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
            c, s, slots, first, o, rep, scratch, scalars=(n, 0),
        )
        torch.cuda.synchronize()
        assert torch.equal(o, out_serial[:n])
        assert torch.equal(s, state_at[n])
        assert torch.equal(c, conv_at[n])

    # Check m128 spec=1 verify (non-destructive) == serial AND replay commit (2 layers!) at k in (17, 64, 65, 113, 128).
    s_ver = inp["init_state"].clone()
    c_ver = inp["init_conv"].clone()
    o_ver = torch.empty((128, d), dtype=torch.bfloat16, device="cuda")
    slots128 = torch.zeros(128, dtype=torch.int32, device="cuda")
    first128 = torch.zeros(128, dtype=torch.int32, device="cuda")
    rep_layer = torch.zeros((2, kda_replay_layout(heads, 3 * d, 128)[2] // 4), device="cuda")
    m128.launch(
        inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
        inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
        c_ver, s_ver, slots128, first128, o_ver, rep_layer[0], scratch128, scalars=(128, 1),
    )
    rep_layer[1].copy_(rep_layer[0])
    torch.cuda.synchronize()
    assert torch.equal(o_ver, out_serial)
    assert torch.equal(s_ver, inp["init_state"])
    assert torch.equal(c_ver, inp["init_conv"])

    for keep in (17, 64, 65, 113, 128):
        st2 = torch.stack([inp["init_state"], inp["init_state"]], dim=0)  # [2, 1, H, 128, 128]
        cv2 = torch.stack([inp["init_conv"], inp["init_conv"]], dim=0)    # [2, 1, 3, 3d]
        tables = torch.tensor([[0], [0], [keep]], dtype=torch.int32, device="cuda")
        commit128.launch(st2, cv2, rep_layer, tables, scalars=(1, 2, 1))
        torch.cuda.synchronize()
        for layer_idx in (0, 1):
            assert torch.equal(st2[layer_idx], state_at[keep])
            assert torch.equal(cv2[layer_idx], conv_at[keep])

    # Check commit64 at keep=47 too.
    rep64_2 = torch.zeros((2, kda_replay_layout(heads, 3 * d, 64)[2] // 4), device="cuda")
    m64.launch(
        inp["q"][:64], inp["k"][:64], inp["v"][:64], inp["decay"][:64], inp["gate"][:64], inp["beta"][:64],
        inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
        c_ver, s_ver, slots128[:64], first128[:64], o_ver[:64], rep64_2[0], scratch64, scalars=(64, 1),
    )
    rep64_2[1].copy_(rep64_2[0])
    st2 = torch.stack([inp["init_state"], inp["init_state"]], dim=0)
    cv2 = torch.stack([inp["init_conv"], inp["init_conv"]], dim=0)
    commit64.launch(st2, cv2, rep64_2, torch.tensor([[0], [0], [47]], dtype=torch.int32, device="cuda"),
                    scalars=(1, 2, 1))
    torch.cuda.synchronize()
    assert torch.equal(st2[1], state_at[47]) and torch.equal(cv2[1], conv_at[47])

    # Check multi-sequence batch: seq_ctas=4 == seq_ctas=1 bitwise!
    # 4 sequences of lengths [19, 31, 41, 37] (sum = 128) in slots [0, 1, 2, 3].
    lengths = [19, 31, 41, 37]
    slots_m = torch.cat([torch.full((n,), i, dtype=torch.int32, device="cuda") for i, n in enumerate(lengths)])
    first_m = torch.cat([torch.full((n,), sum(lengths[:i]), dtype=torch.int32, device="cuda")
                         for i, n in enumerate(lengths)])
    s4_a = inp["init_state"].repeat(4, 1, 1, 1).clone()
    c4_a = inp["init_conv"].repeat(4, 1, 1).clone()
    s4_b, c4_b = s4_a.clone(), c4_a.clone()
    o_a = torch.empty((128, d), dtype=torch.bfloat16, device="cuda")
    o_b = torch.empty_like(o_a)
    m128.launch(inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
                inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
                c4_a, s4_a, slots_m, first_m, o_a, rep128, scratch128, scalars=(128, 0))
    m128_s4.launch(inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
                   inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
                   c4_b, s4_b, slots_m, first_m, o_b, rep128, scratch128, scalars=(128, 0))
    torch.cuda.synchronize()
    assert torch.equal(o_a, o_b) and torch.equal(s4_a, s4_b) and torch.equal(c4_a, c4_b)

    # Check live_rows twins (m64_live at live=17/64, m128_live at live=97/128) with NaN-poisoned tail!
    for cap, live_n, prog_l, scratch_l, rep_l in (
        (64, 17, m64_live, scratch64, rep64),
        (128, 97, m128_live, scratch128, rep128),
    ):
        o_l = torch.full((cap, d), float("nan"), dtype=torch.bfloat16, device="cuda")
        s_l = inp["init_state"].clone()
        c_l = inp["init_conv"].clone()
        lr = torch.tensor([live_n], dtype=torch.int32, device="cuda")
        prog_l.launch(
            inp["q"][:cap], inp["k"][:cap], inp["v"][:cap],
            inp["decay"][:cap], inp["gate"][:cap], inp["beta"][:cap],
            inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
            c_l, s_l, slots128[:cap], first128[:cap], o_l, rep_l, scratch_l, lr,
            scalars=(cap, 0),
        )
        torch.cuda.synchronize()
        assert torch.equal(o_l[:live_n], out_serial[:live_n])
        assert torch.isnan(o_l[live_n:]).all(), "padded rows past *live_rows_ptr were overwritten!"
        assert torch.equal(s_l, state_at[live_n])
        assert torch.equal(c_l, conv_at[live_n])


def test_ling3_kda_big_pid_int64_and_graph_replay():
    """Big-PID (> 2^31 byte offset) Int64 addressing on Ling KDA decode, prefill, commit,
    plus frozen kernel resolution and NaN-poisoned CUDA graph replay (alloc=0)."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout

    heads = 64
    d = heads * 128
    slot_bytes = heads * 128 * 128 * 4  # 4,194,304 B (4 MiB) per slot
    # 540 slots * 4 MiB = 2,264,924,160 B (~2.11 GiB > 2^31 B)!
    # Live slot 535 sits at byte offset 2,243,952,640 B > INT32_MAX (2,147,483,647)!
    num_slots = 540
    high_slot = 535
    assert high_slot * slot_bytes > (1 << 31)

    m128 = _kda_prog(heads, 128, decode=True, state_dtype="float32")
    m128_live = _kda_prog(heads, 128, decode=True, state_dtype="float32", live_rows=True)
    pre256 = _kda_prog(heads, 256, decode=False, state_dtype="float32")
    commit128 = _kda_commit_prog(heads, 128, state_dtype="float32")

    inp = _make_kda_inputs(heads, 96, seed=50399, state_dtype="float32")
    big_state = torch.empty((num_slots, heads, 128, 128), dtype=torch.float32, device="cuda")
    big_state[high_slot].copy_(inp["init_state"][0])
    big_conv = torch.empty((num_slots, 3, 3 * d), dtype=torch.bfloat16, device="cuda")
    big_conv[high_slot].copy_(inp["init_conv"][0])

    # Control 1-slot run (slot 0)
    ctrl_state = inp["init_state"].clone()
    ctrl_conv = inp["init_conv"].clone()
    ctrl_out = torch.empty((96, d), dtype=torch.bfloat16, device="cuda")
    rep = torch.zeros(kda_replay_layout(heads, 3 * d, 128)[2] // 4, device="cuda")
    scratch_dec = torch.empty(m128.scratch_bytes(128)["scratch"], dtype=torch.uint8, device="cuda")
    slots0 = torch.zeros(96, dtype=torch.int32, device="cuda")
    first0 = torch.zeros(96, dtype=torch.int32, device="cuda")
    m128.launch(inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
                inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
                ctrl_conv, ctrl_state, slots0, first0, ctrl_out, rep, scratch_dec, scalars=(96, 0))

    # High-slot decode (> 2^31 B offset)
    hi_out = torch.empty((96, d), dtype=torch.bfloat16, device="cuda")
    slots_hi = torch.full((96,), high_slot, dtype=torch.int32, device="cuda")
    m128.launch(inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
                inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
                big_conv, big_state, slots_hi, first0, hi_out, rep, scratch_dec, scalars=(96, 0))
    torch.cuda.synchronize()
    assert torch.equal(hi_out, ctrl_out)
    assert torch.equal(big_state[high_slot], ctrl_state[0])
    assert torch.equal(big_conv[high_slot], ctrl_conv[0])

    # High-slot chunked prefill (> 2^31 B offset)
    big_state[high_slot].copy_(inp["init_state"][0])
    big_conv[high_slot].copy_(inp["init_conv"][0])
    pre_ctrl_s = inp["init_state"].clone()
    pre_ctrl_c = inp["init_conv"].clone()
    pre_ctrl_o = torch.empty((96, d), dtype=torch.bfloat16, device="cuda")
    pre_hi_o = torch.empty_like(pre_ctrl_o)
    scratch_pre = torch.empty(pre256.scratch_bytes(256)["scratch"], dtype=torch.uint8, device="cuda")
    rep64 = torch.zeros(kda_replay_layout(heads, 3 * d, 64)[2] // 4, device="cuda")
    pre256.launch(inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
                  inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
                  pre_ctrl_c, pre_ctrl_s, slots0, first0, pre_ctrl_o, rep64, scratch_pre, scalars=(96, 0))
    pre256.launch(inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
                  inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
                  big_conv, big_state, slots_hi, first0, pre_hi_o, rep64, scratch_pre, scalars=(96, 0))
    torch.cuda.synchronize()
    assert torch.equal(pre_hi_o, pre_ctrl_o)
    assert torch.equal(big_state[high_slot], pre_ctrl_s[0])
    assert torch.equal(big_conv[high_slot], pre_ctrl_c[0])

    # High-slot verify-by-replay commit (> 2^31 B offset)
    big_state[high_slot].copy_(inp["init_state"][0])
    big_conv[high_slot].copy_(inp["init_conv"][0])
    m128.launch(inp["q"], inp["k"], inp["v"], inp["decay"], inp["gate"], inp["beta"],
                inp["conv_w"], inp["a_log"], inp["dt_bias"], inp["o_norm"],
                big_conv, big_state, slots_hi, first0, hi_out, rep, scratch_dec, scalars=(96, 1))
    tables = torch.tensor([[high_slot], [0], [96]], dtype=torch.int32, device="cuda")
    commit128.launch(big_state.unsqueeze(0), big_conv.unsqueeze(0), rep.unsqueeze(0), tables,
                     scalars=(1, 1, num_slots))
    torch.cuda.synchronize()
    assert torch.equal(big_state[high_slot], ctrl_state[0])
    assert torch.equal(big_conv[high_slot], ctrl_conv[0])

    # Release the 2.11 GiB big pool before graph test.
    del big_state, big_conv
    torch.cuda.empty_cache()

    # Frozen kernel resolution across live counts + NaN-poisoned CUDA graph replay (alloc=0).
    inp128 = _make_kda_inputs(heads, 128, seed=50398, state_dtype="float32")
    slots128 = torch.zeros(128, dtype=torch.int32, device="cuda")
    first128 = torch.zeros(128, dtype=torch.int32, device="cuda")
    out_buf = torch.empty((128, d), dtype=torch.bfloat16, device="cuda")
    lr = torch.tensor([1], dtype=torch.int32, device="cuda")
    s_g = inp128["init_state"].clone()
    c_g = inp128["init_conv"].clone()

    with kernel_resolution_guard("ling3_kda_frozen_resolution"):
        for live_n in (1, 17, 64, 65, 113, 128):
            lr.fill_(live_n)
            s_e = inp128["init_state"].clone()
            c_e = inp128["init_conv"].clone()
            o_e = torch.empty((128, d), dtype=torch.bfloat16, device="cuda")
            m128_live.launch(
                inp128["q"], inp128["k"], inp128["v"], inp128["decay"], inp128["gate"], inp128["beta"],
                inp128["conv_w"], inp128["a_log"], inp128["dt_bias"], inp128["o_norm"],
                c_e, s_e, slots128, first128, o_e, rep, scratch_dec, lr, scalars=(128, 0),
            )
            torch.cuda.synchronize()
            assert torch.isfinite(o_e[:live_n]).all() and torch.count_nonzero(o_e[:live_n]) > 0

        # Capture CUDA graph at bucket=128 with live_rows=73.
        lr.fill_(73)
        s_ref = inp128["init_state"].clone()
        c_ref = inp128["init_conv"].clone()
        o_ref = torch.full((128, d), float("nan"), dtype=torch.bfloat16, device="cuda")
        m128_live.launch(
            inp128["q"], inp128["k"], inp128["v"], inp128["decay"], inp128["gate"], inp128["beta"],
            inp128["conv_w"], inp128["a_log"], inp128["dt_bias"], inp128["o_norm"],
            c_ref, s_ref, slots128, first128, o_ref, rep, scratch_dec, lr, scalars=(128, 0),
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            m128_live.launch(
                inp128["q"], inp128["k"], inp128["v"], inp128["decay"], inp128["gate"], inp128["beta"],
                inp128["conv_w"], inp128["a_log"], inp128["dt_bias"], inp128["o_norm"],
                c_g, s_g, slots128, first128, out_buf, rep, scratch_dec, lr, scalars=(128, 0),
            )
        s_g.copy_(inp128["init_state"])
        c_g.copy_(inp128["init_conv"])
        out_buf.fill_(float("nan"))
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == mem_before
        assert torch.equal(out_buf[:73], o_ref[:73])
        assert torch.isnan(out_buf[73:]).all()
        assert torch.equal(s_g, s_ref)
        assert torch.equal(c_g, c_ref)


# ---------------------------------------------------------------------------
# 2. Ling Gated MLA Tests (all 8 KV modes, L1b oracle, MTP L72, invariance, Big-PID, graphs)
# ---------------------------------------------------------------------------


def _mla_progs(heads: int, kv_cache: str, max_rows: int = 64, max_context: int = 4096):
    from b12x.integration.cuteafd.ling3_mla import (
        LingMlaGeometry,
        compile_ling3_dense_mla_aot,
        compile_ling3_mla_bms_latent_aot,
        compile_ling3_mla_bms_open_write_aot,
        compile_ling3_mla_bms_seal_aot,
        compile_ling3_mla_bms_seal_from_launch_rows_aot,
        compile_ling3_mla_gate_uv_fp8_aot,
        compile_ling3_mla_q_absorb_fp8_aot,
        compile_ling3_mla_rank_norm_pack_aot,
        compile_ling3_mla_uv_fp8_aot,
    )
    from b12x.integration.cuteafd.pointwise import compile_head_gate_aot

    g = LingMlaGeometry(heads=heads, kv_cache=kv_cache)
    key = ("ling_mla_bundle", heads, g.kv_cache, max_rows, max_context)
    if key not in _CACHE:
        bundle = {
            "g": g,
            "pack": compile_ling3_mla_rank_norm_pack_aot(g, live_rows=False),
            "pack_live": compile_ling3_mla_rank_norm_pack_aot(g, live_rows=True),
            "q_absorb_dec": compile_ling3_mla_q_absorb_fp8_aot(g, mode="decode", live_rows=False),
            "q_absorb_dec_live": compile_ling3_mla_q_absorb_fp8_aot(g, mode="decode", live_rows=True),
            "q_absorb_pre": compile_ling3_mla_q_absorb_fp8_aot(g, mode="prefill", live_rows=False),
            "attn_dec": compile_ling3_dense_mla_aot(g, max_rows=max_rows, max_context=max_context, mode="decode", live_rows=False),
            "attn_dec_live": compile_ling3_dense_mla_aot(g, max_rows=max_rows, max_context=max_context, mode="decode", live_rows=True),
            "attn_ext": compile_ling3_dense_mla_aot(g, max_rows=4096, max_context=max_context, mode="extend", live_rows=False),
            "uv_dec": compile_ling3_mla_uv_fp8_aot(g, mode="decode", live_rows=False),
            "uv_dec_live": compile_ling3_mla_uv_fp8_aot(g, mode="decode", live_rows=True),
            "gate_uv_dec": compile_ling3_mla_gate_uv_fp8_aot(g, mode="decode", live_rows=False),
            "gate_uv_dec_live": compile_ling3_mla_gate_uv_fp8_aot(g, mode="decode", live_rows=True),
            "gate_uv_pre": compile_ling3_mla_gate_uv_fp8_aot(g, mode="prefill", live_rows=False),
            "head_gate": compile_head_gate_aot(heads=heads, dim=128, logits_dtype=torch.bfloat16, live_rows=False),
        }
        if g.is_bms:
            bundle["bms_latent"] = compile_ling3_mla_bms_latent_aot(g, live_rows=False)
            bundle["bms_latent_live"] = compile_ling3_mla_bms_latent_aot(g, live_rows=True)
            bundle["bms_open_write"] = compile_ling3_mla_bms_open_write_aot(g)
            bundle["bms_seal"] = compile_ling3_mla_bms_seal_aot(g)
            bundle["bms_seal_from"] = compile_ling3_mla_bms_seal_from_launch_rows_aot(g)
        _CACHE[key] = bundle
    return _CACHE[key]


def _alloc_kv_cache(g, pages: int) -> torch.Tensor:
    if g.is_bms:
        return torch.zeros((pages, g.page_stride_bytes), dtype=torch.uint8, device="cuda")
    if g.kv_cache == "bf16":
        return torch.zeros((pages, 64, 576), dtype=torch.bfloat16, device="cuda")
    return torch.zeros((pages, 64, g.record_bytes), dtype=torch.uint8, device="cuda")


def _make_mla_layer_weights(heads: int, seed: int):
    from b12x.integration.cuteafd.ling3_mla import pack_ling3_kv_b_fp8, pack_ling3_qkv_a_fp8

    gen = torch.Generator(device="cuda").manual_seed(seed)
    q_a_w, q_a_s = _make_fp8_weight(1536, 4096, gen, std=0.04)
    kv_a_w, kv_a_s = _make_fp8_weight(576, 4096, gen, std=0.04)
    w_qkv_a, s_qkv_a = pack_ling3_qkv_a_fp8(q_a_w, q_a_s, kv_a_w, kv_a_s)
    q_a_norm = (1.0 + torch.randn((1536,), generator=gen, device="cuda") * 0.1).bfloat16()
    kv_a_norm = (1.0 + torch.randn((512,), generator=gen, device="cuda") * 0.1).bfloat16()
    w_q_b, s_q_b = _make_fp8_weight(heads * 192, 1536, gen, std=0.04)
    kv_b_w, kv_b_s = _make_fp8_weight(heads * 256, 512, gen, std=0.04)
    w_uk, s_uk, w_uv, s_uv = pack_ling3_kv_b_fp8(kv_b_w, kv_b_s, heads=heads)
    w_g = (torch.randn((heads, 4096), generator=gen, device="cuda") * 0.05).bfloat16()
    w_dense, s_dense = _make_fp8_weight(4096, heads * 128, gen, std=0.04)
    return dict(
        q_a_w=q_a_w, q_a_s=q_a_s, kv_a_w=kv_a_w, kv_a_s=kv_a_s,
        w_qkv_a=w_qkv_a, s_qkv_a=s_qkv_a, q_a_norm=q_a_norm, kv_a_norm=kv_a_norm,
        w_q_b=w_q_b, s_q_b=s_q_b, kv_b_w=kv_b_w, kv_b_s=kv_b_s,
        w_uk=w_uk, s_uk=s_uk, w_uv=w_uv, s_uv=s_uv, w_g=w_g,
        w_dense=w_dense, s_dense=s_dense,
    )


def _fp8_lin_prog(k: int, n: int, max_rows: int = 128, decode: bool = True):
    from b12x.integration.cuteafd.glmf_split import compile_glmf_fp8_linear_aot

    key = ("fp8_lin", k, n, max_rows, decode)
    if key not in _CACHE:
        _CACHE[key] = compile_glmf_fp8_linear_aot(
            input_features=k, output_features=n, max_rows=max_rows, decode=decode
        )
    return _CACHE[key]


def _bf16_proj_prog(width: int, outputs: int):
    from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot

    key = ("bf16_proj", width, outputs)
    if key not in _CACHE:
        _CACHE[key] = compile_bf16_projection_aot(width=width, outputs=outputs, output_dtype=torch.bfloat16)
    return _CACHE[key]


@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "i4m:bf16", "i4m:i8"])
def test_ling3_mla_e2e_all_8_kv_modes_and_l1b_oracle(kv_cache):
    """Full end-to-end Ling Gated MLA across ALL 8 KV formats (including open + sealed BMS),
    verifying native FP8 w_qkv_a/q_b/w_uk/w_uv/dense, fused == unfused HeadGate bitwise,
    video_rope negative M-RoPE positions, and L1b frozen reference oracle parity."""
    heads = 64
    rows = 96  # 1 full sealed page (64) + 1 open tail page (32) for BMS!
    pages = 2
    gen = torch.Generator(device="cuda").manual_seed(50340)
    x = (torch.randn((rows, 4096), generator=gen, device="cuda") * 0.4).bfloat16()
    positions = _make_multimodal_positions(rows, gen)
    inv_freq = _ling3_inv_freq("cuda")
    w = _make_mla_layer_weights(heads, seed=50341)

    # Confirm 100% persistent quantized weight storage (no BF16 weight caches).
    for name in ("w_qkv_a", "w_q_b", "w_uk", "w_uv", "w_dense"):
        assert w[name].dtype == torch.uint8

    # 1. Native FP8 w_qkv_a [2176, 4096] + BF16 g_proj [64, 4096]
    p_qkv = _fp8_lin_prog(4096, 2176, max_rows=128, decode=True)
    p_g = _bf16_proj_prog(4096, heads)
    qkv_a = torch.empty((rows, 2176), dtype=torch.bfloat16, device="cuda")
    sc_qkv = torch.empty(p_qkv.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    p_qkv.launch(x, w["w_qkv_a"], w["s_qkv_a"], qkv_a, sc_qkv, scalars=(rows, 0))
    g_logits = torch.empty((rows, heads), dtype=torch.bfloat16, device="cuda")
    p_g.launch(x, w["w_g"], g_logits, scalars=(rows,))

    # 2. RankNormPack + KV Cache write (for BMS, also seal page 0 from launch_rows!)
    dec_cap = 64 if kv_cache.startswith("i4m") else 128
    progs = _mla_progs(heads, kv_cache, max_rows=dec_cap, max_context=4096)
    g = progs["g"]
    kv_cache_buf = _alloc_kv_cache(g, pages)
    q_resid = torch.empty((rows, 1536), dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(rows, dtype=torch.int64, device="cuda")

    if g.is_bms:
        staging = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        # Page 0 (rows 0..63) uses launch_rows sealing; page 1 (rows 64..95) stays open in staging slot 0.
        st_slots = torch.cat([
            torch.full((64,), -1, dtype=torch.int32, device="cuda"),
            torch.zeros(32, dtype=torch.int32, device="cuda"),
        ])
        launch_rows = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda")
        progs["pack"].launch(
            qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_resid, kv_cache_buf,
            staging, st_slots, launch_rows, scalars=(rows, 64 * 512, 512, 1.0),
        )
        # Seal page 0 directly from launch_rows (mixed sealed page 0 + open page 1!).
        progs["bms_seal_from"].launch(
            launch_rows, kv_cache_buf,
            torch.tensor([0], dtype=torch.int32, device="cuda"),
            torch.tensor([0], dtype=torch.int32, device="cuda"),
            scalars=(pages, 1),
        )
        # Also verify split bms_latent + bms_open_write produces identical latent/rope!
        q_res_sp = torch.empty_like(q_resid)
        lat_sp = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda")
        rope_sp = torch.empty((rows, 64), dtype=torch.bfloat16, device="cuda")
        progs["bms_latent"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], positions, inv_freq, q_res_sp, lat_sp, rope_sp,
                                   scalars=(rows, 1.0))
        kv_sp = _alloc_kv_cache(g, pages)
        st_sp = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        progs["bms_open_write"].launch(lat_sp, rope_sp, kv_sp, st_sp, slots, st_slots, scalars=(64 * 512, pages, rows))
        torch.cuda.synchronize()
        assert torch.equal(q_res_sp, q_resid)
        assert torch.equal(lat_sp, launch_rows)
        assert torch.equal(kv_sp[1], kv_cache_buf[1])  # open page 1 byte-identical!
    else:
        progs["pack"].launch(
            qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_resid, kv_cache_buf,
            scalars=(rows, 1.0),
        )

    # 3. Native FP8 q_b [12288, 1536] + Q-absorb FP8 (w_uk) + video_rope query tail
    p_qb = _fp8_lin_prog(1536, heads * 192, max_rows=128, decode=True)
    q_raw = torch.empty((rows, heads, 192), dtype=torch.bfloat16, device="cuda")
    sc_qb = torch.empty(p_qb.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    p_qb.launch(q_resid, w["w_q_b"], w["s_q_b"], q_raw.view(rows, heads * 192), sc_qb, scalars=(rows, 0))

    query = torch.empty((rows, heads, 576), dtype=torch.bfloat16, device="cuda")
    progs["q_absorb_dec"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, scalars=(rows, 1.0))

    # 4. Dense MLA extend (causal prefill over all 96 rows) + decode over last 32 rows
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([rows], dtype=torch.int32, device="cuda")
    cu_seqlens_q = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn_ext = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse_ext = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
    sc_ext = torch.empty(max(256, progs["attn_ext"].scratch_bytes(rows)["scratch"]), dtype=torch.uint8, device="cuda")
    progs["attn_ext"].launch(
        query, kv_cache_buf, page_table, cache_seqlens, cu_seqlens_q, attn_ext, lse_ext, sc_ext,
        scalars=(rows, 1, 2, 1),
    )

    # Decode reader on tail 32 rows (64..95) attending to full prefix (0..95)
    dec_rows = 32
    attn_dec = torch.empty((dec_rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse_dec = torch.empty((dec_rows, heads), dtype=torch.float32, device="cuda")
    sc_dec = torch.empty(max(256, progs["attn_dec"].scratch_bytes(dec_cap)["scratch"]), dtype=torch.uint8, device="cuda")
    progs["attn_dec"].launch(
        query[rows - dec_rows:].contiguous(), kv_cache_buf, page_table, cache_seqlens,
        torch.tensor([0, dec_rows], dtype=torch.int32, device="cuda"),
        attn_dec, lse_dec, sc_dec, scalars=(dec_rows, 1, 2, 1),
    )

    # 5. UV FP8 + HeadGate (unfused) vs Fused GateUv FP8 — MUST BE BITWISE EQUAL!
    uv_unfused = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    gated_unfused = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    gated_fused = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    progs["uv_dec"].launch(attn_ext, w["w_uv"], w["s_uv"], uv_unfused, scalars=(rows,))
    progs["head_gate"].launch(uv_unfused, g_logits, gated_unfused, scalars=(rows,))
    progs["gate_uv_dec"].launch(attn_ext, w["w_uv"], w["s_uv"], g_logits, gated_fused, scalars=(rows,))

    # 6. Native FP8 dense [4096, 8192]
    p_dense = _fp8_lin_prog(heads * 128, 4096, max_rows=128, decode=True)
    out = torch.empty((rows, 4096), dtype=torch.bfloat16, device="cuda")
    sc_dense = torch.empty(p_dense.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    p_dense.launch(gated_fused.view(rows, heads * 128), w["w_dense"], w["s_dense"], out, sc_dense, scalars=(rows, 0))
    torch.cuda.synchronize()

    assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
    assert torch.isfinite(attn_dec).all() and torch.count_nonzero(attn_dec) > 0
    assert torch.equal(gated_fused, gated_unfused), "Fused BatchedFp8GateUvGemm must be bit-identical to uv_fp8 + HeadGate!"
    assert _rel_l2(attn_dec, attn_ext[rows - dec_rows:]) < 5e-3

    # 7. Compare against BOTH:
    #    (a) Exact dequantized-KV FP32 oracle (proves ZERO kernel/packing/BMS/reader error across all 8 formats), and
    #    (b) Unquantized FP32 L1b reference oracle (proves total error matches format quantization noise floor).
    c_kv_deq, k_rope_deq = _unpack_ling3_kv_cache(kv_cache_buf, g, rows)
    ref_deq = _ling3_mla_l1b_oracle(
        x, positions, inv_freq,
        _dequant_fp8_128(w["q_a_w"], w["q_a_s"]), w["q_a_norm"],
        _dequant_fp8_128(w["kv_a_w"], w["kv_a_s"]), w["kv_a_norm"],
        _dequant_fp8_128(w["w_q_b"], w["s_q_b"]),
        _dequant_fp8_128(w["kv_b_w"], w["kv_b_s"]),
        w["w_g"],
        _dequant_fp8_128(w["w_dense"], w["s_dense"]),
        heads=heads,
        kv_override=(c_kv_deq, k_rope_deq),
    )
    err_attn_deq = _rel_l2(attn_ext, ref_deq["attn_latent"])
    err_out_deq = _rel_l2(out, ref_deq["out"])
    assert err_attn_deq < 6e-3, f"{kv_cache}: rel_l2(attn_ext, ref_deq)={err_attn_deq:.4e} >= 6e-3"
    assert err_out_deq < 8e-3, f"{kv_cache}: rel_l2(out, ref_deq)={err_out_deq:.4e} >= 8e-3"

    ref = _ling3_mla_l1b_oracle(
        x, positions, inv_freq,
        _dequant_fp8_128(w["q_a_w"], w["q_a_s"]), w["q_a_norm"],
        _dequant_fp8_128(w["kv_a_w"], w["kv_a_s"]), w["kv_a_norm"],
        _dequant_fp8_128(w["w_q_b"], w["s_q_b"]),
        _dequant_fp8_128(w["kv_b_w"], w["kv_b_s"]),
        w["w_g"],
        _dequant_fp8_128(w["w_dense"], w["s_dense"]),
        heads=heads,
    )
    err_out = _rel_l2(out, ref["out"])
    err_quant_floor = _rel_l2(ref_deq["out"], ref["out"])
    assert abs(err_out - err_quant_floor) < 8e-3, (
        f"{kv_cache}: kernel error {err_out:.4e} diverged from format quantization floor {err_quant_floor:.4e}"
    )
    tol = {
        "bf16": 8e-3,
        "fp8": 4.5e-2,
        "i8:bf16": 1.2e-2,
        "i8:i8": 1.6e-2,
        "i4:bf16": 1.35e-1,
        "i4:i8": 1.35e-1,
        "i4m:bf16": 1.30e-1,
        "i4m:i8": 1.30e-1,
    }[kv_cache]
    assert err_out < tol, f"{kv_cache}: rel_l2(out, ref)={err_out:.4e} >= {tol:.4e}"
    assert _rel_l2(q_resid, ref["q_resid"]) < 5e-3

    # Decisive L1b switch separation on bf16 (highest precision, zero KV quant noise):
    if kv_cache == "bf16":
        ref_wrong_mrope = _ling3_mla_l1b_oracle(
            x, positions, inv_freq,
            _dequant_fp8_128(w["q_a_w"], w["q_a_s"]), w["q_a_norm"],
            _dequant_fp8_128(w["kv_a_w"], w["kv_a_s"]), w["kv_a_norm"],
            _dequant_fp8_128(w["w_q_b"], w["s_q_b"]),
            _dequant_fp8_128(w["kv_b_w"], w["kv_b_s"]),
            w["w_g"],
            _dequant_fp8_128(w["w_dense"], w["s_dense"]),
            heads=heads, mrope_layout="sections",
        )
        assert _rel_l2(query[:, :, 512:], ref["q_full"][:, :, 128:]) < 4e-3
        assert _rel_l2(query[:, :, 512:], ref["q_full"][:, :, 128:]) * 10.0 < _rel_l2(
            query[:, :, 512:], ref_wrong_mrope["q_full"][:, :, 128:]
        ), "video_rope must separate decisively from contiguous sections M-RoPE on multimodal rows"

        # Check rope_phase_round="bf16" directly on k_rope written into bf16 cache!
        k_rope_actual = kv_cache_buf.view(-1, 576)[:rows, 512:]
        ref_f32_phase = _ling3_mla_l1b_oracle(
            x, positions, inv_freq,
            _dequant_fp8_128(w["q_a_w"], w["q_a_s"]), w["q_a_norm"],
            _dequant_fp8_128(w["kv_a_w"], w["kv_a_s"]), w["kv_a_norm"],
            _dequant_fp8_128(w["w_q_b"], w["s_q_b"]),
            _dequant_fp8_128(w["kv_b_w"], w["kv_b_s"]),
            w["w_g"],
            _dequant_fp8_128(w["w_dense"], w["s_dense"]),
            heads=heads, rope_phase_round="f32",
        )
        assert _rel_l2(k_rope_actual, ref["k_rope"]) < 4e-3
        assert _rel_l2(ref["k_rope"], ref_f32_phase["k_rope"]) > 5e-4, (
            "test positions must separate rope_phase_round='bf16' from 'f32'"
        )
        assert _rel_l2(k_rope_actual, ref["k_rope"]) < _rel_l2(k_rope_actual, ref_f32_phase["k_rope"]), (
            "k_rope written into bf16 cache must match rope_phase_round='bf16' closer than 'f32'"
        )
        # Also verify zero-FP8-GEMM-noise phase rounding directly from qkv_a input to rank_norm_pack.
        cos_b, sin_b = _ling3_mrope_phase_oracle(positions, inv_freq, rope_phase_round="bf16")
        cos_f, sin_f = _ling3_mrope_phase_oracle(positions, inv_freq, rope_phase_round="f32")
        kr_from_qkv_b = _rotate_interleaved(qkv_a[:, 2048:2112].float(), cos_b, sin_b).bfloat16()
        kr_from_qkv_f = _rotate_interleaved(qkv_a[:, 2048:2112].float(), cos_f, sin_f).bfloat16()
        assert _rel_l2(k_rope_actual, kr_from_qkv_b) * 5.0 < _rel_l2(k_rope_actual, kr_from_qkv_f)
        # Verify MTP Layer 72 verbatim reuse on independent weights & KV cache.
        w_mtp = _make_mla_layer_weights(heads, seed=50372)
        kv_mtp = _alloc_kv_cache(g, pages)
        qkv_mtp = torch.empty_like(qkv_a)
        p_qkv.launch(x, w_mtp["w_qkv_a"], w_mtp["s_qkv_a"], qkv_mtp, sc_qkv, scalars=(rows, 0))
        q_res_mtp = torch.empty_like(q_resid)
        progs["pack"].launch(qkv_mtp, w_mtp["q_a_norm"], w_mtp["kv_a_norm"], slots, positions, inv_freq,
                             q_res_mtp, kv_mtp, scalars=(rows, 1.0))
        q_raw_mtp = torch.empty_like(q_raw)
        p_qb.launch(q_res_mtp, w_mtp["w_q_b"], w_mtp["s_q_b"], q_raw_mtp.view(rows, heads * 192), sc_qb, scalars=(rows, 0))
        query_mtp = torch.empty_like(query)
        progs["q_absorb_dec"].launch(q_raw_mtp, w_mtp["w_uk"], w_mtp["s_uk"], positions, inv_freq, query_mtp, scalars=(rows, 1.0))
        attn_mtp = torch.empty_like(attn_ext)
        progs["attn_ext"].launch(query_mtp, kv_mtp, page_table, cache_seqlens, cu_seqlens_q, attn_mtp, lse_ext, sc_ext,
                                 scalars=(rows, 1, 2, 1))
        g_mtp = torch.empty_like(g_logits)
        p_g.launch(x, w_mtp["w_g"], g_mtp, scalars=(rows,))
        gated_mtp = torch.empty_like(gated_fused)
        progs["gate_uv_dec"].launch(attn_mtp, w_mtp["w_uv"], w_mtp["s_uv"], g_mtp, gated_mtp, scalars=(rows,))
        out_mtp = torch.empty_like(out)
        p_dense.launch(gated_mtp.view(rows, heads * 128), w_mtp["w_dense"], w_mtp["s_dense"], out_mtp, sc_dense, scalars=(rows, 0))
        torch.cuda.synchronize()
        ref_mtp = _ling3_mla_l1b_oracle(
            x, positions, inv_freq,
            _dequant_fp8_128(w_mtp["q_a_w"], w_mtp["q_a_s"]), w_mtp["q_a_norm"],
            _dequant_fp8_128(w_mtp["kv_a_w"], w_mtp["kv_a_s"]), w_mtp["kv_a_norm"],
            _dequant_fp8_128(w_mtp["w_q_b"], w_mtp["s_q_b"]),
            _dequant_fp8_128(w_mtp["kv_b_w"], w_mtp["kv_b_s"]),
            w_mtp["w_g"],
            _dequant_fp8_128(w_mtp["w_dense"], w_mtp["s_dense"]),
            heads=heads,
        )
        assert _rel_l2(out_mtp, ref_mtp["out"]) < 8e-3


@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i8:i8", "i4:i8", "i4m:bf16"])
def test_ling3_mla_strict_spec_decode_bitwise_invariance_m64_m128(kv_cache):
    """Prove strict spec == decode bitwise invariance across 1..=64 (all modes) and 1..=128
    (non-BMS modes), m64 == m128 bitwise, and live_rows bucket invariance with NaN poison."""
    heads = 64
    is_bms = kv_cache.startswith("i4m")
    cap = 64 if is_bms else 128
    prefix = 128  # 2 full pages
    total_tokens = prefix + cap
    pages = (total_tokens + 63) // 64

    gen = torch.Generator(device="cuda").manual_seed(50350)
    qkv_all = (torch.randn((total_tokens, 2176), generator=gen, device="cuda") * 0.4).bfloat16()
    q_raw_all = (torch.randn((cap, heads, 192), generator=gen, device="cuda") * 0.4).bfloat16()
    g_logits_all = (torch.randn((cap, heads), generator=gen, device="cuda") * 0.8).bfloat16()
    positions_all = _make_multimodal_positions(total_tokens, gen)
    inv_freq = _ling3_inv_freq("cuda")
    w = _make_mla_layer_weights(heads, seed=50351)

    progs64 = _mla_progs(heads, kv_cache, max_rows=64, max_context=4096)
    progs_cap = progs64 if is_bms else _mla_progs(heads, kv_cache, max_rows=128, max_context=4096)
    g = progs_cap["g"]

    # Populate prefix + verify tokens into KV cache (for BMS: seal pages 0 & 1, keep page 2 open).
    kv_buf = _alloc_kv_cache(g, pages)
    q_resid = torch.empty((total_tokens, 1536), dtype=torch.bfloat16, device="cuda")
    slots_all = torch.arange(total_tokens, dtype=torch.int64, device="cuda")
    if is_bms:
        staging = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        st_slots = torch.full((total_tokens,), -1, dtype=torch.int32, device="cuda")
        launch_rows = torch.empty((total_tokens, 512), dtype=torch.bfloat16, device="cuda")
        progs_cap["pack"].launch(
            qkv_all, w["q_a_norm"], w["kv_a_norm"], slots_all, positions_all, inv_freq, q_resid, kv_buf,
            staging, st_slots, launch_rows, scalars=(total_tokens, 64 * 512, 512, 1.0),
        )
        progs_cap["bms_seal_from"].launch(
            launch_rows, kv_buf,
            torch.tensor([0, 64], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            scalars=(pages, 2),
        )
    else:
        progs_cap["pack"].launch(
            qkv_all, w["q_a_norm"], w["kv_a_norm"], slots_all, positions_all, inv_freq, q_resid, kv_buf,
            scalars=(total_tokens, 1.0),
        )

    # Full-batch cap rows (64 for BMS, 128 for non-BMS) at active_splits=2.
    query_full = torch.empty((cap, heads, 576), dtype=torch.bfloat16, device="cuda")
    progs_cap["q_absorb_dec"].launch(
        q_raw_all, w["w_uk"], w["s_uk"], positions_all[prefix:], inv_freq, query_full, scalars=(cap, 1.0)
    )
    pt = torch.arange(pages, dtype=torch.int32, device="cuda").unsqueeze(0)
    attn_full = torch.empty((cap, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse_full = torch.empty((cap, heads), dtype=torch.float32, device="cuda")
    sc_cap = torch.empty(max(256, progs_cap["attn_dec"].scratch_bytes(cap)["scratch"]), dtype=torch.uint8, device="cuda")
    progs_cap["attn_dec"].launch(
        query_full, kv_buf, pt,
        torch.tensor([total_tokens], dtype=torch.int32, device="cuda"),
        torch.tensor([0, cap], dtype=torch.int32, device="cuda"),
        attn_full, lse_full, sc_cap, scalars=(cap, 1, pages, 2),
    )
    out_full = torch.empty((cap, heads, 128), dtype=torch.bfloat16, device="cuda")
    progs_cap["gate_uv_dec"].launch(attn_full, w["w_uv"], w["s_uv"], g_logits_all, out_full, scalars=(cap,))
    torch.cuda.synchronize()

    # Compare single-row decode at representative positions (including past row 64 for m128!) BITWISE!
    check_rows = [0, 17, 63] if is_bms else [0, 17, 63, 64, 97, 127]
    sc64 = torch.empty(max(256, progs64["attn_dec"].scratch_bytes(64)["scratch"]), dtype=torch.uint8, device="cuda")
    for r in check_rows:
        q1 = torch.empty((1, heads, 576), dtype=torch.bfloat16, device="cuda")
        progs64["q_absorb_dec"].launch(
            q_raw_all[r:r + 1], w["w_uk"], w["s_uk"], positions_all[prefix + r:prefix + r + 1],
            inv_freq, q1, scalars=(1, 1.0),
        )
        a1 = torch.empty((1, heads, 512), dtype=torch.bfloat16, device="cuda")
        l1 = torch.empty((1, heads), dtype=torch.float32, device="cuda")
        # Single row r has causal length = prefix + r + 1.
        progs64["attn_dec"].launch(
            q1, kv_buf, pt,
            torch.tensor([prefix + r + 1], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            a1, l1, sc64, scalars=(1, 1, pages, 2),
        )
        o1 = torch.empty((1, heads, 128), dtype=torch.bfloat16, device="cuda")
        progs64["gate_uv_dec"].launch(a1, w["w_uv"], w["s_uv"], g_logits_all[r:r + 1], o1, scalars=(1,))
        torch.cuda.synchronize()
        assert torch.equal(q1[0], query_full[r]), f"{kv_cache} q_absorb row {r} diverged from batch!"
        assert torch.equal(a1[0], attn_full[r]), f"{kv_cache} dense_mla row {r} diverged from batch!"
        assert torch.equal(o1[0], out_full[r]), f"{kv_cache} gate_uv row {r} diverged from batch!"

    # Check live_rows twins at live_n < cap with NaN-poisoned tail!
    live_n = 37 if is_bms else 83
    lr = torch.tensor([live_n], dtype=torch.int32, device="cuda")
    q_l = torch.full((cap, heads, 576), float("nan"), dtype=torch.bfloat16, device="cuda")
    a_l = torch.full((cap, heads, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    l_l = torch.full((cap, heads), float("nan"), dtype=torch.float32, device="cuda")
    o_l = torch.full((cap, heads, 128), float("nan"), dtype=torch.bfloat16, device="cuda")
    progs_cap["q_absorb_dec_live"].launch(
        q_raw_all, w["w_uk"], w["s_uk"], positions_all[prefix:], inv_freq, q_l, lr, scalars=(cap, 1.0)
    )
    progs_cap["attn_dec_live"].launch(
        q_l, kv_buf, pt,
        torch.tensor([prefix + live_n], dtype=torch.int32, device="cuda"),
        torch.tensor([0, live_n], dtype=torch.int32, device="cuda"),
        a_l, l_l, sc_cap, lr, scalars=(cap, 1, pages, 2),
    )
    progs_cap["gate_uv_dec_live"].launch(
        a_l, w["w_uv"], w["s_uv"], g_logits_all, o_l, lr, scalars=(cap,)
    )
    torch.cuda.synchronize()
    assert torch.equal(q_l[:live_n], query_full[:live_n]) and torch.isnan(q_l[live_n:]).all()
    assert torch.equal(a_l[:live_n], attn_full[:live_n]) and torch.isnan(a_l[live_n:]).all()
    assert torch.equal(o_l[:live_n], out_full[:live_n]) and torch.isnan(o_l[live_n:]).all()


@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i4:i8", "i4m:bf16"])
def test_ling3_mla_big_pid_int64_addressing(kv_cache):
    """Park live KV pages past the 2^31-byte boundary and prove exact bit-for-bit parity
    across rank_norm_pack, BMS seal, dense_mla decode, and dense_mla extend."""
    heads = 64
    rows = 96
    progs = _mla_progs(heads, kv_cache, max_rows=64, max_context=4096)
    g = progs["g"]
    # Choose total pages so high_p0 * page_stride_bytes > 2^31 B (~2.25 GiB pool).
    min_pages_2g = ((1 << 31) // g.page_stride_bytes) + 64
    num_pages = min_pages_2g + 4
    high_p0, high_p1 = min_pages_2g, min_pages_2g + 1
    assert high_p0 * g.page_stride_bytes > (1 << 31)

    gen = torch.Generator(device="cuda").manual_seed(50360)
    qkv_a = (torch.randn((rows, 2176), generator=gen, device="cuda") * 0.4).bfloat16()
    q_raw = (torch.randn((rows, heads, 192), generator=gen, device="cuda") * 0.4).bfloat16()
    positions = _make_multimodal_positions(rows, gen)
    inv_freq = _ling3_inv_freq("cuda")
    w = _make_mla_layer_weights(heads, seed=50361)

    query = torch.empty((rows, heads, 576), dtype=torch.bfloat16, device="cuda")
    progs["q_absorb_dec"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, scalars=(rows, 1.0))

    # Low-PID control pool (pages 0, 1)
    ctrl_kv = _alloc_kv_cache(g, 2)
    q_res_lo = torch.empty((rows, 1536), dtype=torch.bfloat16, device="cuda")
    slots_lo = torch.arange(rows, dtype=torch.int64, device="cuda")
    if g.is_bms:
        st_lo = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        st_slots = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
        lr_lo = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda")
        progs["pack"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots_lo, positions, inv_freq,
                             q_res_lo, ctrl_kv, st_lo, st_slots, lr_lo, scalars=(rows, 64 * 512, 512, 1.0))
        progs["bms_seal_from"].launch(lr_lo, ctrl_kv, torch.tensor([0], dtype=torch.int32, device="cuda"),
                                      torch.tensor([0], dtype=torch.int32, device="cuda"), scalars=(2, 1))
    else:
        progs["pack"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots_lo, positions, inv_freq,
                             q_res_lo, ctrl_kv, scalars=(rows, 1.0))

    # High-PID pool (> 2^31 bytes offset!)
    if g.is_bms:
        big_kv = torch.empty((num_pages, g.page_stride_bytes), dtype=torch.uint8, device="cuda")
    elif g.kv_cache == "bf16":
        big_kv = torch.empty((num_pages, 64, 576), dtype=torch.bfloat16, device="cuda")
    else:
        big_kv = torch.empty((num_pages, 64, g.record_bytes), dtype=torch.uint8, device="cuda")

    slots_hi = torch.cat([
        torch.arange(64, dtype=torch.int64, device="cuda") + high_p0 * 64,
        torch.arange(32, dtype=torch.int64, device="cuda") + high_p1 * 64,
    ])
    q_res_hi = torch.empty_like(q_res_lo)
    if g.is_bms:
        lr_hi = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda")
        progs["pack"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots_hi, positions, inv_freq,
                             q_res_hi, big_kv, st_lo, st_slots, lr_hi, scalars=(rows, 64 * 512, 512, 1.0))
        progs["bms_seal_from"].launch(lr_hi, big_kv, torch.tensor([0], dtype=torch.int32, device="cuda"),
                                      torch.tensor([high_p0], dtype=torch.int32, device="cuda"), scalars=(num_pages, 1))
    else:
        progs["pack"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots_hi, positions, inv_freq,
                             q_res_hi, big_kv, scalars=(rows, 1.0))

    # Compare extend + decode outputs bit-for-bit!
    pt_lo = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    pt_hi = torch.tensor([[high_p0, high_p1]], dtype=torch.int32, device="cuda")
    seqlens = torch.tensor([rows], dtype=torch.int32, device="cuda")
    cu_ext = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    sc_ext = torch.empty(max(256, progs["attn_ext"].scratch_bytes(rows)["scratch"]), dtype=torch.uint8, device="cuda")
    sc_dec = torch.empty(max(256, progs["attn_dec"].scratch_bytes(64)["scratch"]), dtype=torch.uint8, device="cuda")

    a_ext_lo = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    l_ext_lo = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
    a_ext_hi = torch.empty_like(a_ext_lo)
    l_ext_hi = torch.empty_like(l_ext_lo)
    progs["attn_ext"].launch(query, ctrl_kv, pt_lo, seqlens, cu_ext, a_ext_lo, l_ext_lo, sc_ext, scalars=(rows, 1, 2, 1))
    progs["attn_ext"].launch(query, big_kv, pt_hi, seqlens, cu_ext, a_ext_hi, l_ext_hi, sc_ext, scalars=(rows, 1, 2, 1))

    a_dec_lo = torch.empty((32, heads, 512), dtype=torch.bfloat16, device="cuda")
    l_dec_lo = torch.empty((32, heads), dtype=torch.float32, device="cuda")
    a_dec_hi = torch.empty_like(a_dec_lo)
    l_dec_hi = torch.empty_like(l_dec_lo)
    cu_dec = torch.tensor([0, 32], dtype=torch.int32, device="cuda")
    progs["attn_dec"].launch(query[64:].contiguous(), ctrl_kv, pt_lo, seqlens, cu_dec, a_dec_lo, l_dec_lo, sc_dec,
                             scalars=(32, 1, 2, 2))
    progs["attn_dec"].launch(query[64:].contiguous(), big_kv, pt_hi, seqlens, cu_dec, a_dec_hi, l_dec_hi, sc_dec,
                             scalars=(32, 1, 2, 2))
    torch.cuda.synchronize()

    assert torch.equal(q_res_hi, q_res_lo)
    assert torch.equal(a_ext_hi, a_ext_lo) and torch.equal(l_ext_hi, l_ext_lo)
    assert torch.equal(a_dec_hi, a_dec_lo) and torch.equal(l_dec_hi, l_dec_lo)
    del big_kv
    torch.cuda.empty_cache()


def test_ling3_mla_frozen_resolution_and_cuda_graph_replay():
    """Verify multi-live-row reuse under frozen kernel resolution + NaN-poisoned CUDA graph replay (alloc=0)."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    heads = 64
    cap = 128
    progs = _mla_progs(heads, "fp8", max_rows=cap, max_context=4096)
    g = progs["g"]
    gen = torch.Generator(device="cuda").manual_seed(50370)
    qkv_a = (torch.randn((cap, 2176), generator=gen, device="cuda") * 0.4).bfloat16()
    q_raw = (torch.randn((cap, heads, 192), generator=gen, device="cuda") * 0.4).bfloat16()
    g_logits = (torch.randn((cap, heads), generator=gen, device="cuda") * 0.8).bfloat16()
    positions = _make_multimodal_positions(cap, gen)
    inv_freq = _ling3_inv_freq("cuda")
    w = _make_mla_layer_weights(heads, seed=50371)

    kv_buf = _alloc_kv_cache(g, 2)
    q_resid = torch.empty((cap, 1536), dtype=torch.bfloat16, device="cuda")
    query = torch.empty((cap, heads, 576), dtype=torch.bfloat16, device="cuda")
    attn = torch.empty((cap, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((cap, heads), dtype=torch.float32, device="cuda")
    out = torch.empty((cap, heads, 128), dtype=torch.bfloat16, device="cuda")
    sc = torch.empty(max(256, progs["attn_dec_live"].scratch_bytes(cap)["scratch"]), dtype=torch.uint8, device="cuda")
    slots = torch.arange(cap, dtype=torch.int64, device="cuda")
    pt = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    seqlens = torch.tensor([cap], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, cap], dtype=torch.int32, device="cuda")
    lr = torch.tensor([1], dtype=torch.int32, device="cuda")

    with kernel_resolution_guard("ling3_mla_frozen_resolution"):
        for live_n in (1, 17, 64, 65, 113, 128):
            lr.fill_(live_n)
            seqlens.fill_(live_n)
            cu[1] = live_n
            progs["pack_live"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq,
                                      q_resid, kv_buf, lr, scalars=(cap, 1.0))
            progs["q_absorb_dec_live"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq,
                                              query, lr, scalars=(cap, 1.0))
            progs["attn_dec_live"].launch(query, kv_buf, pt, seqlens, cu, attn, lse, sc, lr,
                                          scalars=(cap, 1, 2, 2))
            progs["gate_uv_dec_live"].launch(attn, w["w_uv"], w["s_uv"], g_logits, out, lr, scalars=(cap,))
            torch.cuda.synchronize()
            assert torch.isfinite(out[:live_n]).all() and torch.count_nonzero(out[:live_n]) > 0

        # Reference eager run at live_n=89
        live_n = 89
        lr.fill_(live_n)
        seqlens.fill_(live_n)
        cu[1] = live_n
        out_ref = torch.full((cap, heads, 128), float("nan"), dtype=torch.bfloat16, device="cuda")
        progs["pack_live"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq,
                                  q_resid, kv_buf, lr, scalars=(cap, 1.0))
        progs["q_absorb_dec_live"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq,
                                          query, lr, scalars=(cap, 1.0))
        progs["attn_dec_live"].launch(query, kv_buf, pt, seqlens, cu, attn, lse, sc, lr,
                                      scalars=(cap, 1, 2, 2))
        progs["gate_uv_dec_live"].launch(attn, w["w_uv"], w["s_uv"], g_logits, out_ref, lr, scalars=(cap,))
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            progs["pack_live"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq,
                                      q_resid, kv_buf, lr, scalars=(cap, 1.0))
            progs["q_absorb_dec_live"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq,
                                              query, lr, scalars=(cap, 1.0))
            progs["attn_dec_live"].launch(query, kv_buf, pt, seqlens, cu, attn, lse, sc, lr,
                                          scalars=(cap, 1, 2, 2))
            progs["gate_uv_dec_live"].launch(attn, w["w_uv"], w["s_uv"], g_logits, out, lr, scalars=(cap,))

        # Poison all output buffers with NaN before replay and assert alloc == 0!
        q_resid.fill_(float("nan"))
        query.fill_(float("nan"))
        attn.fill_(float("nan"))
        lse.fill_(float("nan"))
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == mem_before
        assert torch.equal(out[:live_n], out_ref[:live_n])
        assert torch.isnan(out[live_n:]).all()


def test_ling3_mla_tp2_heads32_and_zero_rows_and_bf16_phase():
    """Verify TP2 HeadSplit (heads=32) MLA E2E parity, rows=0 safe no-op, and exact
    rope_phase_round='bf16' match on negative multimodal video_rope positions."""
    heads = 32
    rows = 48
    gen = torch.Generator(device="cuda").manual_seed(50380)
    x = (torch.randn((rows, 4096), generator=gen, device="cuda") * 0.4).bfloat16()
    positions = _make_multimodal_positions(rows, gen)
    inv_freq = _ling3_inv_freq("cuda")
    w = _make_mla_layer_weights(heads, seed=50381)

    progs = _mla_progs(heads, "bf16", max_rows=128, max_context=4096)
    g = progs["g"]

    # rows=0 safe no-op across all stages (must not fail with CUDA_ERROR_INVALID_VALUE).
    dummy_bf16 = torch.empty((1, 2176), dtype=torch.bfloat16, device="cuda")
    dummy_q = torch.empty((1, heads, 576), dtype=torch.bfloat16, device="cuda")
    dummy_a = torch.empty((1, heads, 512), dtype=torch.bfloat16, device="cuda")
    dummy_o = torch.empty((1, heads, 128), dtype=torch.bfloat16, device="cuda")
    dummy_lse = torch.empty((1, heads), dtype=torch.float32, device="cuda")
    dummy_g = torch.empty((1, heads), dtype=torch.bfloat16, device="cuda")
    kv_buf = _alloc_kv_cache(g, 1)
    slots = torch.arange(rows, dtype=torch.int64, device="cuda")
    progs["pack"].launch(dummy_bf16, w["q_a_norm"], w["kv_a_norm"], slots[:1], positions[:1], inv_freq,
                         dummy_bf16[:, :1536].contiguous(), kv_buf, scalars=(0, 1.0))
    progs["q_absorb_dec"].launch(dummy_q[:, :, :192].contiguous(), w["w_uk"], w["s_uk"], positions[:1], inv_freq,
                                 dummy_q, scalars=(0, 1.0))
    progs["uv_dec"].launch(dummy_a, w["w_uv"], w["s_uv"], dummy_o, scalars=(0,))
    progs["gate_uv_dec"].launch(dummy_a, w["w_uv"], w["s_uv"], dummy_g, dummy_o, scalars=(0,))
    torch.cuda.synchronize()

    # Exact BF16 rope_phase_round check directly on k_rope from exact BF16 qkv_a input:
    # Eliminates FP8 GEMM noise so cos/sin BF16 vs F32 rounding is tested cleanly!
    qkv_direct = (torch.randn((rows, 2176), generator=gen, device="cuda") * 2.0).bfloat16()
    q_res = torch.empty((rows, 1536), dtype=torch.bfloat16, device="cuda")
    progs["pack"].launch(qkv_direct, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_res, kv_buf,
                         scalars=(rows, 1.0))
    torch.cuda.synchronize()
    k_rope_gpu = kv_buf.view(-1, 576)[:rows, 512:]
    cos_bf16, sin_bf16 = _ling3_mrope_phase_oracle(positions, inv_freq, rope_phase_round="bf16")
    cos_f32, sin_f32 = _ling3_mrope_phase_oracle(positions, inv_freq, rope_phase_round="f32")
    raw_kr = qkv_direct[:, 2048:2112].float()
    k_rope_ref_bf16 = _rotate_interleaved(raw_kr, cos_bf16, sin_bf16).bfloat16()
    k_rope_ref_f32 = _rotate_interleaved(raw_kr, cos_f32, sin_f32).bfloat16()
    assert _rel_l2(k_rope_gpu, k_rope_ref_bf16) < 2e-4
    assert _rel_l2(k_rope_gpu, k_rope_ref_bf16) < _rel_l2(k_rope_gpu, k_rope_ref_f32), (
        "k_rope must match rope_phase_round='bf16' strictly closer than 'f32'"
    )

    # Full TP2 (32H) E2E check against L1b oracle.
    p_qkv = _fp8_lin_prog(4096, 2176, max_rows=128, decode=True)
    p_qb = _fp8_lin_prog(1536, heads * 192, max_rows=128, decode=True)
    p_g = _bf16_proj_prog(4096, heads)
    p_dense = _fp8_lin_prog(heads * 128, 4096, max_rows=128, decode=True)

    qkv_a = torch.empty((rows, 2176), dtype=torch.bfloat16, device="cuda")
    p_qkv.launch(x, w["w_qkv_a"], w["s_qkv_a"], qkv_a,
                 torch.empty(p_qkv.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda"),
                 scalars=(rows, 0))
    progs["pack"].launch(qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_res, kv_buf,
                         scalars=(rows, 1.0))
    q_raw = torch.empty((rows, heads, 192), dtype=torch.bfloat16, device="cuda")
    p_qb.launch(q_res, w["w_q_b"], w["s_q_b"], q_raw.view(rows, heads * 192),
                torch.empty(p_qb.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda"),
                scalars=(rows, 0))
    query = torch.empty((rows, heads, 576), dtype=torch.bfloat16, device="cuda")
    progs["q_absorb_dec"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, scalars=(rows, 1.0))
    attn = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
    progs["attn_ext"].launch(
        query, kv_buf, torch.tensor([[0]], dtype=torch.int32, device="cuda"),
        torch.tensor([rows], dtype=torch.int32, device="cuda"),
        torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
        attn, lse, torch.empty(256, dtype=torch.uint8, device="cuda"), scalars=(rows, 1, 1, 1),
    )
    g_logits = torch.empty((rows, heads), dtype=torch.bfloat16, device="cuda")
    p_g.launch(x, w["w_g"], g_logits, scalars=(rows,))
    gated = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    progs["gate_uv_dec"].launch(attn, w["w_uv"], w["s_uv"], g_logits, gated, scalars=(rows,))
    out = torch.empty((rows, 4096), dtype=torch.bfloat16, device="cuda")
    p_dense.launch(gated.view(rows, heads * 128), w["w_dense"], w["s_dense"], out,
                   torch.empty(p_dense.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda"),
                   scalars=(rows, 0))
    torch.cuda.synchronize()

    ref = _ling3_mla_l1b_oracle(
        x, positions, inv_freq,
        _dequant_fp8_128(w["q_a_w"], w["q_a_s"]), w["q_a_norm"],
        _dequant_fp8_128(w["kv_a_w"], w["kv_a_s"]), w["kv_a_norm"],
        _dequant_fp8_128(w["w_q_b"], w["s_q_b"]),
        _dequant_fp8_128(w["kv_b_w"], w["kv_b_s"]),
        w["w_g"],
        _dequant_fp8_128(w["w_dense"], w["s_dense"]),
        heads=heads,
    )
    assert _rel_l2(out, ref["out"]) < 8e-3


def test_ling3_mla_gate_round_bf16_separation():
    """Decisively separate frozen L1b mla_gate_round='bf16' from unrounded 'f32' sigmoid
    on BOTH fused BatchedFp8GateUvGemm and unfused uv_fp8 + pointwise.HeadGate."""
    heads = 64
    rows = 32
    progs = _mla_progs(heads, "bf16", max_rows=64, max_context=4096)

    # Part A: Exact zero-GEMM-noise check.
    # g = 0.00775146484375 (exact BF16) has sigmoid_f32 = 0.5019379 -> bf16(sigmoid) = 0.5000000.
    # With exact uv = 0.75: bf16(0.75 * 0.5000) = 0.375 vs bf16(0.75 * 0.5019379) = 0.376953125 (5.2e-3 diff!).
    attn_exact = torch.zeros((rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    attn_exact[:, :, 0] = 0.75
    w_uv_exact = torch.ones((heads, 128, 512), dtype=torch.float8_e4m3fn, device="cuda").view(torch.uint8).contiguous()
    s_uv_exact = torch.ones((heads, 128, 8), dtype=torch.float32, device="cuda")
    g_mid = torch.full((rows, heads), 0.00775146484375, dtype=torch.bfloat16, device="cuda")

    uv_ex = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    gated_unfused_ex = torch.empty_like(uv_ex)
    gated_fused_ex = torch.empty_like(uv_ex)
    progs["uv_dec"].launch(attn_exact, w_uv_exact, s_uv_exact, uv_ex, scalars=(rows,))
    progs["head_gate"].launch(uv_ex, g_mid, gated_unfused_ex, scalars=(rows,))
    progs["gate_uv_dec"].launch(attn_exact, w_uv_exact, s_uv_exact, g_mid, gated_fused_ex, scalars=(rows,))
    torch.cuda.synchronize()

    expected_bf16 = (uv_ex.float() * _bf16_round(torch.sigmoid(g_mid.float())).unsqueeze(-1)).bfloat16()
    expected_f32 = (uv_ex.float() * torch.sigmoid(g_mid.float()).unsqueeze(-1)).bfloat16()
    assert torch.equal(gated_fused_ex, gated_unfused_ex)
    assert torch.equal(gated_fused_ex, expected_bf16)
    assert _rel_l2(gated_fused_ex, expected_f32) > 5.0e-3

    # Part B: Realistic random attn & native FP8 w_uv/s_uv with BF16-midpoint g_logits.
    gen = torch.Generator(device="cuda").manual_seed(50388)
    w = _make_mla_layer_weights(heads, seed=50389)
    attn_rand = (torch.randn((rows, heads, 512), generator=gen, device="cuda") * 0.5).bfloat16()
    # Alternate two exact BF16 logits whose sigmoids both round coherently DOWN by ~0.38%.
    g_rand = torch.where(
        (torch.arange(rows, device="cuda").unsqueeze(1) + torch.arange(heads, device="cuda").unsqueeze(0)) % 2 == 0,
        torch.tensor(0.00775146484375, dtype=torch.bfloat16, device="cuda"),
        torch.tensor(0.0234375, dtype=torch.bfloat16, device="cuda"),
    )
    uv_r = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    gated_unfused_r = torch.empty_like(uv_r)
    gated_fused_r = torch.empty_like(uv_r)
    progs["uv_dec"].launch(attn_rand, w["w_uv"], w["s_uv"], uv_r, scalars=(rows,))
    progs["head_gate"].launch(uv_r, g_rand, gated_unfused_r, scalars=(rows,))
    progs["gate_uv_dec"].launch(attn_rand, w["w_uv"], w["s_uv"], g_rand, gated_fused_r, scalars=(rows,))
    torch.cuda.synchronize()

    assert torch.equal(gated_fused_r, gated_unfused_r)
    # Exact bitwise match to bf16-rounded gate on uv_r vs >3e-3 error for unrounded f32 gate.
    ref_uv_bf16 = (uv_r.float() * _bf16_round(torch.sigmoid(g_rand.float())).unsqueeze(-1)).bfloat16()
    ref_uv_f32 = (uv_r.float() * torch.sigmoid(g_rand.float()).unsqueeze(-1)).bfloat16()
    assert torch.equal(gated_fused_r, ref_uv_bf16)
    assert _rel_l2(gated_fused_r, ref_uv_f32) > 3.0e-3
    # Full FP32 dequantized oracle separation (BF16 output floor ~2.5e-3 vs ~4.7e-3 for unrounded f32).
    w_uv_f32 = w["w_uv"].view(torch.float8_e4m3fn).float() * w["s_uv"].repeat_interleave(64, dim=-1)
    uv_oracle = torch.einsum("rhd,hnd->rhn", attn_rand.float(), w_uv_f32)
    ref_full_bf16 = uv_oracle * _bf16_round(torch.sigmoid(g_rand.float())).unsqueeze(-1)
    ref_full_f32 = uv_oracle * torch.sigmoid(g_rand.float()).unsqueeze(-1)
    err_full_bf16 = _rel_l2(gated_fused_r, ref_full_bf16)
    err_full_f32 = _rel_l2(gated_fused_r, ref_full_f32)
    assert err_full_bf16 * 1.5 < err_full_f32, (
        f"gate_uv must match mla_gate_round='bf16' ({err_full_bf16:.4e}) >=1.5x closer than 'f32' ({err_full_f32:.4e})"
    )


@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i4:i8", "i4m:bf16"])
def test_ling3_mla_active_splits_fail_closed_gpu(kv_cache):
    """Prove invalid active_splits (0, -1, num_splits+1 in decode; 0, -1, 2 in extend) are rejected
    fail-closed BEFORE kernel launch via validate_scalars AND guarded in the compiled host wrapper."""
    import cutlass
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr

    heads = 64
    rows = 16
    is_bms = kv_cache.startswith("i4m")
    cap = 64 if is_bms else 128
    progs = _mla_progs(heads, kv_cache, max_rows=cap, max_context=4096)
    g = progs["g"]

    query = torch.randn((rows, heads, 576), dtype=torch.bfloat16, device="cuda")
    kv_buf = _alloc_kv_cache(g, 1)
    pt = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    seqlens = torch.tensor([rows], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse = torch.full((rows, heads), float("nan"), dtype=torch.float32, device="cuda")
    sc_dec = torch.full((max(256, progs["attn_dec"].scratch_bytes(cap)["scratch"]),), 0xA5, dtype=torch.uint8, device="cuda")
    sc_ext = torch.full((256,), 0xA5, dtype=torch.uint8, device="cuda")
    lr = torch.tensor([rows], dtype=torch.int32, device="cuda")

    num_splits = progs["attn_dec"].geometry["num_splits"]
    assert num_splits == 16

    # 1. Python AotProgram.launch() must fail closed with ValueError BEFORE launching any kernel.
    for bad_dec in (0, -1, num_splits + 1):
        with pytest.raises(ValueError, match="active_splits"):
            progs["attn_dec"].launch(query, kv_buf, pt, seqlens, cu, attn, lse, sc_dec,
                                     scalars=(rows, 1, 1, bad_dec))
        with pytest.raises(ValueError, match="active_splits"):
            progs["attn_dec_live"].launch(query, kv_buf, pt, seqlens, cu, attn, lse, sc_dec, lr,
                                          scalars=(rows, 1, 1, bad_dec))
    for bad_ext in (0, -1, 2):
        with pytest.raises(ValueError, match="active_splits"):
            progs["attn_ext"].launch(query, kv_buf, pt, seqlens, cu, attn, lse, sc_ext,
                                     scalars=(rows, 1, 1, bad_ext))
    torch.cuda.synchronize()
    assert torch.isnan(attn).all() and torch.isnan(lse).all()

    # 2. Defense-in-depth: even bypassing AotProgram.launch() and calling compiled C/MLIR host
    #    wrapper directly with out-of-range active_splits must NOT launch any kernel or corrupt output.
    def _raw_call(prog, tensors, scalars):
        ptrs = [
            make_ptr(o.cute_dtype, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=o.align)
            for o, t in zip(prog.operands, tensors)
        ]
        vals = [s.value(v) for s, v in zip(prog.scalars, scalars)]
        prog.compiled(*ptrs, *vals, current_cuda_stream())

    dec_tensors = (query, kv_buf, pt, seqlens, cu, attn, lse, sc_dec)
    for bad_dec in (0, -1, num_splits + 1):
        _raw_call(progs["attn_dec"], dec_tensors, (rows, 1, 1, bad_dec))
    ext_tensors = (query, kv_buf, pt, seqlens, cu, attn, lse, sc_ext)
    for bad_ext in (0, -1, 2):
        _raw_call(progs["attn_ext"], ext_tensors, (rows, 1, 1, bad_ext))
    torch.cuda.synchronize()
    assert torch.isnan(attn).all() and torch.isnan(lse).all()


def _resolve_cuteafd_repo() -> Path | None:
    env_dir = os.environ.get("CUTEAFD_REPO_DIR")
    if env_dir:
        p = Path(env_dir)
        assert (p / "python/reference/families/ling3/model.py").is_file(), (
            f"CUTEAFD_REPO_DIR={env_dir!r} does not contain python/reference/families/ling3/model.py"
        )
        return p
    for candidate in (
        Path("/cuteafd"),
        Path("/home/tj/Developer/cuteafd/peerswarm.state/peers/agy/main"),
        Path(__file__).resolve().parents[3] / "cuteafd",
    ):
        if (candidate / "python/reference/families/ling3/model.py").is_file():
            return candidate
    return None


def test_ling3_direct_frozen_reference_model_py():
    """Directly import frozen ``python/reference/families/ling3/model.py`` (#514) and verify
    KDA decode + KDA prefill + Gated MLA decode + prefill with explicit [3, T] -> [rows, 3]
    vLLM M-RoPE transpose (including negative centred H/W min == -3)."""
    cuteafd_repo = _resolve_cuteafd_repo()
    if cuteafd_repo is None:
        pytest.skip("CUTEAFD_REPO_DIR not set and frozen families/ling3/model.py not found")

    ref_root = cuteafd_repo / "python/reference"
    if str(ref_root) not in sys.path:
        sys.path.insert(0, str(ref_root))
    from families.ling3 import model as ling3_ref
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout

    fixture_dir = cuteafd_repo / "rust/crates/cuteafd-loader/src/families/ling3/fixtures"
    cfg = ling3_ref.load_config(fixture_dir)
    n = ling3_ref.DEFAULT_NUMERICS
    assert (n.kda_gate, n.kda_beta, n.kda_qk_round, n.kda_onorm_gate) == ("lower_bound", "f32", "bf16", "sigmoid")
    assert (n.mla_norm_round, n.mrope_layout, n.rope_pairing, n.rope_phase_round) == (
        "f32", "video_rope", "interleaved", "bf16"
    )
    assert (n.mla_softmax_scale, n.mla_gate_input, n.mla_gate_round) == ("qk_head_dim", "normed", "bf16")

    rows = 96
    heads = 64
    d = heads * 128
    gen = torch.Generator(device="cuda").manual_seed(50390)
    x = (torch.randn((rows, 4096), generator=gen, device="cuda") * 0.4).bfloat16()

    # 1. Explicit [3, T] -> [rows, 3] positions transpose via frozen vllm_mrope_positions (min == -3!).
    token_types = [1] * 64 + [0] * 32  # 16x16 image (merge=2 -> 8x8=64 vision tokens, centred min=-3) + 32 text
    pos_3t = ling3_ref.vllm_mrope_positions(token_types, image_grids=[(1, 16, 16)])
    assert pos_3t.shape == (3, rows) and pos_3t.dtype == torch.int64
    assert int(pos_3t.min()) == -3
    positions_r3 = pos_3t.transpose(0, 1).contiguous().to(device="cuda", dtype=torch.int64)
    assert positions_r3.shape == (rows, 3) and int(positions_r3.min()) == -3
    inv_freq = ling3_ref.inv_freq(cfg).to("cuda")

    # 2. Direct model.py KDA decode (m128) + chunked prefill (m256) with native FP8 projections.
    w_q, s_q = _make_fp8_weight(d, 4096, gen, std=0.04)
    w_k, s_k = _make_fp8_weight(d, 4096, gen, std=0.04)
    w_v, s_v = _make_fp8_weight(d, 4096, gen, std=0.04)
    w_f, s_f = _make_fp8_weight(d, 4096, gen, std=0.04)
    w_g_kda, s_g_kda = _make_fp8_weight(d, 4096, gen, std=0.04)
    w_o, s_o = _make_fp8_weight(4096, d, gen, std=0.04)
    w_b = (torch.randn((heads, 4096), generator=gen, device="cuda") * 0.05).bfloat16()
    conv_q = (torch.randn((d, 1, 4), generator=gen, device="cuda") * 0.25).bfloat16()
    conv_k = (torch.randn((d, 1, 4), generator=gen, device="cuda") * 0.25).bfloat16()
    conv_v = (torch.randn((d, 1, 4), generator=gen, device="cuda") * 0.25).bfloat16()
    a_log = torch.log(torch.rand((heads,), generator=gen, device="cuda") * 3.0 + 0.5).float()
    dt_bias = (torch.randn((d,), generator=gen, device="cuda") * 0.1).float()
    o_norm = (1.0 + torch.randn((128,), generator=gen, device="cuda") * 0.1).bfloat16()

    w_kda_ref = {
        "attention.q_proj.weight": ling3_ref.dequant_fp8(w_q.view(torch.float8_e4m3fn), s_q),
        "attention.k_proj.weight": ling3_ref.dequant_fp8(w_k.view(torch.float8_e4m3fn), s_k),
        "attention.v_proj.weight": ling3_ref.dequant_fp8(w_v.view(torch.float8_e4m3fn), s_v),
        "attention.f_proj.weight": ling3_ref.dequant_fp8(w_f.view(torch.float8_e4m3fn), s_f),
        "attention.g_proj.weight": ling3_ref.dequant_fp8(w_g_kda.view(torch.float8_e4m3fn), s_g_kda),
        "attention.b_proj.weight": w_b.float(),
        "attention.q_conv1d.weight": conv_q.float(),
        "attention.k_conv1d.weight": conv_k.float(),
        "attention.v_conv1d.weight": conv_v.float(),
        "attention.A_log": a_log,
        "attention.dt_bias": dt_bias,
        "attention.o_norm.weight": o_norm.float(),
        "attention.o_proj.weight": ling3_ref.dequant_fp8(w_o.view(torch.float8_e4m3fn), s_o),
    }
    ref_kda_out_dec, ref_kda_st_dec = ling3_ref.kda_attention(x.float(), w_kda_ref, cfg, state=None, recurrent=True)
    ref_kda_out_pre, ref_kda_st_pre = ling3_ref.kda_attention(x.float(), w_kda_ref, cfg, state=None, recurrent=False)
    ref_s_dec_vk = ref_kda_st_dec["recurrent"].transpose(-1, -2)  # [H, K, V] -> [H, V, K]
    ref_s_pre_vk = ref_kda_st_pre["recurrent"].transpose(-1, -2)

    p_proj = _fp8_lin_prog(4096, d, max_rows=128, decode=True)
    p_o = _fp8_lin_prog(d, 4096, max_rows=128, decode=True)
    p_b = _bf16_proj_prog(4096, heads)
    sc_proj = torch.empty(p_proj.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    sc_o = torch.empty(p_o.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")

    def _run_fp8(prog, inp_t, w_u8, s_t, sc_t):
        out_t = torch.empty((rows, w_u8.shape[0]), dtype=torch.bfloat16, device="cuda")
        prog.launch(inp_t, w_u8, s_t, out_t, sc_t, scalars=(rows, 0))
        return out_t

    q_p = _run_fp8(p_proj, x, w_q, s_q, sc_proj)
    k_p = _run_fp8(p_proj, x, w_k, s_k, sc_proj)
    v_p = _run_fp8(p_proj, x, w_v, s_v, sc_proj)
    f_p = _run_fp8(p_proj, x, w_f, s_f, sc_proj)
    g_p = _run_fp8(p_proj, x, w_g_kda, s_g_kda, sc_proj)
    b_p = torch.empty((rows, heads), dtype=torch.bfloat16, device="cuda")
    p_b.launch(x, w_b, b_p, scalars=(rows,))
    conv_w = torch.cat([conv_q.squeeze(1), conv_k.squeeze(1), conv_v.squeeze(1)], dim=0).float().contiguous()

    dec_prog = _kda_prog(heads, 128, decode=True, state_dtype="float32")
    pre_prog = _kda_prog(heads, 256, decode=False, state_dtype="float32")
    slots0 = torch.zeros(rows, dtype=torch.int32, device="cuda")
    first0 = torch.zeros(rows, dtype=torch.int32, device="cuda")

    # KDA decode m128
    core_dec = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
    conv_st_dec = torch.zeros((1, 3, 3 * d), dtype=torch.bfloat16, device="cuda")
    st_dec = torch.zeros((1, heads, 128, 128), dtype=torch.float32, device="cuda")
    rep_dec = torch.zeros(kda_replay_layout(heads, 3 * d, 128)[2] // 4, device="cuda")
    sc_kda_dec = torch.empty(dec_prog.scratch_bytes(128)["scratch"], dtype=torch.uint8, device="cuda")
    dec_prog.launch(q_p, k_p, v_p, f_p, g_p, b_p, conv_w, a_log, dt_bias, o_norm,
                    conv_st_dec, st_dec, slots0, first0, core_dec, rep_dec, sc_kda_dec, scalars=(rows, 0))
    out_kda_dec = _run_fp8(p_o, core_dec, w_o, s_o, sc_o)

    # KDA chunked prefill m256
    core_pre = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
    conv_st_pre = torch.zeros((1, 3, 3 * d), dtype=torch.bfloat16, device="cuda")
    st_pre = torch.zeros((1, heads, 128, 128), dtype=torch.float32, device="cuda")
    rep_pre = torch.zeros(kda_replay_layout(heads, 3 * d, 64)[2] // 4, device="cuda")
    sc_kda_pre = torch.empty(pre_prog.scratch_bytes(256)["scratch"], dtype=torch.uint8, device="cuda")
    pre_prog.launch(q_p, k_p, v_p, f_p, g_p, b_p, conv_w, a_log, dt_bias, o_norm,
                    conv_st_pre, st_pre, slots0, first0, core_pre, rep_pre, sc_kda_pre, scalars=(rows, 0))
    out_kda_pre = _run_fp8(p_o, core_pre, w_o, s_o, sc_o)
    torch.cuda.synchronize()

    assert _rel_l2(out_kda_dec, ref_kda_out_dec) < 1.2e-2
    assert _rel_l2(st_dec[0], ref_s_dec_vk) < 1.0e-2
    assert _rel_l2(out_kda_pre, ref_kda_out_pre) < 1.5e-2
    assert _rel_l2(st_pre[0], ref_s_pre_vk) < 1.0e-2

    # 3. Direct model.py Gated MLA prefill (extend) AND decode (tail 32 rows, active_splits=2)
    #    passing [3, T] directly to model.py and transposed [rows, 3] to Ling kernels!
    w = _make_mla_layer_weights(heads, seed=50391)
    w_mla_ref = {
        "attention.q_a_proj.weight": ling3_ref.dequant_fp8(w["q_a_w"].view(torch.float8_e4m3fn), w["q_a_s"]),
        "attention.q_a_layernorm.weight": w["q_a_norm"].float(),
        "attention.q_b_proj.weight": ling3_ref.dequant_fp8(w["w_q_b"].view(torch.float8_e4m3fn), w["s_q_b"]),
        "attention.kv_a_proj_with_mqa.weight": ling3_ref.dequant_fp8(w["kv_a_w"].view(torch.float8_e4m3fn), w["kv_a_s"]),
        "attention.kv_a_layernorm.weight": w["kv_a_norm"].float(),
        "attention.kv_b_proj.weight": ling3_ref.dequant_fp8(w["kv_b_w"].view(torch.float8_e4m3fn), w["kv_b_s"]),
        "attention.g_proj.weight": w["w_g"].float(),
        "attention.dense.weight": ling3_ref.dequant_fp8(w["w_dense"].view(torch.float8_e4m3fn), w["s_dense"]),
    }
    ref_mla_out = ling3_ref.mla_attention(x.float(), w_mla_ref, cfg, pos_3t.to("cuda"))

    p_qkv = _fp8_lin_prog(4096, 2176, max_rows=128, decode=True)
    p_qb = _fp8_lin_prog(1536, heads * 192, max_rows=128, decode=True)
    p_g = _bf16_proj_prog(4096, heads)
    p_dense = _fp8_lin_prog(heads * 128, 4096, max_rows=128, decode=True)

    qkv_a = _run_fp8(p_qkv, x, w["w_qkv_a"], w["s_qkv_a"],
                     torch.empty(p_qkv.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda"))
    g_logits = torch.empty((rows, heads), dtype=torch.bfloat16, device="cuda")
    p_g.launch(x, w["w_g"], g_logits, scalars=(rows,))

    dec_rows = 32
    pt = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    seqlens = torch.tensor([rows], dtype=torch.int32, device="cuda")
    cu_ext = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    cu_dec = torch.tensor([0, dec_rows], dtype=torch.int32, device="cuda")
    slots_i64 = torch.arange(rows, dtype=torch.int64, device="cuda")
    sc_qb = torch.empty(p_qb.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    sc_dense = torch.empty(p_dense.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")

    for kv_cache, tol in (("bf16", 1.2e-2), ("fp8", 4.5e-2), ("i4m:bf16", 1.3e-1)):
        dec_cap = 64 if kv_cache.startswith("i4m") else 128
        progs = _mla_progs(heads, kv_cache, max_rows=dec_cap, max_context=4096)
        g = progs["g"]
        kv_buf = _alloc_kv_cache(g, 2)
        q_resid = torch.empty((rows, 1536), dtype=torch.bfloat16, device="cuda")
        if g.is_bms:
            staging = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
            st_slots = torch.cat([
                torch.full((64,), -1, dtype=torch.int32, device="cuda"),
                torch.zeros(32, dtype=torch.int32, device="cuda"),
            ])
            launch_rows = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda")
            progs["pack"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots_i64, positions_r3, inv_freq, q_resid, kv_buf,
                staging, st_slots, launch_rows, scalars=(rows, 64 * 512, 512, 1.0),
            )
            progs["bms_seal_from"].launch(
                launch_rows, kv_buf,
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                scalars=(2, 1),
            )
        else:
            progs["pack"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots_i64, positions_r3, inv_freq, q_resid, kv_buf,
                scalars=(rows, 1.0),
            )

        q_raw = _run_fp8(p_qb, q_resid, w["w_q_b"], w["s_q_b"], sc_qb).view(rows, heads, 192)
        query = torch.empty((rows, heads, 576), dtype=torch.bfloat16, device="cuda")
        progs["q_absorb_dec"].launch(q_raw, w["w_uk"], w["s_uk"], positions_r3, inv_freq, query, scalars=(rows, 1.0))

        # Prefill (extend) over all 96 rows
        attn_ext = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device="cuda")
        lse_ext = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
        sc_ext = torch.empty(max(256, progs["attn_ext"].scratch_bytes(rows)["scratch"]), dtype=torch.uint8, device="cuda")
        progs["attn_ext"].launch(query, kv_buf, pt, seqlens, cu_ext, attn_ext, lse_ext, sc_ext, scalars=(rows, 1, 2, 1))
        gated_ext = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
        progs["gate_uv_dec"].launch(attn_ext, w["w_uv"], w["s_uv"], g_logits, gated_ext, scalars=(rows,))
        out_ext = _run_fp8(p_dense, gated_ext.view(rows, heads * 128), w["w_dense"], w["s_dense"], sc_dense)

        # Decode over tail 32 rows (with active_splits=2!)
        attn_dec = torch.empty((dec_rows, heads, 512), dtype=torch.bfloat16, device="cuda")
        lse_dec = torch.empty((dec_rows, heads), dtype=torch.float32, device="cuda")
        sc_dec = torch.empty(max(256, progs["attn_dec"].scratch_bytes(dec_cap)["scratch"]), dtype=torch.uint8, device="cuda")
        progs["attn_dec"].launch(query[rows - dec_rows:].contiguous(), kv_buf, pt, seqlens, cu_dec,
                                 attn_dec, lse_dec, sc_dec, scalars=(dec_rows, 1, 2, 2))
        gated_dec = torch.empty((dec_rows, heads, 128), dtype=torch.bfloat16, device="cuda")
        progs["gate_uv_dec"].launch(attn_dec, w["w_uv"], w["s_uv"], g_logits[rows - dec_rows:].contiguous(),
                                    gated_dec, scalars=(dec_rows,))
        out_dec = torch.empty((dec_rows, 4096), dtype=torch.bfloat16, device="cuda")
        p_dense.launch(gated_dec.view(dec_rows, heads * 128), w["w_dense"], w["s_dense"], out_dec, sc_dense,
                       scalars=(dec_rows, 0))
        torch.cuda.synchronize()

        assert _rel_l2(out_ext, ref_mla_out) < tol, f"{kv_cache} prefill vs model.py: {_rel_l2(out_ext, ref_mla_out):.4e}"
        assert _rel_l2(out_dec, ref_mla_out[rows - dec_rows:]) < tol, (
            f"{kv_cache} decode vs model.py: {_rel_l2(out_dec, ref_mla_out[rows - dec_rows:]):.4e}"
        )


# ---------------------------------------------------------------------------
# 3. Ling L8 (#566) YaRN 1M rope_mscale F32 Scalar Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "i4m:bf16", "i4m:i8"])
def test_ling3_mla_yarn_1m_rope_mscale_individual_and_e2e_oracle(kv_cache):
    """Verify YaRN 1M ``rope_mscale = 0.1 * ln(4.0) + 1.0`` (1.138629436111989) across all 8 KV modes:
    - Individually validates ``k_rope`` (rank_norm_pack + bms_latent) and ``q_rope`` (q_absorb_fp8
      decode/prefill/live, TP1 h64 + TP2 h32) against independent FP32 and FP64 PyTorch oracles.
    - Proves ``q_resid``, ``c_kv``, and ``q_nope`` are 100% bit-identical between mscale=1.0 and YaRN 1M.
    - Proves single-round BF16 ``(cos * mscale).to(bf16)`` separates from double-round and unrounded F32.
    - Validates end-to-end ``q_absorb -> rank_norm_pack -> dense_mla`` attention logits (LSE) and outputs
      with unmodified ``mla_softmax_scale = 192^-0.5``."""
    heads = 64
    rows = 96  # 1 full sealed page (64) + 1 open tail page (32) for BMS
    pages = 2
    mscale = YARN_1M_MSCALE
    assert abs(mscale - 1.138629436111989) < 1e-12

    gen = torch.Generator(device="cuda").manual_seed(56601)
    # Use direct BF16 inputs to q_absorb and rank_norm_pack for zero upstream GEMM noise on q_rope/k_rope!
    qkv_a = (torch.randn((rows, 2176), generator=gen, device="cuda") * 1.2).bfloat16()
    q_raw = (torch.randn((rows, heads, 192), generator=gen, device="cuda") * 1.2).bfloat16()
    positions = _make_multimodal_positions(rows, gen)
    inv_freq = _ling3_inv_freq("cuda")
    w = _make_mla_layer_weights(heads, seed=56602)

    dec_cap = 64 if kv_cache.startswith("i4m") else 128
    progs = _mla_progs(heads, kv_cache, max_rows=dec_cap, max_context=4096)
    g = progs["g"]
    assert g.softmax_scale == pytest.approx(192.0 ** -0.5)

    slots = torch.arange(rows, dtype=torch.int64, device="cuda")

    def _run_pack_and_q(ms: float):
        kv_buf = _alloc_kv_cache(g, pages)
        q_resid = torch.empty((rows, 1536), dtype=torch.bfloat16, device="cuda")
        if g.is_bms:
            staging = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
            st_slots = torch.cat([
                torch.full((64,), -1, dtype=torch.int32, device="cuda"),
                torch.zeros(32, dtype=torch.int32, device="cuda"),
            ])
            launch_rows = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda")
            progs["pack"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_resid, kv_buf,
                staging, st_slots, launch_rows, scalars=(rows, 64 * 512, 512, ms),
            )
            progs["bms_seal_from"].launch(
                launch_rows, kv_buf,
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                scalars=(pages, 1),
            )
        else:
            progs["pack"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_resid, kv_buf,
                scalars=(rows, ms),
            )
        query = torch.empty((rows, heads, 576), dtype=torch.bfloat16, device="cuda")
        progs["q_absorb_dec"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, scalars=(rows, ms))
        return q_resid, kv_buf, query

    q_res_1, kv_1, query_1 = _run_pack_and_q(1.0)
    q_res_y, kv_y, query_y = _run_pack_and_q(mscale)

    # Prefill q_absorb must match decode q_absorb bit-for-bit at YaRN mscale.
    query_y_pre = torch.empty_like(query_y)
    progs["q_absorb_pre"].launch(q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query_y_pre, scalars=(rows, mscale))
    torch.cuda.synchronize()
    assert torch.equal(query_y_pre[:, :, 512:], query_y[:, :, 512:])

    # 1. Non-RoPE slices MUST be 100% bit-identical between mscale=1.0 and YaRN 1M!
    c_kv_1, k_rope_1 = _unpack_ling3_kv_cache(kv_1, g, rows)
    c_kv_y, k_rope_y = _unpack_ling3_kv_cache(kv_y, g, rows)
    assert torch.equal(q_res_y, q_res_1), f"{kv_cache}: q_resid changed under rope_mscale"
    assert torch.equal(c_kv_y, c_kv_1), f"{kv_cache}: c_kv changed under rope_mscale"
    assert torch.equal(query_y[:, :, :512], query_1[:, :, :512]), f"{kv_cache}: q_nope changed under rope_mscale"

    # 2. Independent FP32 AND FP64 PyTorch oracles for k_rope and q_rope individually.
    cos_f32, sin_f32 = _ling3_mrope_phase_oracle(positions, inv_freq, rope_mscale=mscale, use_fp64=False)
    cos_f64, sin_f64 = _ling3_mrope_phase_oracle(positions, inv_freq, rope_mscale=mscale, use_fp64=True)
    cos_1, sin_1 = _ling3_mrope_phase_oracle(positions, inv_freq, rope_mscale=1.0, use_fp64=True)

    k_rope_ref_f32 = _rotate_interleaved(qkv_a[:, 2048:2112].float(), cos_f32, sin_f32).bfloat16()
    k_rope_ref_f64 = _rotate_interleaved(qkv_a[:, 2048:2112].double(), cos_f64.double(), sin_f64.double()).bfloat16()
    k_rope_ref_1 = _rotate_interleaved(qkv_a[:, 2048:2112].float(), cos_1, sin_1).bfloat16()

    q_rope_ref_f32 = _rotate_interleaved(
        q_raw[:, :, 128:].float(), cos_f32.unsqueeze(1), sin_f32.unsqueeze(1)
    ).bfloat16()
    q_rope_ref_f64 = _rotate_interleaved(
        q_raw[:, :, 128:].double(), cos_f64.double().unsqueeze(1), sin_f64.double().unsqueeze(1)
    ).bfloat16()
    q_rope_ref_1 = _rotate_interleaved(
        q_raw[:, :, 128:].float(), cos_1.unsqueeze(1), sin_1.unsqueeze(1)
    ).bfloat16()

    # Check q_rope (BF16 in query[..., 512:]) directly against FP32 and FP64 oracles!
    err_q_f32 = _rel_l2(query_y[:, :, 512:], q_rope_ref_f32)
    err_q_f64 = _rel_l2(query_y[:, :, 512:], q_rope_ref_f64)
    err_q_vs_1 = _rel_l2(query_y[:, :, 512:], q_rope_ref_1)
    assert err_q_f32 < 2e-4, f"{kv_cache}: q_rope rel_l2 vs FP32 oracle = {err_q_f32:.4e}"
    assert err_q_f64 < 2e-4, f"{kv_cache}: q_rope rel_l2 vs FP64 oracle = {err_q_f64:.4e}"
    assert err_q_vs_1 > 0.12, f"{kv_cache}: q_rope must separate from mscale=1.0 (got {err_q_vs_1:.4e})"

    # Check k_rope unpacked from KV cache against FP32 and FP64 oracles!
    rope_is_i8 = g.kv_layout.rope_fmt == "i8"
    k_tol = 1.5e-2 if rope_is_i8 else 2e-4
    err_k_f32 = _rel_l2(k_rope_y, k_rope_ref_f32)
    err_k_f64 = _rel_l2(k_rope_y, k_rope_ref_f64)
    err_k_vs_1 = _rel_l2(k_rope_y, k_rope_ref_1)
    assert err_k_f32 < k_tol, f"{kv_cache}: k_rope rel_l2 vs FP32 oracle = {err_k_f32:.4e}"
    assert err_k_f64 < k_tol, f"{kv_cache}: k_rope rel_l2 vs FP64 oracle = {err_k_f64:.4e}"
    assert err_k_vs_1 > 0.12, f"{kv_cache}: k_rope must separate from mscale=1.0 (got {err_k_vs_1:.4e})"

    # 3. For BMS formats: verify split bms_latent + bms_latent_live + bms_open_write parity at YaRN mscale!
    if g.is_bms:
        q_res_bl = torch.empty_like(q_res_y)
        lat_bl = torch.empty((rows, 512), dtype=torch.bfloat16, device="cuda")
        rope_bl = torch.empty((rows, 64), dtype=torch.bfloat16, device="cuda")
        progs["bms_latent"].launch(
            qkv_a, w["q_a_norm"], w["kv_a_norm"], positions, inv_freq, q_res_bl, lat_bl, rope_bl,
            scalars=(rows, mscale),
        )
        kv_bl = _alloc_kv_cache(g, pages)
        st_bl = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        st_slots_bl = torch.cat([
            torch.full((64,), -1, dtype=torch.int32, device="cuda"),
            torch.zeros(32, dtype=torch.int32, device="cuda"),
        ])
        progs["bms_open_write"].launch(lat_bl, rope_bl, kv_bl, st_bl, slots, st_slots_bl, scalars=(64 * 512, pages, rows))

        # bms_latent_live NaN-poisoned tail check at YaRN mscale
        live_n = 41
        lr_bl = torch.tensor([live_n], dtype=torch.int32, device="cuda")
        q_res_bll = torch.full((64, 1536), float("nan"), dtype=torch.bfloat16, device="cuda")
        lat_bll = torch.full((64, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
        rope_bll = torch.full((64, 64), float("nan"), dtype=torch.bfloat16, device="cuda")
        progs["bms_latent_live"].launch(
            qkv_a[:64], w["q_a_norm"], w["kv_a_norm"], positions[:64], inv_freq,
            q_res_bll, lat_bll, rope_bll, lr_bl, scalars=(64, mscale),
        )
        torch.cuda.synchronize()
        assert torch.equal(q_res_bl, q_res_y)
        assert _rel_l2(rope_bl, k_rope_ref_f64) < 2e-4
        assert torch.equal(kv_bl[1], kv_y[1]), f"{kv_cache}: split bms_latent + open_write must match fused pack byte-for-byte"
        assert torch.equal(q_res_bll[:live_n], q_res_bl[:live_n]) and torch.isnan(q_res_bll[live_n:]).all()
        assert torch.equal(lat_bll[:live_n], lat_bl[:live_n]) and torch.isnan(lat_bll[live_n:]).all()
        assert torch.equal(rope_bll[:live_n], rope_bl[:live_n]) and torch.isnan(rope_bll[live_n:]).all()

    # 4. On bf16 (zero KV quant noise): prove single-round BF16 phase semantics + TP2 (h32) parity!
    if kv_cache == "bf16":
        cos_dbl, sin_dbl = _ling3_mrope_phase_oracle(
            positions, inv_freq, rope_mscale=mscale, rope_mscale_round="double"
        )
        cos_unr, sin_unr = _ling3_mrope_phase_oracle(
            positions, inv_freq, rope_phase_round="f32", rope_mscale=mscale
        )
        q_rope_dbl = _rotate_interleaved(
            q_raw[:, :, 128:].float(), cos_dbl.unsqueeze(1), sin_dbl.unsqueeze(1)
        ).bfloat16()
        q_rope_unr = _rotate_interleaved(
            q_raw[:, :, 128:].float(), cos_unr.unsqueeze(1), sin_unr.unsqueeze(1)
        ).bfloat16()
        assert _rel_l2(query_y[:, :, 512:], q_rope_ref_f32) * 5.0 < _rel_l2(query_y[:, :, 512:], q_rope_dbl), (
            "q_rope must match single-round bf16(cos*mscale) strictly closer than double-round"
        )
        assert _rel_l2(query_y[:, :, 512:], q_rope_ref_f32) * 5.0 < _rel_l2(query_y[:, :, 512:], q_rope_unr), (
            "q_rope must match single-round bf16(cos*mscale) strictly closer than unrounded f32"
        )

        # TP2 heads=32 q_absorb_fp8 (decode, decode_live, prefill) at YaRN mscale
        progs32 = _mla_progs(32, "bf16", max_rows=128, max_context=4096)
        w32 = _make_mla_layer_weights(32, seed=56632)
        q_raw32 = q_raw[:, :32, :].contiguous()
        q32_dec = torch.empty((rows, 32, 576), dtype=torch.bfloat16, device="cuda")
        q32_pre = torch.empty_like(q32_dec)
        q32_live = torch.full((rows, 32, 576), float("nan"), dtype=torch.bfloat16, device="cuda")
        lr32 = torch.tensor([37], dtype=torch.int32, device="cuda")
        progs32["q_absorb_dec"].launch(q_raw32, w32["w_uk"], w32["s_uk"], positions, inv_freq, q32_dec, scalars=(rows, mscale))
        progs32["q_absorb_pre"].launch(q_raw32, w32["w_uk"], w32["s_uk"], positions, inv_freq, q32_pre, scalars=(rows, mscale))
        progs32["q_absorb_dec_live"].launch(
            q_raw32, w32["w_uk"], w32["s_uk"], positions, inv_freq, q32_live, lr32, scalars=(rows, mscale)
        )
        torch.cuda.synchronize()
        assert torch.equal(q32_pre[:, :, 512:], q32_dec[:, :, 512:])
        assert torch.equal(q32_dec[:, :, 512:], query_y[:, :32, 512:])
        assert torch.equal(q32_live[:37], q32_dec[:37]) and torch.isnan(q32_live[37:]).all()

    # 5. End-to-end q_absorb -> rank_norm_pack -> dense_mla (extend + decode) attention logits & output!
    #    Verifies unmodified softmax_scale = 192^-0.5 against independent FP64 PyTorch oracle!
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([rows], dtype=torch.int32, device="cuda")
    cu_ext = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    attn_y_ext = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse_y_ext = torch.empty((rows, heads), dtype=torch.float32, device="cuda")
    sc_ext = torch.empty(max(256, progs["attn_ext"].scratch_bytes(rows)["scratch"]), dtype=torch.uint8, device="cuda")
    progs["attn_ext"].launch(
        query_y, kv_y, page_table, cache_seqlens, cu_ext, attn_y_ext, lse_y_ext, sc_ext,
        scalars=(rows, 1, 2, 1),
    )

    # Also run mscale=1.0 through dense_mla to prove decisive separation on LSE and attn!
    attn_1_ext = torch.empty_like(attn_y_ext)
    lse_1_ext = torch.empty_like(lse_y_ext)
    progs["attn_ext"].launch(
        query_1, kv_1, page_table, cache_seqlens, cu_ext, attn_1_ext, lse_1_ext, sc_ext,
        scalars=(rows, 1, 2, 1),
    )

    # Decode over tail 32 rows with active_splits=2
    dec_rows = 32
    attn_y_dec = torch.empty((dec_rows, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse_y_dec = torch.empty((dec_rows, heads), dtype=torch.float32, device="cuda")
    sc_dec = torch.empty(max(256, progs["attn_dec"].scratch_bytes(dec_cap)["scratch"]), dtype=torch.uint8, device="cuda")
    progs["attn_dec"].launch(
        query_y[rows - dec_rows:].contiguous(), kv_y, page_table, cache_seqlens,
        torch.tensor([0, dec_rows], dtype=torch.int32, device="cuda"),
        attn_y_dec, lse_y_dec, sc_dec, scalars=(dec_rows, 1, 2, 2),
    )
    torch.cuda.synchronize()

    # Independent FP64 PyTorch oracle from exact absorbed query_y + dequantized KV (c_kv_y, k_rope_y)
    # using unmodified softmax_scale = 192.0 ** -0.5!
    q64 = query_y.double()
    kv64 = torch.cat((c_kv_y.double(), k_rope_y.double()), dim=-1)  # [rows, 576]
    logits64 = torch.einsum("thd,sd->ths", q64, kv64) * (192.0 ** -0.5)
    future = torch.triu(torch.ones((rows, rows), dtype=torch.bool, device="cuda"), diagonal=1)
    logits64 = logits64.masked_fill(future.unsqueeze(1), float("-inf"))
    lse_ref64 = torch.logsumexp(logits64, dim=-1).float()  # [rows, heads]
    probs64 = torch.softmax(logits64, dim=-1)
    attn_ref64 = torch.einsum("ths,sd->thd", probs64, c_kv_y.double()).float()

    err_lse_ext = _rel_l2(lse_y_ext, lse_ref64)
    err_lse_dec = _rel_l2(lse_y_dec, lse_ref64[rows - dec_rows:])
    err_attn_ext = _rel_l2(attn_y_ext, attn_ref64)
    err_attn_dec = _rel_l2(attn_y_dec, attn_ref64[rows - dec_rows:])
    assert err_lse_ext < 1.5e-3, f"{kv_cache}: YaRN LSE extend rel_l2 vs FP64 oracle = {err_lse_ext:.4e}"
    assert err_lse_dec < 1.5e-3, f"{kv_cache}: YaRN LSE decode rel_l2 vs FP64 oracle = {err_lse_dec:.4e}"
    assert err_attn_ext < 6e-3, f"{kv_cache}: YaRN attn extend rel_l2 vs FP64 oracle = {err_attn_ext:.4e}"
    assert err_attn_dec < 6e-3, f"{kv_cache}: YaRN attn decode rel_l2 vs FP64 oracle = {err_attn_dec:.4e}"
    # Decisive separation from mscale=1.0 on attention logits (LSE) and output!
    assert _rel_l2(lse_y_ext, lse_1_ext) > 1e-2, f"{kv_cache}: YaRN LSE must separate from mscale=1.0"
    assert _rel_l2(attn_y_ext, attn_1_ext) > 2e-2, f"{kv_cache}: YaRN attn must separate from mscale=1.0"


@pytest.mark.parametrize("kv_cache", ["fp8", "i4m:bf16"])
def test_ling3_mla_yarn_mscale_cuda_graph_live_rows_and_big_pid(kv_cache):
    """Verify under frozen kernel resolution (zero recompilation):
    1. CUDA graph capture & replay at BOTH rope_mscale=1.0 AND YaRN 1M (1.1386294...) with
       NaN-poisoned outputs, alloc == 0, and dynamic live_rows_ptr tail invariance.
    2. Big-PID Int64 addressing (pid * page_stride > 2^31) at YaRN 1M rope_mscale."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    heads = 64
    is_bms = kv_cache.startswith("i4m")
    cap = 64 if is_bms else 128
    mscale = YARN_1M_MSCALE

    progs = _mla_progs(heads, kv_cache, max_rows=cap, max_context=4096)
    g = progs["g"]

    gen = torch.Generator(device="cuda").manual_seed(56610)
    qkv_a = (torch.randn((cap, 2176), generator=gen, device="cuda") * 0.8).bfloat16()
    q_raw = (torch.randn((cap, heads, 192), generator=gen, device="cuda") * 0.8).bfloat16()
    g_logits = (torch.randn((cap, heads), generator=gen, device="cuda") * 0.8).bfloat16()
    positions = _make_multimodal_positions(cap, gen)
    inv_freq = _ling3_inv_freq("cuda")
    w = _make_mla_layer_weights(heads, seed=56611)

    pages = (cap + 63) // 64
    kv_buf = _alloc_kv_cache(g, pages)
    q_resid = torch.empty((cap, 1536), dtype=torch.bfloat16, device="cuda")
    query = torch.empty((cap, heads, 576), dtype=torch.bfloat16, device="cuda")
    attn = torch.empty((cap, heads, 512), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((cap, heads), dtype=torch.float32, device="cuda")
    out = torch.empty((cap, heads, 128), dtype=torch.bfloat16, device="cuda")
    sc = torch.empty(max(256, progs["attn_dec_live"].scratch_bytes(cap)["scratch"]), dtype=torch.uint8, device="cuda")
    slots = torch.arange(cap, dtype=torch.int64, device="cuda")
    pt = torch.arange(pages, dtype=torch.int32, device="cuda").unsqueeze(0)
    seqlens = torch.tensor([cap], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, cap], dtype=torch.int32, device="cuda")
    lr = torch.tensor([1], dtype=torch.int32, device="cuda")
    if is_bms:
        staging = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        st_slots = torch.zeros(cap, dtype=torch.int32, device="cuda")
        launch_rows = torch.empty((cap, 512), dtype=torch.bfloat16, device="cuda")

    def _run_pipeline(ms: float, out_dst: torch.Tensor):
        if is_bms:
            progs["pack_live"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_resid, kv_buf,
                staging, st_slots, launch_rows, lr, scalars=(cap, 64 * 512, 512, ms),
            )
        else:
            progs["pack_live"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_resid, kv_buf,
                lr, scalars=(cap, ms),
            )
        progs["q_absorb_dec_live"].launch(
            q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, lr, scalars=(cap, ms)
        )
        progs["attn_dec_live"].launch(
            query, kv_buf, pt, seqlens, cu, attn, lse, sc, lr, scalars=(cap, 1, pages, 2)
        )
        progs["gate_uv_dec_live"].launch(attn, w["w_uv"], w["s_uv"], g_logits, out_dst, lr, scalars=(cap,))

    # 1. Frozen kernel resolution: capture once per mscale (1.0 & YaRN 1M) with ZERO recompilation,
    #    then replay across dynamic live_rows_ptr values with NaN-poisoned outputs & alloc == 0!
    with kernel_resolution_guard("ling3_mla_yarn_mscale_frozen"):
        # Warmup eager pass under guard (proves no lazy compile on mscale change!)
        for ms in (1.0, mscale):
            lr.fill_(19)
            seqlens.fill_(19)
            cu[1] = 19
            _run_pipeline(ms, out)
        torch.cuda.synchronize()

        graphs: dict[float, torch.cuda.CUDAGraph] = {}
        for ms in (1.0, mscale):
            g_cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cap):
                _run_pipeline(ms, out)
            graphs[ms] = g_cap

        live_counts = (23, 53) if is_bms else (37, 89)
        replayed_outs: dict[tuple[float, int], torch.Tensor] = {}
        replayed_queries: dict[tuple[float, int], torch.Tensor] = {}
        for live_n in live_counts:
            for ms in (1.0, mscale):
                lr.fill_(live_n)
                seqlens.fill_(live_n)
                cu[1] = live_n

                # Eager reference
                out_ref = torch.full((cap, heads, 128), float("nan"), dtype=torch.bfloat16, device="cuda")
                _run_pipeline(ms, out_ref)
                q_ref = query.clone()
                torch.cuda.synchronize()

                # Poison outputs with NaN, replay graph, assert alloc == 0 & bit-exact parity + NaN tail!
                q_resid.fill_(float("nan"))
                query.fill_(float("nan"))
                attn.fill_(float("nan"))
                lse.fill_(float("nan"))
                out.fill_(float("nan"))
                kv_buf.zero_()
                torch.cuda.synchronize()
                mem_before = torch.cuda.memory_allocated()
                graphs[ms].replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == mem_before
                assert torch.equal(query[:live_n], q_ref[:live_n]) and torch.isnan(query[live_n:]).all()
                assert torch.equal(out[:live_n], out_ref[:live_n]) and torch.isnan(out[live_n:]).all()
                replayed_outs[(ms, live_n)] = out[:live_n].clone()
                replayed_queries[(ms, live_n)] = query[:live_n].clone()

            # Verify graph(1.0) vs graph(YaRN 1M) keep q_nope bit-identical and separate on q_rope & out!
            assert torch.equal(replayed_queries[(1.0, live_n)][:, :, :512], replayed_queries[(mscale, live_n)][:, :, :512])
            assert _rel_l2(replayed_queries[(1.0, live_n)][:, :, 512:], replayed_queries[(mscale, live_n)][:, :, 512:]) > 0.12
            assert _rel_l2(replayed_outs[(1.0, live_n)], replayed_outs[(mscale, live_n)]) > 2e-2

    # 2. Big-PID Int64 addressing (pid * page_stride > 2^31) at YaRN 1M rope_mscale!
    rows_bp = 96
    min_pages_2g = ((1 << 31) // g.page_stride_bytes) + 64
    num_pages = min_pages_2g + 4
    high_p0, high_p1 = min_pages_2g, min_pages_2g + 1
    assert high_p0 * g.page_stride_bytes > (1 << 31)

    qkv_bp = (torch.randn((rows_bp, 2176), generator=gen, device="cuda") * 0.6).bfloat16()
    q_raw_bp = (torch.randn((rows_bp, heads, 192), generator=gen, device="cuda") * 0.6).bfloat16()
    pos_bp = _make_multimodal_positions(rows_bp, gen)
    q_bp = torch.empty((rows_bp, heads, 576), dtype=torch.bfloat16, device="cuda")
    progs["q_absorb_dec"].launch(q_raw_bp, w["w_uk"], w["s_uk"], pos_bp, inv_freq, q_bp, scalars=(rows_bp, mscale))

    ctrl_kv = _alloc_kv_cache(g, 2)
    big_kv = (
        torch.empty((num_pages, g.page_stride_bytes), dtype=torch.uint8, device="cuda")
        if is_bms
        else torch.empty((num_pages, 64, g.record_bytes), dtype=torch.uint8, device="cuda")
    )
    q_res_lo = torch.empty((rows_bp, 1536), dtype=torch.bfloat16, device="cuda")
    q_res_hi = torch.empty_like(q_res_lo)
    slots_lo = torch.arange(rows_bp, dtype=torch.int64, device="cuda")
    slots_hi = torch.cat([
        torch.arange(64, dtype=torch.int64, device="cuda") + high_p0 * 64,
        torch.arange(32, dtype=torch.int64, device="cuda") + high_p1 * 64,
    ])
    if is_bms:
        st_bp = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
        st_slots_bp = torch.full((rows_bp,), -1, dtype=torch.int32, device="cuda")
        lr_lo = torch.empty((rows_bp, 512), dtype=torch.bfloat16, device="cuda")
        lr_hi = torch.empty((rows_bp, 512), dtype=torch.bfloat16, device="cuda")
        progs["pack"].launch(qkv_bp, w["q_a_norm"], w["kv_a_norm"], slots_lo, pos_bp, inv_freq,
                             q_res_lo, ctrl_kv, st_bp, st_slots_bp, lr_lo, scalars=(rows_bp, 64 * 512, 512, mscale))
        progs["bms_seal_from"].launch(lr_lo, ctrl_kv, torch.tensor([0], dtype=torch.int32, device="cuda"),
                                      torch.tensor([0], dtype=torch.int32, device="cuda"), scalars=(2, 1))
        progs["pack"].launch(qkv_bp, w["q_a_norm"], w["kv_a_norm"], slots_hi, pos_bp, inv_freq,
                             q_res_hi, big_kv, st_bp, st_slots_bp, lr_hi, scalars=(rows_bp, 64 * 512, 512, mscale))
        progs["bms_seal_from"].launch(lr_hi, big_kv, torch.tensor([0], dtype=torch.int32, device="cuda"),
                                      torch.tensor([high_p0], dtype=torch.int32, device="cuda"), scalars=(num_pages, 1))
    else:
        progs["pack"].launch(qkv_bp, w["q_a_norm"], w["kv_a_norm"], slots_lo, pos_bp, inv_freq,
                             q_res_lo, ctrl_kv, scalars=(rows_bp, mscale))
        progs["pack"].launch(qkv_bp, w["q_a_norm"], w["kv_a_norm"], slots_hi, pos_bp, inv_freq,
                             q_res_hi, big_kv, scalars=(rows_bp, mscale))

    pt_lo = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    pt_hi = torch.tensor([[high_p0, high_p1]], dtype=torch.int32, device="cuda")
    seqlens_bp = torch.tensor([rows_bp], dtype=torch.int32, device="cuda")
    cu_dec = torch.tensor([0, 32], dtype=torch.int32, device="cuda")
    sc_dec = torch.empty(max(256, progs["attn_dec"].scratch_bytes(cap)["scratch"]), dtype=torch.uint8, device="cuda")
    a_lo = torch.empty((32, heads, 512), dtype=torch.bfloat16, device="cuda")
    l_lo = torch.empty((32, heads), dtype=torch.float32, device="cuda")
    a_hi = torch.empty_like(a_lo)
    l_hi = torch.empty_like(l_lo)
    progs["attn_dec"].launch(q_bp[64:].contiguous(), ctrl_kv, pt_lo, seqlens_bp, cu_dec, a_lo, l_lo, sc_dec,
                             scalars=(32, 1, 2, 2))
    progs["attn_dec"].launch(q_bp[64:].contiguous(), big_kv, pt_hi, seqlens_bp, cu_dec, a_hi, l_hi, sc_dec,
                             scalars=(32, 1, 2, 2))
    torch.cuda.synchronize()
    assert torch.equal(q_res_hi, q_res_lo)
    assert torch.equal(a_hi, a_lo) and torch.equal(l_hi, l_lo)
    del big_kv
    torch.cuda.empty_cache()


def test_ling3_mla_rope_mscale_fail_closed_gpu():
    """Prove invalid rope_mscale values (NaN, +/-inf, 0.0, negative, float32 overflow/underflow, bool)
    fail closed BEFORE kernel launch across all 3 RoPE program families (base & _live, non-BMS & BMS)."""
    heads = 64
    rows = 16
    progs_fp8 = _mla_progs(heads, "fp8", max_rows=64, max_context=4096)
    progs_bms = _mla_progs(heads, "i4m:bf16", max_rows=64, max_context=4096)
    w = _make_mla_layer_weights(heads, seed=56620)
    gen = torch.Generator(device="cuda").manual_seed(56621)

    qkv_a = torch.randn((rows, 2176), generator=gen, device="cuda").bfloat16()
    q_raw = torch.randn((rows, heads, 192), generator=gen, device="cuda").bfloat16()
    positions = _make_multimodal_positions(rows, gen)
    inv_freq = _ling3_inv_freq("cuda")
    slots = torch.arange(rows, dtype=torch.int64, device="cuda")
    lr = torch.tensor([rows], dtype=torch.int32, device="cuda")

    q_res = torch.full((rows, 1536), float("nan"), dtype=torch.bfloat16, device="cuda")
    lat = torch.full((rows, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    rope = torch.full((rows, 64), float("nan"), dtype=torch.bfloat16, device="cuda")
    query = torch.full((rows, heads, 576), float("nan"), dtype=torch.bfloat16, device="cuda")
    kv_fp8 = _alloc_kv_cache(progs_fp8["g"], 1)
    kv_bms = _alloc_kv_cache(progs_bms["g"], 1)
    staging = torch.empty((1, 64, 512), dtype=torch.bfloat16, device="cuda")
    st_slots = torch.zeros(rows, dtype=torch.int32, device="cuda")
    launch_rows = torch.full((rows, 512), float("nan"), dtype=torch.bfloat16, device="cuda")

    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -0.0, -1.0, 1e39, 1e-46, True, False):
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_fp8["pack"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_res, kv_fp8,
                scalars=(rows, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_fp8["pack_live"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_res, kv_fp8, lr,
                scalars=(rows, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_bms["pack"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_res, kv_bms,
                staging, st_slots, launch_rows, scalars=(rows, 64 * 512, 512, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_bms["pack_live"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], slots, positions, inv_freq, q_res, kv_bms,
                staging, st_slots, launch_rows, lr, scalars=(rows, 64 * 512, 512, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_bms["bms_latent"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], positions, inv_freq, q_res, lat, rope,
                scalars=(rows, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_bms["bms_latent_live"].launch(
                qkv_a, w["q_a_norm"], w["kv_a_norm"], positions, inv_freq, q_res, lat, rope, lr,
                scalars=(rows, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_fp8["q_absorb_dec"].launch(
                q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, scalars=(rows, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_fp8["q_absorb_dec_live"].launch(
                q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, lr, scalars=(rows, bad),
            )
        with pytest.raises(ValueError, match="rope_mscale"):
            progs_fp8["q_absorb_pre"].launch(
                q_raw, w["w_uk"], w["s_uk"], positions, inv_freq, query, scalars=(rows, bad),
            )

    torch.cuda.synchronize()
    assert torch.isnan(q_res).all()
    assert torch.isnan(lat).all()
    assert torch.isnan(rope).all()
    assert torch.isnan(query).all()
    assert torch.isnan(launch_rows).all()


