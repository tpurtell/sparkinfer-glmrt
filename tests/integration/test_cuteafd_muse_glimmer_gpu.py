"""SM12x GPU qualification suite for Muse-Glimmer D128 (``muse_glimmer``) AOT pipeline (#1085 Part I3).

Covers:
  1. Independent Torch FP32/FP64 numerical oracles across TP1 (32Q/2KV) & TP2 (16Q/1KV):
     - ``compile_muse_glimmer_attn_gate_aot`` (BF16 sigmoid output gate)
     - ``compile_muse_glimmer_qk_norm_rope_aot`` (all 9 full + all 3 SWA KV formats,
       masked ``pos=-1`` / ``kv_slot=-1``, ``rows=0``, FP8/int tail-pad zeroing,
       BMS open-page header zeroing, staging & ``launch_rows`` mirrors, RHT-128)
     - ``muse_glimmer_bms_seal_programs`` (staging & ``launch_rows`` sealers vs Torch byte-exact)
     - ``compile_muse_glimmer_attention_aot`` full (all 9 KV formats: ``bf16``, ``fp8``, ``i8``,
       ``i8:i4``, ``i4``, ``i8:i4m``, ``i4m``, ``i8:i4mr``, ``i4mr``; prefill + per-row split-K
       decode; open vs sealed/mixed BMS pages; RHT sign-coherence & input immutability)
     - ``compile_muse_glimmer_attention_aot`` SWA + ``compile_muse_glimmer_swa_commit_aot``
       (all 3 SWA formats: ``bf16``, ``fp8``, ``i8``; wrap-around across 2048, 2112, 2176,
       and ``2 * ring_rows``; multi-step ``ring`` + ``kv_step``; duplicate-slot suppression)
     - ``dec_k_row_strided`` exact 0-bit identity vs unaliased ``i8`` K widening
  2. Big-PID ``Int64`` tail addressing past ``2^31`` bytes across ``i8:i4m``, ``i8:i4mr``,
     ``i4mr``, ``i8`` (full + SWA), ``bf16``, and ``fp8``.
  3. Strict lossless ``decode == verify`` 0-bit invariance across ``N=1, 4, 17, 64`` and
     ``live_rows=1..64``, single-split (== prefill) & multi-split (up to ``pos=32768``),
     plus fail-loud ``NaN`` when ``splits < row_split_count(pos)``.
  4. CUDA graph capture/replay under frozen kernel resolution (``kernel_resolution_guard``),
     varying ``*live_rows_ptr`` across ``0, 1, 7, 16, 64`` and ``positions`` in-place with
     zero replay allocations and tail-poison integrity.
  5. Compact ``test_sanitizer_*`` targets covering all kernel families & big-PID for
     ``compute-sanitizer --tool memcheck`` and ``--tool synccheck``.
"""
from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention._shared.gqa_bms_rht128 import (
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS,
    GQA_BMS_FORMATS,
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_SEAL_ROWS,
    seal_gqa_bms_page_torch,
    unpack_gqa_bms_page_torch,
    unpack_gqa_record_torch,
)
from b12x.attention._shared.rht128 import (
    rht128_fp32_emulate,
    rht128_seed,
    rht128_sign_words,
    rht128_signs,
)
from b12x.integration.cuteafd import (
    MUSE_GLIMMER,
    MUSE_GLIMMER_TP2,
    MuseGlimmerGeometry,
    muse_glimmer as mg,
)
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

from ..conftest import require_b12x

POISON_BF16 = -91.0
POISON_U8 = 0xA5


# ---------------------------------------------------------------------------
# Independent FP32 / FP64 Torch Oracles & Helpers
# ---------------------------------------------------------------------------


def _make_biased(shape: tuple[int, ...], *, device: torch.device, seed: int) -> torch.Tensor:
    """Create BF16 activations with persistent per-channel bias + 16-token block drift."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows = shape[0]
    rest = shape[1:]
    bias = torch.randn((1, *rest), generator=gen, dtype=torch.float32) * 1.4
    noise = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.45
    num_blk = (rows + 15) // 16
    drift = torch.randn((num_blk, 1, *rest), generator=gen, dtype=torch.float32) * 0.55
    drift = drift.expand(num_blk, 16, *rest).reshape(num_blk * 16, *rest)[:rows]
    return (bias + drift + noise).to(torch.bfloat16).to(device).contiguous()


def _make_rht_signs(layer: int, device: torch.device):
    ks = rht128_signs(128, rht128_seed(layer, "k"))
    vs = rht128_signs(128, rht128_seed(layer, "v"))
    kwds = rht128_sign_words(ks).to(device)
    vwds = rht128_sign_words(vs).to(device)
    return (ks, vs), (kwds, vwds)


def _rot_strided32(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return rht128_fp32_emulate(x.cpu(), signs, layout="strided32").bfloat16()


def _inv_strided32(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return rht128_fp32_emulate(x.cpu(), signs, inverse=True, layout="strided32").bfloat16()


def _assert_oracle_close(
    actual: torch.Tensor,
    oracle: torch.Tensor,
    *,
    label: str,
    cos_min: float = 0.9998,
    rel_l2_max: float = 0.02,
    max_abs_max: float | None = None,
) -> tuple[float, float, float]:
    assert actual.shape == oracle.shape, f"{label}: shape {actual.shape} != {oracle.shape}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in actual"
    assert torch.count_nonzero(actual) > 0, f"{label}: all-zero actual output"
    af = actual.detach().float().cpu().reshape(-1)
    of = oracle.detach().float().cpu().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), of.unsqueeze(0)).item())
    diff = (af - of).abs()
    max_abs = float(diff.max().item())
    rel_l2 = float(diff.norm().item() / max(of.norm().item(), 1e-6))
    assert cos >= cos_min, f"{label}: cos={cos:.6f} < {cos_min} (max_abs={max_abs:.5f}, rel_l2={rel_l2:.5f})"
    assert rel_l2 <= rel_l2_max, f"{label}: rel_l2={rel_l2:.5f} > {rel_l2_max} (cos={cos:.6f}, max_abs={max_abs:.5f})"
    if max_abs_max is not None:
        assert max_abs <= max_abs_max, (
            f"{label}: max_abs={max_abs:.5f} > {max_abs_max} (cos={cos:.6f}, rel_l2={rel_l2:.5f})"
        )
    return cos, max_abs, rel_l2


def _glimmer_qk_norm_rope_oracle(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_query: bool,
    rotary: bool,
    qk_scale: float = MUSE_GLIMMER.qk_scale,
    eps: float = MUSE_GLIMMER.rms_norm_eps,
) -> torch.Tensor:
    """Independent CPU FP32 reference for weightless D128 RMSNorm + Q-scale + split-half RoPE."""
    xf = x.detach().cpu().float()
    pos_c = positions.detach().cpu()
    cos_c = cos.detach().cpu().float()
    sin_c = sin.detach().cpu().float()
    inv = 1.0 / torch.sqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = (xf * inv).bfloat16().float()
    if is_query:
        y = (y * qk_scale).bfloat16().float()
    if not rotary:
        return y.bfloat16()
    out = y.clone()
    for r in range(xf.shape[0]):
        p = int(pos_c[r].item())
        if p < 0:
            continue
        a = y[r, :, :64]
        b = y[r, :, 64:]
        c = cos_c[p][None, :]
        s = sin_c[p][None, :]
        out[r, :, :64] = ((a * c).bfloat16().float() + ((-b) * s).bfloat16().float()).bfloat16().float()
        out[r, :, 64:] = ((b * c).bfloat16().float() + (a * s).bfloat16().float()).bfloat16().float()
    return out.bfloat16()


def _unpack_fp8_records(recs: torch.Tensor, kv_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``[N, record_bytes]`` uint8 Muse-Glimmer FP8 records into BF16 ``(K, V)``."""
    recs_c = recs.detach().cpu().contiguous()
    n = recs_c.shape[0]
    scale_off = 2 * kv_heads * 128
    payload = recs_c[:, :scale_off].contiguous().view(torch.float8_e4m3fn).float().reshape(n, 2, kv_heads, 128)
    scales = recs_c[:, scale_off : scale_off + 2 * kv_heads * 4].contiguous().view(torch.float32).reshape(n, 2, kv_heads, 1)
    k = (payload[:, 0] * scales[:, 0]).bfloat16()
    v = (payload[:, 1] * scales[:, 1]).bfloat16()
    return k, v


def _unpack_records(recs: torch.Tensor, g: MuseGlimmerGeometry, kind: str, kv_cache: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack non-BMS physical records ``[N, rec_width]`` into CPU BF16 ``(K, V)``."""
    base_kv = mg._base_kv(kv_cache)
    recs_c = recs.detach().cpu().contiguous()
    n = recs_c.shape[0]
    if base_kv == "bf16":
        kv = recs_c.view(n, 2, g.kv_heads, 128)
        return kv[:, 0].clone(), kv[:, 1].clone()
    if base_kv == "fp8":
        return _unpack_fp8_records(recs_c, g.kv_heads)
    layout = integer_record_layout(g.kv_heads, 128, 128, base_kv, swa=(kind == "swa"))
    k, v = unpack_gqa_record_torch(recs_c, layout)
    assert v is not None
    return k, v


def _unpack_full_page(kv_pool: torch.Tensor, pid: int, g: MuseGlimmerGeometry, kv_cache: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack one 64-token full-attention physical page ``pid`` into CPU BF16 ``(K, V)``."""
    base_kv = mg._base_kv(kv_cache)
    if base_kv in GQA_BMS_FORMATS:
        layout = integer_record_layout(g.kv_heads, 128, 128, base_kv, swa=False)
        page_bytes = kv_pool[pid].detach().cpu().contiguous()
        k, v = unpack_gqa_bms_page_torch(page_bytes, layout, page_rows=64)
        assert v is not None
        return k, v
    start = pid * 64
    recs = kv_pool[start : start + 64]
    return _unpack_records(recs, g, "full", kv_cache)


def _torch_full_attention_oracle(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    *,
    g: MuseGlimmerGeometry,
    kv_cache: str,
    table_stride: int,
    v_signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent FP64 Torch oracle over unpacked physical full-attention pages (+ optional inv RHT)."""
    q_c = q.detach().cpu()
    pt_c = page_table.detach().cpu().reshape(-1)
    pos_c = positions.detach().cpu()
    rows = q_c.shape[0]
    page_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def get_page(pid: int) -> tuple[torch.Tensor, torch.Tensor]:
        if pid not in page_cache:
            page_cache[pid] = _unpack_full_page(kv_pool, pid, g, kv_cache)
        return page_cache[pid]

    outs = []
    for r in range(rows):
        pos = int(pos_c[r].item())
        if pos < 0:
            outs.append(torch.zeros((g.heads, 128), dtype=torch.bfloat16))
            continue
        n_keys = pos + 1
        n_pages = (n_keys + 63) // 64
        t_base = r * table_stride
        ks, vs = [], []
        for pi in range(n_pages):
            pid = int(pt_c[t_base + pi].item())
            kp, vp = get_page(pid)
            ks.append(kp)
            vs.append(vp)
        k_seq = torch.cat(ks, dim=0)[:n_keys].double()  # [S, kv_heads, 128]
        v_seq = torch.cat(vs, dim=0)[:n_keys].double()
        qr = q_c[r].view(g.kv_heads, g.gqa_ratio, 128).double()
        scores = torch.einsum("hgd,shd->hgs", qr, k_seq) * g.softmax_scale
        probs = torch.softmax(scores, dim=-1)
        out_f64 = torch.einsum("hgs,shd->hgd", probs, v_seq).reshape(g.heads, 128)
        if v_signs is not None:
            out_bf16 = _inv_strided32(out_f64.float(), v_signs)
        else:
            out_bf16 = out_f64.bfloat16()
        outs.append(out_bf16)
    return torch.stack(outs, dim=0)


def _torch_unrot_bf16_full_oracle(
    q: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    *,
    g: MuseGlimmerGeometry,
    table_stride: int,
) -> torch.Tensor:
    """Unrotated BF16 FP64 attention oracle for end-to-end RHT orthogonality verification."""
    q_c = q.detach().cpu()
    k_c = k_pages.detach().cpu()
    v_c = v_pages.detach().cpu()
    pt_c = page_table.detach().cpu().reshape(-1)
    pos_c = positions.detach().cpu()
    outs = []
    for r in range(q_c.shape[0]):
        pos = int(pos_c[r].item())
        if pos < 0:
            outs.append(torch.zeros((g.heads, 128), dtype=torch.bfloat16))
            continue
        n_keys = pos + 1
        n_pages = (n_keys + 63) // 64
        t_base = r * table_stride
        pids = [int(pt_c[t_base + pi].item()) for pi in range(n_pages)]
        k_seq = torch.cat([k_c[p * 64 : (p + 1) * 64] for p in pids], dim=0)[:n_keys].double()
        v_seq = torch.cat([v_c[p * 64 : (p + 1) * 64] for p in pids], dim=0)[:n_keys].double()
        qr = q_c[r].view(g.kv_heads, g.gqa_ratio, 128).double()
        scores = torch.einsum("hgd,shd->hgs", qr, k_seq) * g.softmax_scale
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.einsum("hgs,shd->hgd", probs, v_seq).reshape(g.heads, 128).bfloat16())
    return torch.stack(outs, dim=0)


def _torch_swa_attention_oracle(
    q: torch.Tensor,
    kv_step: torch.Tensor,
    ring: torch.Tensor,
    positions: torch.Tensor,
    ring_slots: torch.Tensor,
    seq_first: torch.Tensor,
    *,
    g: MuseGlimmerGeometry,
    kv_cache: str,
    ring_rows: int,
) -> torch.Tensor:
    """Independent FP64 Torch oracle for sliding-window attention (window=2048, ring + kv_step)."""
    q_c = q.detach().cpu()
    pos_c = positions.detach().cpu()
    rslots_c = ring_slots.detach().cpu()
    sfirst_c = seq_first.detach().cpu()
    step_k, step_v = _unpack_records(kv_step, g, "swa", kv_cache)
    ring_k, ring_v = _unpack_records(ring, g, "swa", kv_cache)
    outs = []
    for r in range(q_c.shape[0]):
        pos = int(pos_c[r].item())
        if pos < 0:
            outs.append(torch.zeros((g.heads, 128), dtype=torch.bfloat16))
            continue
        sf = int(sfirst_c[r].item())
        seq_start = int(pos_c[sf].item())
        ring_base = int(rslots_c[r].item()) - (pos % ring_rows)
        lo = max(0, pos - g.window + 1)
        k_positions = torch.arange(lo, pos + 1, dtype=torch.int64)
        in_step = k_positions >= seq_start
        step_idx = sf + (k_positions - seq_start)
        ring_idx = ring_base + (k_positions % ring_rows)
        safe_step = torch.where(in_step, step_idx, torch.zeros_like(step_idx))
        safe_ring = torch.where(in_step, torch.zeros_like(ring_idx), ring_idx)
        k_seq = torch.where(in_step[:, None, None], step_k[safe_step], ring_k[safe_ring]).double()
        v_seq = torch.where(in_step[:, None, None], step_v[safe_step], ring_v[safe_ring]).double()
        qr = q_c[r].view(g.kv_heads, g.gqa_ratio, 128).double()
        scores = torch.einsum("hgd,shd->hgs", qr, k_seq) * g.softmax_scale
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.einsum("hgs,shd->hgd", probs, v_seq).reshape(g.heads, 128).bfloat16())
    return torch.stack(outs, dim=0)


def _alloc_kv_pool(
    n_pages: int, g: MuseGlimmerGeometry, kv_cache: str, device: torch.device, *, fill: int = POISON_U8
) -> torch.Tensor:
    base_kv = mg._base_kv(kv_cache)
    if base_kv in GQA_BMS_FORMATS:
        return torch.full((n_pages, mg.page_stride_bytes(g, "full", kv_cache)), fill, dtype=torch.uint8, device=device)
    rec_bytes = mg.record_bytes(g, "full", kv_cache)
    if base_kv == "bf16":
        return torch.full((n_pages * 64, rec_bytes // 2), POISON_BF16, dtype=torch.bfloat16, device=device)
    return torch.full((n_pages * 64, rec_bytes), fill, dtype=torch.uint8, device=device)


def _alloc_swa_records(
    n_records: int, g: MuseGlimmerGeometry, kv_cache: str, device: torch.device, *, fill: int = POISON_U8
) -> torch.Tensor:
    rec_bytes = mg.record_bytes(g, "swa", kv_cache)
    if kv_cache == "bf16":
        return torch.full((n_records, rec_bytes // 2), POISON_BF16, dtype=torch.bfloat16, device=device)
    return torch.full((n_records, rec_bytes), fill, dtype=torch.uint8, device=device)


def _launch_qk_norm_rope(
    prog,
    *,
    kv_cache: str,
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_slots: torch.Tensor,
    q_out: torch.Tensor,
    kv_dst: torch.Tensor,
    rows: int,
    staging: torch.Tensor | None = None,
    staging_slots: torch.Tensor | None = None,
    launch_rows: torch.Tensor | None = None,
    staging_slot_stride: int = 0,
    launch_rows_stride: int = 0,
    k_signs: torch.Tensor | None = None,
    v_signs: torch.Tensor | None = None,
    live_rows_ptr: torch.Tensor | None = None,
) -> None:
    base_kv = mg._base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    rotates_k = is_rht and rotated_bms_rotates_k(kv_cache)
    args = [q_raw, k_raw, v, positions, cos, sin, kv_slots, q_out, kv_dst]
    if is_bms:
        args += [staging, staging_slots, launch_rows]
    if rotates_k:
        args.append(k_signs)
    if is_rht:
        args.append(v_signs)
    if live_rows_ptr is not None:
        args.append(live_rows_ptr)
    scalars = (rows, staging_slot_stride, launch_rows_stride) if is_bms else (rows,)
    prog.launch(*args, scalars=scalars)


def _populate_full_kv(
    g: MuseGlimmerGeometry,
    kv_cache: str,
    n_tokens: int,
    n_pages: int,
    device: torch.device,
    *,
    seed: int,
    layer: int = 7,
    seal_pages: tuple[int, ...] = (),
):
    """Populate a full-attention KV pool using the real GPU QK-norm writer (+ BMS sealers)."""
    q_raw = _make_biased((n_tokens, g.heads, 128), device=device, seed=seed)
    k_raw = _make_biased((n_tokens, g.kv_heads, 128), device=device, seed=seed + 1)
    v_raw = _make_biased((n_tokens, g.kv_heads, 128), device=device, seed=seed + 2)
    positions = torch.arange(n_tokens, dtype=torch.int64, device=device)
    cos, sin = mg.rotary_tables(torch.arange(max(n_tokens + 8, 64), dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    kv_slots = torch.arange(n_tokens, dtype=torch.int64, device=device)
    q_out = torch.full((n_tokens, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    kv_pool = _alloc_kv_pool(n_pages, g, kv_cache, device)

    base_kv = mg._base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    (ks, vs), (kwds, vwds) = _make_rht_signs(layer, device)
    writer = mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="full", kv_cache=kv_cache, live_rows=False)

    staging = staging_slots = launch_rows = None
    channels = 0
    if is_bms:
        layout = integer_record_layout(g.kv_heads, 128, 128, base_kv, swa=False)
        channels = integer_bms_channels(layout)
        staging = torch.full((max(n_pages, 1), 64, channels), POISON_BF16, dtype=torch.bfloat16, device=device)
        staging_slots = (kv_slots // 64).to(torch.int32)
        launch_rows = torch.full((n_tokens, channels), POISON_BF16, dtype=torch.bfloat16, device=device)

    _launch_qk_norm_rope(
        writer,
        kv_cache=kv_cache,
        q_raw=q_raw,
        k_raw=k_raw,
        v=v_raw,
        positions=positions,
        cos=cos,
        sin=sin,
        kv_slots=kv_slots,
        q_out=q_out,
        kv_dst=kv_pool,
        rows=n_tokens,
        staging=staging,
        staging_slots=staging_slots,
        launch_rows=launch_rows,
        staging_slot_stride=64 * channels,
        launch_rows_stride=channels,
        k_signs=kwds if (is_rht and rotated_bms_rotates_k(kv_cache)) else None,
        v_signs=vwds if is_rht else None,
    )
    torch.cuda.synchronize()
    kv_open = kv_pool.clone()

    if is_bms and seal_pages:
        seals = mg.muse_glimmer_bms_seal_programs(g)
        prefix = "glimmer" if g.kv_heads == 2 else "glimmer2"
        suffix = "_kv_" + base_kv.replace(":", "_")
        seal_staging = seals[f"{prefix}_bms_seal{suffix}"]()
        seal_lr = seals[f"{prefix}_bms_seal_from{suffix}"]()
        # Seal first listed page via staging sealer, remaining via launch_rows sealer.
        s0 = torch.tensor([seal_pages[0]], dtype=torch.int32, device=device)
        seal_staging.launch(staging, kv_pool, s0, s0, scalars=(64 * channels, n_pages, 1))
        if len(seal_pages) > 1:
            rest = list(seal_pages[1:])
            starts = torch.tensor([p * 64 for p in rest], dtype=torch.int32, device=device)
            pids = torch.tensor(rest, dtype=torch.int32, device=device)
            seal_lr.launch(launch_rows, kv_pool, starts, pids, scalars=(n_pages, len(rest)))
        torch.cuda.synchronize()

    return {
        "q_raw": q_raw,
        "k_raw": k_raw,
        "v_raw": v_raw,
        "q": q_out,
        "kv_open": kv_open,
        "kv_pool": kv_pool,
        "staging": staging,
        "launch_rows": launch_rows,
        "ks": ks,
        "vs": vs,
        "kwds": kwds,
        "vwds": vwds,
        "cos": cos,
        "sin": sin,
    }


# ---------------------------------------------------------------------------
# 1. Elementwise BF16 Sigmoid Attention Output Gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
def test_attn_gate_gpu(g: MuseGlimmerGeometry) -> None:
    device = require_b12x()
    rows = 19
    attn = _make_biased((rows, g.heads, 128), device=device, seed=101 + g.heads)
    gate = _make_biased((rows, g.q_width), device=device, seed=202 + g.heads)
    oracle = (attn.reshape(rows, g.q_width).float() * torch.sigmoid(gate.float()).bfloat16().float()).bfloat16()

    prog = mg.compile_muse_glimmer_attn_gate_aot(g, live_rows=False)
    out = torch.full((rows + 4, g.q_width), POISON_BF16, dtype=torch.bfloat16, device=device)
    prog.launch(attn, gate, out, scalars=(rows,))
    torch.cuda.synchronize()
    assert (out[rows:] == POISON_BF16).all()
    _assert_oracle_close(out[:rows], oracle, label=f"attn_gate_{g.name}", cos_min=0.99999, rel_l2_max=2e-3, max_abs_max=0.05)

    # rows=0 no-op preserves poisoned output.
    out0 = torch.full((4, g.q_width), POISON_BF16, dtype=torch.bfloat16, device=device)
    prog.launch(attn[:4], gate[:4], out0, scalars=(0,))
    torch.cuda.synchronize()
    assert (out0 == POISON_BF16).all()

    # live_rows=True exact match across 0, 1, 7, rows with untouched poison tail.
    prog_live = mg.compile_muse_glimmer_attn_gate_aot(g, live_rows=True)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)
    for lr in (0, 1, 7, rows):
        d_live.fill_(lr)
        out_l = torch.full((rows + 4, g.q_width), POISON_BF16, dtype=torch.bfloat16, device=device)
        prog_live.launch(attn, gate, out_l, d_live, scalars=(rows,))
        torch.cuda.synchronize()
        assert (out_l[lr:] == POISON_BF16).all()
        if lr > 0:
            assert torch.equal(out_l[:lr].view(torch.uint16), out[:lr].view(torch.uint16))


# ---------------------------------------------------------------------------
# 2. QK-Norm + Q Scale (3.87) + RoPE/NoPE + KV Writer + BMS Page Sealers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kind,kv_cache", [
    ("swa", "bf16"), ("swa", "fp8"), ("swa", "i8"),
    ("full", "bf16"), ("full", "fp8"), ("full", "i8"), ("full", "i8:i4"), ("full", "i4"),
    ("full", "i8:i4m"), ("full", "i4m"), ("full", "i8:i4mr"), ("full", "i4mr"),
])
def test_qk_norm_rope_and_bms_seal_gpu(g: MuseGlimmerGeometry, kind: str, kv_cache: str) -> None:
    device = require_b12x()
    base_kv = mg._base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    rotates_k = is_rht and rotated_bms_rotates_k(kv_cache)
    rotary = kind == "swa"

    # Include full 64-token page (rows 0..63), masked position=-1 (row 64), and masked kv_slot=-1 (row 65).
    rows = 66
    n_pages = 2
    q_raw = _make_biased((rows, g.heads, 128), device=device, seed=300 + g.heads)
    k_raw = _make_biased((rows, g.kv_heads, 128), device=device, seed=400 + g.heads)
    v_raw = _make_biased((rows, g.kv_heads, 128), device=device, seed=500 + g.heads)
    positions = torch.arange(rows, dtype=torch.int64, device=device)
    positions[64] = -1  # masked position: SWA must leave unrotated!
    cos, sin = mg.rotary_tables(torch.arange(rows + 16, dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    kv_slots = torch.arange(rows, dtype=torch.int64, device=device)
    kv_slots[65] = -1  # masked kv_slot: must NOT write kv_dst!

    q_out = torch.full((rows + 3, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    kv_dst = (
        _alloc_kv_pool(n_pages, g, kv_cache, device)
        if kind == "full"
        else _alloc_swa_records(n_pages * 64, g, kv_cache, device)
    )
    kv_before = kv_dst.clone()

    (ks, vs), (kwds, vwds) = _make_rht_signs(11 + g.kv_heads, device)
    staging = staging_slots = launch_rows = None
    channels = 0
    if is_bms:
        layout = integer_record_layout(g.kv_heads, 128, 128, base_kv, swa=False)
        channels = integer_bms_channels(layout)
        staging = torch.full((2, 64, channels), POISON_BF16, dtype=torch.bfloat16, device=device)
        staging_slots = torch.full((rows,), -1, dtype=torch.int32, device=device)
        staging_slots[:64] = 0
        # Row 64 has staging_slot == -1 (must NOT touch staging[1]); row 65 has kv_slot == -1.
        launch_rows = torch.full((rows + 3, channels), POISON_BF16, dtype=torch.bfloat16, device=device)

    prog = mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind=kind, kv_cache=kv_cache, live_rows=False)
    _launch_qk_norm_rope(
        prog,
        kv_cache=kv_cache,
        q_raw=q_raw,
        k_raw=k_raw,
        v=v_raw,
        positions=positions,
        cos=cos,
        sin=sin,
        kv_slots=kv_slots,
        q_out=q_out,
        kv_dst=kv_dst,
        rows=rows,
        staging=staging,
        staging_slots=staging_slots,
        launch_rows=launch_rows,
        staging_slot_stride=64 * channels,
        launch_rows_stride=channels,
        k_signs=kwds if rotates_k else None,
        v_signs=vwds if is_rht else None,
    )
    torch.cuda.synchronize()

    # Check tail poison untouched & masked kv_slot=-1 record untouched.
    assert (q_out[rows:] == POISON_BF16).all()
    if is_bms:
        page_layout = integer_page_layout(g.kv_heads, 128, 128, base_kv, page_rows=64, swa=False)
        # Page 0 wrote slot 0 -> BMS headers MUST be zeroed!
        hdr_off = page_layout.headers_offset
        hdr_end = hdr_off + page_layout.headers_per_page * page_layout.header_bytes
        assert (kv_dst[0, hdr_off:hdr_end] == 0).all(), f"{kv_cache}: page 0 BMS headers not zeroed"
        # Row 65 had kv_slot=-1 -> page 1 record 1 must remain poison!
        rec_b = mg.record_bytes(g, "full", kv_cache)
        assert torch.equal(kv_dst[1, rec_b : 2 * rec_b], kv_before[1, rec_b : 2 * rec_b])
        assert (staging[1] == POISON_BF16).all()
        assert (launch_rows[rows:] == POISON_BF16).all()
        assert (launch_rows[65] == POISON_BF16).all()
    else:
        assert torch.equal(kv_dst[65], kv_before[65])

    # FP8 TP2 tail padding bytes must be deterministically zeroed.
    if base_kv == "fp8":
        used = 2 * g.kv_heads * (128 + 4)
        stride = mg.record_bytes(g, kind, "fp8")
        if stride > used:
            assert (kv_dst[:65, used:] == 0).all(), "FP8 tail padding not zeroed"

    # Q oracle verification (including pos=-1 unrotated check on SWA and forward RHT on i4mr).
    q_ref = _glimmer_qk_norm_rope_oracle(q_raw, positions, cos, sin, is_query=True, rotary=rotary)
    if rotates_k:
        q_ref = _rot_strided32(q_ref, ks)
    _assert_oracle_close(q_out[:rows], q_ref, label=f"qknorm_q_{g.name}_{kind}_{kv_cache}", cos_min=0.99995, rel_l2_max=5e-3)
    if rotary:
        q_nope_64 = _glimmer_qk_norm_rope_oracle(q_raw[64:65], positions[64:65], cos, sin, is_query=True, rotary=False)
        _assert_oracle_close(q_out[64:65], q_nope_64, label=f"qknorm_pos_neg1_{g.name}_{kv_cache}", cos_min=0.99999, rel_l2_max=1e-3)

    # K/V oracle verification on rows 0..63.
    k_ref = _glimmer_qk_norm_rope_oracle(k_raw[:64], positions[:64], cos, sin, is_query=False, rotary=rotary)
    v_ref = v_raw[:64].detach().cpu()
    if rotates_k:
        k_ref = _rot_strided32(k_ref, ks)
    if is_rht:
        v_ref = _rot_strided32(v_ref, vs)

    if is_bms:
        k_dec, v_dec = _unpack_full_page(kv_dst, 0, g, kv_cache)
    else:
        k_dec, v_dec = _unpack_records(kv_dst[:64], g, kind, kv_cache)

    k_cos_min = 0.9999 if base_kv == "bf16" else (0.996 if base_kv in ("fp8", "i8", "i8:i4", "i8:i4m") else 0.985)
    v_cos_min = 0.9999 if base_kv == "bf16" else (0.996 if base_kv in ("fp8", "i8") else 0.985)
    _assert_oracle_close(k_dec, k_ref, label=f"qknorm_k_{g.name}_{kind}_{kv_cache}", cos_min=k_cos_min, rel_l2_max=0.18)
    _assert_oracle_close(v_dec, v_ref, label=f"qknorm_v_{g.name}_{kind}_{kv_cache}", cos_min=v_cos_min, rel_l2_max=0.18)

    # BMS staging/launch_rows bit-exact mirror + sealer byte-exact verification vs Torch oracle!
    if is_bms:
        layout = integer_record_layout(g.kv_heads, 128, 128, base_kv, swa=False)
        k_is_bms = layout.k_fmt == "i4m"
        expected_mirror = (
            torch.cat((k_ref.reshape(64, -1), v_ref.reshape(64, -1)), dim=-1)
            if k_is_bms
            else v_ref.reshape(64, -1)
        )
        _assert_oracle_close(
            staging[0], expected_mirror, label=f"bms_staging_{g.name}_{kv_cache}", cos_min=0.99998, rel_l2_max=3e-3
        )
        assert torch.equal(staging[0].view(torch.uint16), launch_rows[:64].view(torch.uint16))

        # Test launch_rows_stride == 0 leaves launch_rows untouched.
        lr_poison = torch.full((rows, channels), POISON_BF16, dtype=torch.bfloat16, device=device)
        _launch_qk_norm_rope(
            prog,
            kv_cache=kv_cache,
            q_raw=q_raw,
            k_raw=k_raw,
            v=v_raw,
            positions=positions,
            cos=cos,
            sin=sin,
            kv_slots=kv_slots,
            q_out=q_out,
            kv_dst=kv_dst,
            rows=rows,
            staging=staging,
            staging_slots=staging_slots,
            launch_rows=lr_poison,
            staging_slot_stride=64 * channels,
            launch_rows_stride=0,
            k_signs=kwds if rotates_k else None,
            v_signs=vwds if is_rht else None,
        )
        torch.cuda.synchronize()
        assert (lr_poison == POISON_BF16).all()

        # Seal page 0 via staging sealer & page 1 via launch_rows sealer -> byte-identical to Torch oracle!
        seals = mg.muse_glimmer_bms_seal_programs(g)
        prefix = "glimmer" if g.kv_heads == 2 else "glimmer2"
        suffix = "_kv_" + base_kv.replace(":", "_")
        seal_staging = seals[f"{prefix}_bms_seal{suffix}"]()
        seal_lr = seals[f"{prefix}_bms_seal_from{suffix}"]()

        pool_s = kv_dst.clone()
        pool_l = kv_dst.clone()
        # Copy open page 0 into page 1 so non-BMS K plane (for i8:i4m) matches on both pages.
        pool_l[1].copy_(pool_l[0])
        s0 = torch.tensor([0], dtype=torch.int32, device=device)
        p1 = torch.tensor([1], dtype=torch.int32, device=device)
        seal_staging.launch(staging, pool_s, s0, s0, scalars=(64 * channels, n_pages, 1))
        seal_lr.launch(launch_rows, pool_l, s0, p1, scalars=(n_pages, 1))
        torch.cuda.synchronize()
        assert torch.equal(pool_s[0], pool_l[1]), f"{g.name}/{kv_cache}: staging vs launch_rows sealer mismatch"

        # Compare against independent seal_gqa_bms_page_torch using exact BF16 inputs that were staged!
        k_stage_in = (
            staging[0, :, : g.kv_heads * 128].detach().cpu().reshape(64, g.kv_heads, 128)
            if k_is_bms
            else k_dec
        )
        v_stage_in = (
            staging[0, :, g.kv_heads * 128 :].detach().cpu().reshape(64, g.kv_heads, 128)
            if k_is_bms
            else staging[0].detach().cpu().reshape(64, g.kv_heads, 128)
        )
        torch_sealed = seal_gqa_bms_page_torch(k_stage_in, v_stage_in, layout)
        if k_is_bms:
            assert torch.equal(pool_s[0].cpu(), torch_sealed), f"{g.name}/{kv_cache}: GPU seal != Torch oracle"
        else:
            # For i8:i4m, sealer only overwrites V payload/meta + V headers; check those exact bytes!
            # Compare unpacked K & V + header bytes directly.
            assert torch.equal(pool_s[0, hdr_off:hdr_end].cpu(), torch_sealed[hdr_off:hdr_end])
            ks_gpu, vs_gpu = unpack_gqa_bms_page_torch(pool_s[0].cpu(), layout, page_rows=64)
            ks_ref, vs_ref = unpack_gqa_bms_page_torch(torch_sealed, layout, page_rows=64)
            assert torch.equal(vs_gpu, vs_ref)
            _assert_oracle_close(ks_gpu, ks_ref, label=f"seal_k_{g.name}_{kv_cache}", cos_min=0.9999, rel_l2_max=1e-2)

    # rows=0 no-op leaves poisoned output buffers untouched.
    q0 = torch.full((4, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    kv0 = _alloc_kv_pool(1, g, kv_cache, device) if kind == "full" else _alloc_swa_records(4, g, kv_cache, device)
    kv0_before = kv0.clone()
    _launch_qk_norm_rope(
        prog,
        kv_cache=kv_cache,
        q_raw=q_raw[:4],
        k_raw=k_raw[:4],
        v=v_raw[:4],
        positions=positions[:4],
        cos=cos,
        sin=sin,
        kv_slots=kv_slots[:4],
        q_out=q0,
        kv_dst=kv0,
        rows=0,
        staging=staging,
        staging_slots=staging_slots[:4] if staging_slots is not None else None,
        launch_rows=launch_rows[:4] if launch_rows is not None else None,
        staging_slot_stride=64 * channels,
        launch_rows_stride=channels,
        k_signs=kwds if rotates_k else None,
        v_signs=vwds if is_rht else None,
    )
    torch.cuda.synchronize()
    assert (q0 == POISON_BF16).all()
    assert torch.equal(kv0, kv0_before)


# ---------------------------------------------------------------------------
# 3. Full Attention Numerical Oracles — ALL 9 KV Formats (TP1 & TP2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kv_cache", mg.FULL_KV_FORMATS)
def test_full_attention_all_9_formats_gpu(g: MuseGlimmerGeometry, kv_cache: str) -> None:
    device = require_b12x()
    base_kv = mg._base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS

    n_pages, n_tokens = 4, 212  # pages 0..2 full (64 tok), page 3 partial (20 tok)
    pop = _populate_full_kv(
        g, kv_cache, n_tokens, n_pages, device,
        seed=1000 + g.heads, layer=13 + g.kv_heads, seal_pages=(0, 1, 2) if is_bms else (),
    )

    pre = mg.compile_muse_glimmer_attention_aot(g, kind="full", route="prefill", max_rows=256, kv_cache=kv_cache)
    dec = mg.compile_muse_glimmer_attention_aot(
        g, kind="full", route="decode", max_rows=64, kv_cache=kv_cache, max_splits=32, split_chunk=1024
    )
    pre_scratch = torch.empty(pre.scratch_bytes(256)["scratch"], dtype=torch.uint8, device=device)
    dec_scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)

    # Build a 33-page table wrapping pages 0..2 (2112 tokens) so we test BOTH 1-split AND multi-split!
    table_long = torch.tensor([[i % 3 for i in range(33)]], dtype=torch.int32, device=device)
    table_4 = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)

    # Prefill queries: 21 rows (positions 191..211) + 1 masked row (pos=-1) + 3 poisoned tail rows.
    pre_pos = torch.cat([torch.arange(191, 212, dtype=torch.int64, device=device), torch.tensor([-1], dtype=torch.int64, device=device)])
    pre_q = torch.cat([pop["q"][191:212], pop["q"][:1]], dim=0).contiguous()
    pre_q_before = pre_q.clone()

    # Decode queries: single-split (0, 63, 64, 191, 211) + multi-split (1024, 2048 via table_long) + masked (-1).
    dec_pos_short = torch.tensor([0, 31, 63, 64, 127, 191, 192, 211, -1], dtype=torch.int64, device=device)
    dec_q_short = torch.cat([pop["q"][dec_pos_short[:-1]], pop["q"][:1]], dim=0).contiguous()
    dec_pos_long = torch.tensor([1023, 1024, 2047, 2048, -1], dtype=torch.int64, device=device)
    dec_q_long = pop["q"][: len(dec_pos_long)].contiguous()

    # Test BOTH open-only AND mixed sealed+open pools for BMS formats!
    pools = [("open", pop["kv_open"]), ("sealed_mixed", pop["kv_pool"])] if is_bms else [("pool", pop["kv_pool"])]

    for pool_label, pool in pools:
        # 1) Prefill oracle check
        out_pre = torch.full((len(pre_pos) + 3, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        p_args = [pre_q, pool, pre_pos, table_4, out_pre, pre_scratch] + ([pop["vwds"]] if is_rht else [])
        pre.launch(*p_args, scalars=(len(pre_pos), 0))
        torch.cuda.synchronize()
        assert torch.equal(pre_q, pre_q_before), "prefill mutated q input"
        assert (out_pre[len(pre_pos) :] == POISON_BF16).all(), "prefill clobbered tail poison"
        assert (out_pre[len(pre_pos) - 1] == 0).all(), "prefill pos=-1 row not zero"
        oracle_pre = _torch_full_attention_oracle(
            pre_q[:-1], pool, table_4, pre_pos[:-1], g=g, kv_cache=kv_cache, table_stride=0,
            v_signs=pop["vs"] if is_rht else None,
        )
        _assert_oracle_close(
            out_pre[: len(pre_pos) - 1], oracle_pre,
            label=f"full_pre_{g.name}_{kv_cache}_{pool_label}", cos_min=0.9995, rel_l2_max=0.025,
        )

        # 2) Decode single-split oracle check (must ALSO be 0-bit identical to prefill!)
        out_dec_s = torch.full((len(dec_pos_short) + 3, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        d_args_s = [dec_q_short, pool, dec_pos_short, table_4, out_dec_s, dec_scratch] + ([pop["vwds"]] if is_rht else [])
        dec.launch(*d_args_s, scalars=(len(dec_pos_short), 0, 32))
        torch.cuda.synchronize()
        assert (out_dec_s[len(dec_pos_short) :] == POISON_BF16).all()
        assert (out_dec_s[len(dec_pos_short) - 1] == 0).all()
        oracle_dec_s = _torch_full_attention_oracle(
            dec_q_short[:-1], pool, table_4, dec_pos_short[:-1], g=g, kv_cache=kv_cache, table_stride=0,
            v_signs=pop["vs"] if is_rht else None,
        )
        _assert_oracle_close(
            out_dec_s[: len(dec_pos_short) - 1], oracle_dec_s,
            label=f"full_dec_short_{g.name}_{kv_cache}_{pool_label}", cos_min=0.9995, rel_l2_max=0.025,
        )

        # 3) Decode multi-split (pos=1023, 1024, 2047, 2048 -> 1, 2, 2, 3 splits) oracle check!
        out_dec_l = torch.full((len(dec_pos_long) + 3, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        d_args_l = [dec_q_long, pool, dec_pos_long, table_long, out_dec_l, dec_scratch] + ([pop["vwds"]] if is_rht else [])
        dec.launch(*d_args_l, scalars=(len(dec_pos_long), 0, 32))
        torch.cuda.synchronize()
        assert (out_dec_l[len(dec_pos_long) :] == POISON_BF16).all()
        assert (out_dec_l[len(dec_pos_long) - 1] == 0).all()
        oracle_dec_l = _torch_full_attention_oracle(
            dec_q_long[:-1], pool, table_long, dec_pos_long[:-1], g=g, kv_cache=kv_cache, table_stride=0,
            v_signs=pop["vs"] if is_rht else None,
        )
        _assert_oracle_close(
            out_dec_l[: len(dec_pos_long) - 1], oracle_dec_l,
            label=f"full_dec_multisplit_{g.name}_{kv_cache}_{pool_label}", cos_min=0.9995, rel_l2_max=0.025,
        )

    # 4) End-to-end RHT orthogonality vs unrotated BF16 oracle + wrong-sign rejection!
    if is_rht:
        q_unrot = _glimmer_qk_norm_rope_oracle(pop["q_raw"], torch.arange(n_tokens), pop["cos"], pop["sin"], is_query=True, rotary=False)
        k_unrot = _glimmer_qk_norm_rope_oracle(pop["k_raw"], torch.arange(n_tokens), pop["cos"], pop["sin"], is_query=False, rotary=False)
        bf16_ref = _torch_unrot_bf16_full_oracle(
            q_unrot[dec_pos_short[:-1].cpu()], k_unrot, pop["v_raw"].cpu(), table_4, dec_pos_short[:-1], g=g, table_stride=0,
        )
        _assert_oracle_close(
            out_dec_s[: len(dec_pos_short) - 1], bf16_ref,
            label=f"rht_vs_bf16_{g.name}_{kv_cache}", cos_min=0.985, rel_l2_max=0.18,
        )
        _, (_, vwds_wrong) = _make_rht_signs(99 + g.kv_heads, device)
        out_bad = torch.full((len(dec_pos_short), g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        dec.launch(dec_q_short, pop["kv_pool"], dec_pos_short, table_4, out_bad, dec_scratch, vwds_wrong, scalars=(len(dec_pos_short), 0, 32))
        torch.cuda.synchronize()
        bad_cos = float(F.cosine_similarity(out_bad[:-1].float().cpu().reshape(1, -1), bf16_ref.float().reshape(1, -1)).item())
        assert bad_cos < 0.5, f"{g.name}/{kv_cache}: wrong v_signs unexpectedly close (cos={bad_cos:.4f})"

    # 5) rows=0 no-op preserves poisoned output.
    out0 = torch.full((4, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    pre.launch(*([pre_q[:4], pop["kv_pool"], pre_pos[:4], table_4, out0, pre_scratch] + ([pop["vwds"]] if is_rht else [])), scalars=(0, 0))
    dec.launch(*([dec_q_short[:4], pop["kv_pool"], dec_pos_short[:4], table_4, out0, dec_scratch] + ([pop["vwds"]] if is_rht else [])), scalars=(0, 0, 32))
    torch.cuda.synchronize()
    assert (out0 == POISON_BF16).all()


# ---------------------------------------------------------------------------
# 4. SWA Attention & Ring Commit — ALL 3 SWA Formats + Wrap-Around Past 2*ring_rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kv_cache", mg.SWA_KV_FORMATS)
@pytest.mark.parametrize("ring_rows", [2112, 2176])
def test_swa_attention_and_commit_all_3_formats_gpu(g: MuseGlimmerGeometry, kv_cache: str, ring_rows: int) -> None:
    device = require_b12x()
    writer = mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="swa", kv_cache=kv_cache, live_rows=False)
    commit = mg.compile_muse_glimmer_swa_commit_aot(g, max_rows=4500, ring_rows=ring_rows, kv_cache=kv_cache)
    pre = mg.compile_muse_glimmer_attention_aot(
        g, kind="swa", route="prefill", max_rows=64, ring_rows=ring_rows, kv_cache=kv_cache
    )
    dec = mg.compile_muse_glimmer_attention_aot(
        g, kind="swa", route="decode", max_rows=64, ring_rows=ring_rows, kv_cache=kv_cache,
        max_splits=32, split_chunk=1024,
    )
    assert dec.geometry["max_splits"] == 2

    # Build a 2-sequence ring where seq 0 has wrapped past 2*ring_rows!
    # Total timeline length = 2*ring_rows + 40; commit prefix [0 .. 2*ring_rows + 23], then query step [2*ring_rows + 24 .. +39].
    total_len = 2 * ring_rows + 40
    step_start = 2 * ring_rows + 24
    step_len = total_len - step_start  # 16 tokens in kv_step; history [pos-2047 .. step_start-1] lives in ring!

    q_raw = _make_biased((total_len, g.heads, 128), device=device, seed=2000 + g.heads)
    k_raw = _make_biased((total_len, g.kv_heads, 128), device=device, seed=2100 + g.heads)
    v_raw = _make_biased((total_len, g.kv_heads, 128), device=device, seed=2200 + g.heads)
    cos, sin = mg.rotary_tables(torch.arange(total_len + 8, dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    all_pos = torch.arange(total_len, dtype=torch.int64, device=device)
    all_slots = torch.arange(total_len, dtype=torch.int64, device=device)
    q_all = torch.empty((total_len, g.heads, 128), dtype=torch.bfloat16, device=device)
    kv_all = _alloc_swa_records(total_len, g, kv_cache, device)
    writer.launch(q_raw, k_raw, v_raw, all_pos, cos, sin, all_slots, q_all, kv_all, scalars=(total_len,))
    torch.cuda.synchronize()

    # Commit the entire prefix [0 .. step_start - 1] into ring slot 0 in ONE commit call!
    # Because step_start > 2*ring_rows, this ALSO tests MimoRingCommit's duplicate-slot suppression
    # (row + ring_rows in same step with same seq_first wins cleanly over earlier writes)!
    n_rings = 2
    ring = _alloc_swa_records(n_rings * ring_rows, g, kv_cache, device)
    prefix_slots = (torch.arange(step_start, dtype=torch.int64, device=device) % ring_rows)
    prefix_sf = torch.zeros(step_start, dtype=torch.int32, device=device)
    commit.launch(kv_all[:step_start], ring, prefix_slots, prefix_sf, scalars=(step_start,))
    torch.cuda.synchronize()

    # Verify every slot in ring 0 holds the LAST committed token mapping to that slot!
    expected_last = torch.tensor(
        [s + ((step_start - 1 - s) // ring_rows) * ring_rows for s in range(ring_rows)],
        dtype=torch.int64,
    )
    assert torch.equal(ring[:ring_rows].cpu(), kv_all.cpu()[expected_last]), (
        f"ring commit wrap mismatch (ring_rows={ring_rows})"
    )

    # Also test negative ring_slot=-1 skip & rows=0 no-op on ring 1.
    ring1_before = ring[ring_rows:].clone()
    skip_slots = torch.full((4,), -1, dtype=torch.int64, device=device)
    skip_sf = torch.zeros(4, dtype=torch.int32, device=device)
    commit.launch(kv_all[:4], ring, skip_slots, skip_sf, scalars=(4,))
    commit.launch(kv_all[:4], ring, torch.arange(ring_rows, ring_rows + 4, dtype=torch.int64, device=device), skip_sf, scalars=(0,))
    torch.cuda.synchronize()
    assert torch.equal(ring[ring_rows:], ring1_before)

    # Now build a mixed multi-sequence query batch hitting ALL critical wrap boundaries:
    # - Seq 0 (ring 0): 16 step tokens spanning [2*ring_rows+24 .. 2*ring_rows+39] (reads ring wrapped across 2*ring_rows + kv_step!)
    # - Seq 1 (ring 1): populate ring 1 up to 2175, then query pos in {0, 63, 2047, 2048, 2111, 2112, 2175, 2176}
    #   by committing sub-prefixes sequentially!
    # First test Seq 0 multi-token step + masked row pos=-1:
    step_q = torch.cat([q_all[step_start:total_len], q_all[:1]], dim=0).contiguous()
    step_kv = torch.cat([kv_all[step_start:total_len], kv_all[:1]], dim=0).contiguous()
    step_pos = torch.cat([torch.arange(step_start, total_len, dtype=torch.int64, device=device), torch.tensor([-1], dtype=torch.int64, device=device)])
    step_rslots = torch.cat([torch.arange(step_start, total_len, dtype=torch.int64, device=device) % ring_rows, torch.tensor([-1], dtype=torch.int64, device=device)])
    step_sf = torch.cat([torch.zeros(step_len, dtype=torch.int32, device=device), torch.tensor([step_len], dtype=torch.int32, device=device)])

    pre_scratch = torch.empty(pre.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    dec_scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    out_pre = torch.full((len(step_pos) + 3, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    out_dec = torch.full((len(step_pos) + 3, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    pre.launch(step_q, step_kv, ring, step_pos, step_rslots, step_sf, out_pre, pre_scratch, scalars=(len(step_pos),))
    dec.launch(step_q, step_kv, ring, step_pos, step_rslots, step_sf, out_dec, dec_scratch, scalars=(len(step_pos),))
    torch.cuda.synchronize()
    assert (out_pre[len(step_pos) :] == POISON_BF16).all()
    assert (out_dec[len(step_pos) :] == POISON_BF16).all()
    assert (out_pre[len(step_pos) - 1] == 0).all()
    assert (out_dec[len(step_pos) - 1] == 0).all()

    oracle_wrap = _torch_swa_attention_oracle(
        step_q[:-1], step_kv, ring, step_pos[:-1], step_rslots[:-1], step_sf[:-1],
        g=g, kv_cache=kv_cache, ring_rows=ring_rows,
    )
    _assert_oracle_close(out_pre[:-4], oracle_wrap, label=f"swa_pre_2xring_{g.name}_{kv_cache}_{ring_rows}", cos_min=0.9995, rel_l2_max=0.025)
    _assert_oracle_close(out_dec[:-4], oracle_wrap, label=f"swa_dec_2xring_{g.name}_{kv_cache}_{ring_rows}", cos_min=0.9995, rel_l2_max=0.025)

    # Next test exact boundary positions crossing 2048, 2112, 2176 on ring 1!
    for boundary_pos in (0, 63, 2047, 2048, 2111, 2112, 2175, 2176):
        ring1 = _alloc_swa_records(2 * ring_rows, g, kv_cache, device)
        if boundary_pos > 0:
            p_sl = ring_rows + (torch.arange(boundary_pos, dtype=torch.int64, device=device) % ring_rows)
            p_sf = torch.zeros(boundary_pos, dtype=torch.int32, device=device)
            commit.launch(kv_all[:boundary_pos], ring1, p_sl, p_sf, scalars=(boundary_pos,))
        bq = q_all[boundary_pos : boundary_pos + 1].contiguous()
        bkv = kv_all[boundary_pos : boundary_pos + 1].contiguous()
        bpos = torch.tensor([boundary_pos], dtype=torch.int64, device=device)
        brs = torch.tensor([ring_rows + (boundary_pos % ring_rows)], dtype=torch.int64, device=device)
        bsf = torch.tensor([0], dtype=torch.int32, device=device)
        bout = torch.full((4, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        dec.launch(bq, bkv, ring1, bpos, brs, bsf, bout, dec_scratch, scalars=(1,))
        torch.cuda.synchronize()
        assert (bout[1:] == POISON_BF16).all()
        boracle = _torch_swa_attention_oracle(
            bq, bkv, ring1, bpos, brs, bsf, g=g, kv_cache=kv_cache, ring_rows=ring_rows,
        )
        _assert_oracle_close(
            bout[:1], boracle,
            label=f"swa_boundary_{boundary_pos}_{g.name}_{kv_cache}_r{ring_rows}",
            cos_min=0.9995, rel_l2_max=0.025,
        )


# ---------------------------------------------------------------------------
# 5. dec_k_row_strided Exact 0-Bit Identity vs Unaliased i8 K Widening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g", [MUSE_GLIMMER, MUSE_GLIMMER_TP2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("kind,kv_cache", [
    ("full", "i8"), ("full", "i8:i4"), ("full", "i8:i4m"), ("full", "i8:i4mr"), ("swa", "i8"),
])
def test_dec_k_row_strided_bit_exact_vs_unaliased_gpu(g: MuseGlimmerGeometry, kind: str, kv_cache: str) -> None:
    """Prove dec_k_row_strided=True matches unaliased s_k_raw widening with ZERO-BIT difference."""
    device = require_b12x()

    class _UnaliasedMuseGlimmerGqaAttention(mg.MuseGlimmerGqaAttention):
        use_dec_k_row_strided = False

        def key(self) -> tuple:
            return super().key() + ("test_unaliased_control",)

    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    is_bms = mg._base_kv(kv_cache) in GQA_BMS_FORMATS

    # Build a control AOT program identical to Muse-Glimmer attention except use_dec_k_row_strided=False.
    def _compile_unaliased(route: str, max_splits: int, split_chunk: int):
        if kind == "full":
            cls = mg._FullDecodeRht if (route == "decode" and is_rht) else (
                mg._FullDecode if route == "decode" else (mg._FullPrefillRht if is_rht else mg._FullPrefill)
            )
            inner = cls(g, kv_cache, max_splits, split_chunk)
            inner.attn = _UnaliasedMuseGlimmerGqaAttention(
                g, kind="full", kv_cache=kv_cache,
                per_row_splits=max_splits > 1, split_chunk=split_chunk, split_cap=max_splits if max_splits > 1 else 0,
            )
            assert inner.attn.dec_k_row_strided is False and inner.attn.int_k_unaliased is True
            ref_prog = mg.compile_muse_glimmer_attention_aot(
                g, kind="full", route=route, max_rows=64, kv_cache=kv_cache,
                max_splits=max_splits, split_chunk=split_chunk,
            )
        else:
            clamped = min(max_splits, (g.window + split_chunk - 1) // split_chunk) if max_splits > 1 else 1
            inner = mg._SwaAttention(g, g.ring_rows, kv_cache, clamped, split_chunk if clamped > 1 else 0)
            inner.attn = _UnaliasedMuseGlimmerGqaAttention(
                g, kind="swa", kv_cache=kv_cache, ring_rows=g.ring_rows,
                per_row_splits=clamped > 1, split_chunk=split_chunk if clamped > 1 else 0,
                split_cap=clamped if clamped > 1 else 0,
            )
            assert inner.attn.dec_k_row_strided is False and inner.attn.int_k_unaliased is True
            ref_prog = mg.compile_muse_glimmer_attention_aot(
                g, kind="swa", route=route, max_rows=64, kv_cache=kv_cache,
                max_splits=max_splits, split_chunk=split_chunk,
            )
        ctrl = compile_program(
            inner,
            name=f"test_unaliased_{ref_prog.name}",
            operands=ref_prog.operands,
            scalars=ref_prog.scalars,
            key=(g.heads, g.kv_heads, kind, route, kv_cache, max_splits, split_chunk, inner.attn.key()),
            scratch=ref_prog.scratch,
        )
        return ref_prog, ctrl

    if kind == "full":
        pop = _populate_full_kv(g, kv_cache, 212, 4, device, seed=3100 + g.heads, seal_pages=(0, 1, 2) if is_bms else ())
        table = torch.tensor([[i % 3 for i in range(33)]], dtype=torch.int32, device=device)
        positions = torch.tensor([0, 63, 127, 211, 1024, 2048], dtype=torch.int64, device=device)
        q = pop["q"][: len(positions)].contiguous()
        for route, ms, sc in (("prefill", 1, 0), ("decode", 32, 1024)):
            strided_prog, ctrl_prog = _compile_unaliased(route, ms, sc)
            assert strided_prog.geometry["dec_k_row_strided"] is True
            scratch = torch.empty(strided_prog.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
            out_a = torch.empty((len(positions), g.heads, 128), dtype=torch.bfloat16, device=device)
            out_b = torch.empty((len(positions), g.heads, 128), dtype=torch.bfloat16, device=device)
            scalars = (len(positions), 0, 32) if route == "decode" else (len(positions), 0)
            args_a = [q, pop["kv_pool"], positions, table, out_a, scratch] + ([pop["vwds"]] if is_rht else [])
            args_b = [q, pop["kv_pool"], positions, table, out_b, scratch] + ([pop["vwds"]] if is_rht else [])
            strided_prog.launch(*args_a, scalars=scalars)
            ctrl_prog.launch(*args_b, scalars=scalars)
            torch.cuda.synchronize()
            assert torch.equal(out_a.view(torch.uint16), out_b.view(torch.uint16)), (
                f"{g.name}/{kv_cache}/{route}: dec_k_row_strided != unaliased i8 K widening"
            )
    else:
        ring_rows = g.ring_rows
        n_tok = 2200
        q_raw = _make_biased((n_tok, g.heads, 128), device=device, seed=3200 + g.heads)
        k_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=3201 + g.heads)
        v_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=3202 + g.heads)
        cos, sin = mg.rotary_tables(torch.arange(n_tok + 8, dtype=torch.int64))
        cos, sin = cos.to(device), sin.to(device)
        all_pos = torch.arange(n_tok, dtype=torch.int64, device=device)
        q_all = torch.empty((n_tok, g.heads, 128), dtype=torch.bfloat16, device=device)
        kv_all = _alloc_swa_records(n_tok, g, "i8", device)
        mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="swa", kv_cache="i8").launch(
            q_raw, k_raw, v_raw, all_pos, cos, sin, all_pos, q_all, kv_all, scalars=(n_tok,)
        )
        ring = _alloc_swa_records(ring_rows, g, "i8", device)
        prefix = 2190
        mg.compile_muse_glimmer_swa_commit_aot(g, max_rows=n_tok, ring_rows=ring_rows, kv_cache="i8").launch(
            kv_all[:prefix], ring, torch.arange(prefix, dtype=torch.int64, device=device) % ring_rows,
            torch.zeros(prefix, dtype=torch.int32, device=device), scalars=(prefix,),
        )
        step_q = q_all[prefix:n_tok].contiguous()
        step_kv = kv_all[prefix:n_tok].contiguous()
        step_pos = torch.arange(prefix, n_tok, dtype=torch.int64, device=device)
        step_rs = step_pos % ring_rows
        step_sf = torch.zeros(n_tok - prefix, dtype=torch.int32, device=device)
        for route, ms, sc in (("prefill", 1, 0), ("decode", 32, 1024)):
            strided_prog, ctrl_prog = _compile_unaliased(route, ms, sc)
            assert strided_prog.geometry["dec_k_row_strided"] is True
            scratch = torch.empty(strided_prog.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
            out_a = torch.empty_like(step_q)
            out_b = torch.empty_like(step_q)
            strided_prog.launch(step_q, step_kv, ring, step_pos, step_rs, step_sf, out_a, scratch, scalars=(len(step_pos),))
            ctrl_prog.launch(step_q, step_kv, ring, step_pos, step_rs, step_sf, out_b, scratch, scalars=(len(step_pos),))
            torch.cuda.synchronize()
            assert torch.equal(out_a.view(torch.uint16), out_b.view(torch.uint16)), (
                f"{g.name}/swa/i8/{route}: dec_k_row_strided != unaliased i8 K widening"
            )


# ---------------------------------------------------------------------------
# 6. Big-PID Int64 Tail Addressing (> 2^31 Bytes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_cache,big_pid", [
    ("i8:i4m", 100_000),   # 100_000 * 27200 = 2.720 GB > 2^31
    ("i8:i4mr", 100_000),  # 100_000 * 27200 = 2.720 GB > 2^31
    ("i4mr", 115_000),     # 115_000 * 19584 = 2.252 GB > 2^31
    ("i8", 70_313),        # slot 4_500_032 * 544 = 2.448 GB > 2^31
    ("bf16", 35_000),      # 35_000 * 65536 = 2.294 GB > 2^31
    ("fp8", 65_000),       # slot 4_160_000 * 528 = 2.196 GB > 2^31
])
def test_big_pid_int64_full_tail_gpu(kv_cache: str, big_pid: int) -> None:
    """Park live KV pages past the 2^31-byte boundary and verify writer + sealer + full attention."""
    device = require_b12x()
    g = MUSE_GLIMMER
    page_bytes = mg.page_stride_bytes(g, "full", kv_cache)
    assert big_pid * page_bytes > (1 << 31), f"{kv_cache}: {big_pid} * {page_bytes} must exceed 2^31"

    base_kv = mg._base_kv(kv_cache)
    is_bms = base_kv in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    rotates_k = is_rht and rotated_bms_rotates_k(kv_cache)

    n_tokens = 150  # 2 full pages (big_pid, big_pid+1) + 1 partial page (big_pid+2)
    total_pages = big_pid + 4
    q_raw = _make_biased((n_tokens, g.heads, 128), device=device, seed=4100)
    k_raw = _make_biased((n_tokens, g.kv_heads, 128), device=device, seed=4101)
    v_raw = _make_biased((n_tokens, g.kv_heads, 128), device=device, seed=4102)
    positions = torch.arange(n_tokens, dtype=torch.int64, device=device)
    cos, sin = mg.rotary_tables(torch.arange(n_tokens + 8, dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    kv_slots = torch.arange(n_tokens, dtype=torch.int64, device=device) + big_pid * 64
    q_out = torch.empty((n_tokens, g.heads, 128), dtype=torch.bfloat16, device=device)
    (ks, vs), (kwds, vwds) = _make_rht_signs(23, device)

    # Allocate huge sparse uninitialized pool pushing live pages strictly past 2^31 bytes!
    if is_bms:
        pool = torch.empty((total_pages, page_bytes), dtype=torch.uint8, device=device)
        pool[big_pid : big_pid + 3].fill_(POISON_U8)
    elif base_kv == "bf16":
        rec_w = mg.record_bytes(g, "full", "bf16") // 2
        pool = torch.empty((total_pages * 64, rec_w), dtype=torch.bfloat16, device=device)
    else:
        rec_b = mg.record_bytes(g, "full", kv_cache)
        pool = torch.empty((total_pages * 64, rec_b), dtype=torch.uint8, device=device)

    try:
        writer = mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="full", kv_cache=kv_cache)
        staging = staging_slots = launch_rows = None
        channels = 0
        if is_bms:
            layout = integer_record_layout(g.kv_heads, 128, 128, base_kv, swa=False)
            channels = integer_bms_channels(layout)
            staging = torch.empty((3, 64, channels), dtype=torch.bfloat16, device=device)
            staging_slots = (torch.arange(n_tokens, dtype=torch.int32, device=device) // 64)
            launch_rows = torch.empty((n_tokens, channels), dtype=torch.bfloat16, device=device)

        _launch_qk_norm_rope(
            writer,
            kv_cache=kv_cache,
            q_raw=q_raw,
            k_raw=k_raw,
            v=v_raw,
            positions=positions,
            cos=cos,
            sin=sin,
            kv_slots=kv_slots,
            q_out=q_out,
            kv_dst=pool,
            rows=n_tokens,
            staging=staging,
            staging_slots=staging_slots,
            launch_rows=launch_rows,
            staging_slot_stride=64 * channels,
            launch_rows_stride=channels,
            k_signs=kwds if rotates_k else None,
            v_signs=vwds if is_rht else None,
        )
        torch.cuda.synchronize()

        if is_bms:
            seals = mg.muse_glimmer_bms_seal_programs(g)
            suffix = "_kv_" + base_kv.replace(":", "_")
            seal_s = seals[f"glimmer_bms_seal{suffix}"]()
            seal_lr = seals[f"glimmer_bms_seal_from{suffix}"]()
            seal_s.launch(
                staging, pool,
                torch.tensor([0], dtype=torch.int32, device=device),
                torch.tensor([big_pid], dtype=torch.int32, device=device),
                scalars=(64 * channels, total_pages, 1),
            )
            seal_lr.launch(
                launch_rows, pool,
                torch.tensor([64], dtype=torch.int32, device=device),
                torch.tensor([big_pid + 1], dtype=torch.int32, device=device),
                scalars=(total_pages, 1),
            )
            torch.cuda.synchronize()

        # Run BOTH prefill & multi-split decode referencing big_pid pages!
        pre = mg.compile_muse_glimmer_attention_aot(g, kind="full", route="prefill", max_rows=64, kv_cache=kv_cache)
        dec = mg.compile_muse_glimmer_attention_aot(
            g, kind="full", route="decode", max_rows=64, kv_cache=kv_cache, max_splits=32, split_chunk=1024
        )
        table_short = torch.tensor([[big_pid, big_pid + 1, big_pid + 2]], dtype=torch.int32, device=device)
        table_long = torch.tensor(
            [[big_pid + (i % 2) for i in range(33)]], dtype=torch.int32, device=device
        )
        eval_pos_s = torch.tensor([0, 63, 64, 127, 149], dtype=torch.int64, device=device)
        eval_q_s = q_out[eval_pos_s].contiguous()
        eval_pos_l = torch.tensor([1024, 2048], dtype=torch.int64, device=device)
        eval_q_l = q_out[:2].contiguous()

        pre_scratch = torch.empty(pre.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
        dec_scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
        out_p = torch.empty_like(eval_q_s)
        out_ds = torch.empty_like(eval_q_s)
        out_dl = torch.empty_like(eval_q_l)

        pre.launch(*([eval_q_s, pool, eval_pos_s, table_short, out_p, pre_scratch] + ([vwds] if is_rht else [])), scalars=(len(eval_pos_s), 0))
        dec.launch(*([eval_q_s, pool, eval_pos_s, table_short, out_ds, dec_scratch] + ([vwds] if is_rht else [])), scalars=(len(eval_pos_s), 0, 32))
        dec.launch(*([eval_q_l, pool, eval_pos_l, table_long, out_dl, dec_scratch] + ([vwds] if is_rht else [])), scalars=(len(eval_pos_l), 0, 32))
        torch.cuda.synchronize()

        # Single-split decode == prefill bit-for-bit even at > 2^31 bytes!
        assert torch.equal(out_p.view(torch.uint16), out_ds.view(torch.uint16))

        # Verify against independent Torch oracle by extracting only the 3 active pages!
        oracle_s = _torch_full_attention_oracle(
            eval_q_s, pool, table_short, eval_pos_s, g=g, kv_cache=kv_cache, table_stride=0,
            v_signs=vs if is_rht else None,
        )
        oracle_l = _torch_full_attention_oracle(
            eval_q_l, pool, table_long, eval_pos_l, g=g, kv_cache=kv_cache, table_stride=0,
            v_signs=vs if is_rht else None,
        )
        _assert_oracle_close(out_p, oracle_s, label=f"bigpid_short_{kv_cache}", cos_min=0.9995, rel_l2_max=0.025)
        _assert_oracle_close(out_dl, oracle_l, label=f"bigpid_long_{kv_cache}", cos_min=0.9995, rel_l2_max=0.025)
    finally:
        del pool
        gc.collect()
        torch.cuda.empty_cache()


def test_big_pid_int64_swa_i8_tail_gpu() -> None:
    """Park an SWA i8 ring past 4_500_000 slots (> 2.448 GB > 2^31 bytes) and verify commit + attention."""
    device = require_b12x()
    g = MUSE_GLIMMER
    ring_rows = g.ring_rows
    rec_b = mg.record_bytes(g, "swa", "i8")
    ring_base = 4_500_000  # 4_500_000 * 544 = 2.448 GB > 2^31!
    assert ring_base * rec_b > (1 << 31)

    n_tok = 2200
    prefix = 2190
    q_raw = _make_biased((n_tok, g.heads, 128), device=device, seed=4200)
    k_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=4201)
    v_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=4202)
    cos, sin = mg.rotary_tables(torch.arange(n_tok + 8, dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    all_pos = torch.arange(n_tok, dtype=torch.int64, device=device)
    q_all = torch.empty((n_tok, g.heads, 128), dtype=torch.bfloat16, device=device)
    kv_all = _alloc_swa_records(n_tok, g, "i8", device)
    mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="swa", kv_cache="i8").launch(
        q_raw, k_raw, v_raw, all_pos, cos, sin, all_pos, q_all, kv_all, scalars=(n_tok,)
    )
    ring_pool = torch.empty((ring_base + ring_rows, rec_b), dtype=torch.uint8, device=device)
    try:
        commit = mg.compile_muse_glimmer_swa_commit_aot(g, max_rows=n_tok, ring_rows=ring_rows, kv_cache="i8")
        dec = mg.compile_muse_glimmer_attention_aot(
            g, kind="swa", route="decode", max_rows=64, ring_rows=ring_rows, kv_cache="i8",
            max_splits=32, split_chunk=1024,
        )
        commit_slots = ring_base + (torch.arange(prefix, dtype=torch.int64, device=device) % ring_rows)
        commit.launch(kv_all[:prefix], ring_pool, commit_slots, torch.zeros(prefix, dtype=torch.int32, device=device), scalars=(prefix,))
        step_q = q_all[prefix:n_tok].contiguous()
        step_kv = kv_all[prefix:n_tok].contiguous()
        step_pos = torch.arange(prefix, n_tok, dtype=torch.int64, device=device)
        step_rs = ring_base + (step_pos % ring_rows)
        step_sf = torch.zeros(n_tok - prefix, dtype=torch.int32, device=device)
        scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
        out = torch.empty_like(step_q)
        dec.launch(step_q, step_kv, ring_pool, step_pos, step_rs, step_sf, out, scratch, scalars=(len(step_pos),))
        torch.cuda.synchronize()

        # Build oracle using just the active ring slice [ring_base : ring_base + ring_rows].
        active_ring = ring_pool[ring_base : ring_base + ring_rows].clone()
        oracle = _torch_swa_attention_oracle(
            step_q, step_kv, active_ring, step_pos, step_pos % ring_rows, step_sf,
            g=g, kv_cache="i8", ring_rows=ring_rows,
        )
        _assert_oracle_close(out, oracle, label="bigpid_swa_i8", cos_min=0.9995, rel_l2_max=0.025)
    finally:
        del ring_pool
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 7. Strict Lossless decode == verify Bitwise Invariance & Fail-Loud NaN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i8", "i8:i4m", "i4mr"])
def test_decode_verify_bitwise_invariance_full_gpu(kv_cache: str) -> None:
    """0-bit invariance across N=1, 4, 17, 64 and live_rows=1..64, single-split & multi-split up to pos=32768."""
    device = require_b12x()
    g = MUSE_GLIMMER
    is_bms = mg._base_kv(kv_cache) in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS

    pop = _populate_full_kv(g, kv_cache, 256, 4, device, seed=5100, seal_pages=(0, 1, 2, 3) if is_bms else ())
    pre = mg.compile_muse_glimmer_attention_aot(g, kind="full", route="prefill", max_rows=64, kv_cache=kv_cache)
    dec = mg.compile_muse_glimmer_attention_aot(
        g, kind="full", route="decode", max_rows=64, kv_cache=kv_cache, max_splits=32, split_chunk=1024, live_rows=False
    )
    dec_live = mg.compile_muse_glimmer_attention_aot(
        g, kind="full", route="decode", max_rows=64, kv_cache=kv_cache, max_splits=32, split_chunk=1024, live_rows=True
    )
    pre_scratch = torch.empty(pre.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    dec_scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)

    # 513-page table covers up to pos=32768 (32769 tokens = 513 pages, 32 splits!).
    n_table_pages = 513
    table = torch.tensor([[i % 4 for i in range(n_table_pages)]], dtype=torch.int32, device=device)

    # Test single-split (pos <= 1023) AND multi-split (pos in {1024, 2047, 2048, 4095, 32768}).
    probe_positions = [0, 63, 511, 1023, 1024, 2047, 2048, 4095, 32768]
    q_bank = _make_biased((64, g.heads, 128), device=device, seed=5200)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)

    # Baseline at N=1 for each probe position.
    n1_ref: dict[int, torch.Tensor] = {}
    for idx, p in enumerate(probe_positions):
        q1 = q_bank[idx : idx + 1].contiguous()
        pos1 = torch.tensor([p], dtype=torch.int64, device=device)
        out1 = torch.empty((1, g.heads, 128), dtype=torch.bfloat16, device=device)
        dec.launch(*([q1, pop["kv_pool"], pos1, table, out1, dec_scratch] + ([pop["vwds"]] if is_rht else [])), scalars=(1, 0, 32))
        torch.cuda.synchronize()
        assert torch.isfinite(out1).all() and torch.count_nonzero(out1) > 0
        n1_ref[p] = out1[0].clone()

        # For single-split positions (pos <= 1023), decode MUST be 0-bit identical to prefill!
        if p <= 1023:
            out_p = torch.empty((1, g.heads, 128), dtype=torch.bfloat16, device=device)
            pre.launch(*([q1, pop["kv_pool"], pos1, table, out_p, pre_scratch] + ([pop["vwds"]] if is_rht else [])), scalars=(1, 0))
            torch.cuda.synchronize()
            assert torch.equal(out1[0].view(torch.uint16), out_p[0].view(torch.uint16)), (
                f"{kv_cache} pos={p}: single-split decode != prefill"
            )

    # Construct a 64-row batch placing probe_positions at rows 0..8 and varied positions in rows 9..63.
    all_pos = torch.tensor(
        probe_positions + [probe_positions[i % len(probe_positions)] for i in range(64 - len(probe_positions))],
        dtype=torch.int64, device=device,
    )
    for n in (1, 4, 17, 64):
        out_n = torch.full((64, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        dec.launch(
            *([q_bank[:n].contiguous(), pop["kv_pool"], all_pos[:n].contiguous(), table, out_n, dec_scratch]
              + ([pop["vwds"]] if is_rht else [])),
            scalars=(n, 0, 32),
        )
        d_live.fill_(n)
        out_l = torch.full((64, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        dec_live.launch(
            *([q_bank, pop["kv_pool"], all_pos, table, out_l, dec_scratch]
              + ([pop["vwds"]] if is_rht else []) + [d_live]),
            scalars=(64, 0, 32),
        )
        torch.cuda.synchronize()
        assert (out_n[n:] == POISON_BF16).all()
        assert (out_l[n:] == POISON_BF16).all()
        assert torch.equal(out_n[:n].view(torch.uint16), out_l[:n].view(torch.uint16)), (
            f"{kv_cache} N={n}: eager vs live_rows mismatch"
        )
        for idx in range(min(n, len(probe_positions))):
            p = probe_positions[idx]
            assert torch.equal(out_n[idx].view(torch.uint16), n1_ref[p].view(torch.uint16)), (
                f"{kv_cache} N={n} row={idx} pos={p}: bitwise invariance violation vs N=1"
            )


@pytest.mark.parametrize("kv_cache", ["i8", "i4mr"])
def test_fail_loud_nan_when_splits_too_shallow_gpu(kv_cache: str) -> None:
    """Verify both MimoRowSplitMerge and _RhtRowSplitMerge128 fail loud with NaN when splits < row_split_count(pos)."""
    device = require_b12x()
    g = MUSE_GLIMMER
    is_bms = mg._base_kv(kv_cache) in GQA_BMS_FORMATS
    is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
    pop = _populate_full_kv(g, kv_cache, 256, 4, device, seed=5300, seal_pages=(0, 1, 2, 3) if is_bms else ())
    table = torch.tensor([[i % 4 for i in range(65)]], dtype=torch.int32, device=device)

    # pos=1023 -> 1 split (<= 2 OK); pos=2047 -> 2 splits (<= 2 OK); pos=2048 -> 3 splits (> 2 -> NaN); pos=4095 -> 4 splits (> 2 -> NaN)
    positions = torch.tensor([1023, 2047, 2048, 4095], dtype=torch.int64, device=device)
    q = pop["q"][:4].contiguous()

    for live in (False, True):
        dec = mg.compile_muse_glimmer_attention_aot(
            g, kind="full", route="decode", max_rows=64, kv_cache=kv_cache,
            max_splits=32, split_chunk=1024, live_rows=live,
        )
        scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
        out = torch.full((8, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        args = [q, pop["kv_pool"], positions, table, out, scratch] + ([pop["vwds"]] if is_rht else [])
        if live:
            args.append(torch.tensor([4], dtype=torch.int32, device=device))
        dec.launch(*args, scalars=(4, 0, 2))  # splits=2!
        torch.cuda.synchronize()
        assert torch.isfinite(out[0]).all() and torch.count_nonzero(out[0]) > 0
        assert torch.isfinite(out[1]).all() and torch.count_nonzero(out[1]) > 0
        assert out[2].isnan().all(), f"{kv_cache} live={live}: pos=2048 (3 splits > 2) did not fail loud with NaN"
        assert out[3].isnan().all(), f"{kv_cache} live={live}: pos=4095 (4 splits > 2) did not fail loud with NaN"
        assert (out[4:] == POISON_BF16).all()


@pytest.mark.parametrize("kv_cache", mg.SWA_KV_FORMATS)
def test_decode_verify_bitwise_invariance_swa_gpu(kv_cache: str) -> None:
    """0-bit SWA decode invariance across N=1, 4, 17, 64 and live_rows=1..64 (1-split & 2-split)."""
    device = require_b12x()
    g = MUSE_GLIMMER
    ring_rows = g.ring_rows
    n_tok = 4301
    q_raw = _make_biased((n_tok, g.heads, 128), device=device, seed=5400)
    k_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=5401)
    v_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=5402)
    cos, sin = mg.rotary_tables(torch.arange(n_tok + 8, dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    all_pos = torch.arange(n_tok, dtype=torch.int64, device=device)
    q_all = torch.empty((n_tok, g.heads, 128), dtype=torch.bfloat16, device=device)
    kv_all = _alloc_swa_records(n_tok, g, kv_cache, device)
    mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="swa", kv_cache=kv_cache).launch(
        q_raw, k_raw, v_raw, all_pos, cos, sin, all_pos, q_all, kv_all, scalars=(n_tok,)
    )
    ring = _alloc_swa_records(ring_rows, g, kv_cache, device)
    mg.compile_muse_glimmer_swa_commit_aot(g, max_rows=n_tok, ring_rows=ring_rows, kv_cache=kv_cache).launch(
        kv_all, ring, all_pos % ring_rows, torch.zeros(n_tok, dtype=torch.int32, device=device), scalars=(n_tok,)
    )
    torch.cuda.synchronize()

    dec = mg.compile_muse_glimmer_attention_aot(
        g, kind="swa", route="decode", max_rows=64, ring_rows=ring_rows, kv_cache=kv_cache,
        max_splits=32, split_chunk=1024, live_rows=False,
    )
    dec_live = mg.compile_muse_glimmer_attention_aot(
        g, kind="swa", route="decode", max_rows=64, ring_rows=ring_rows, kv_cache=kv_cache,
        max_splits=32, split_chunk=1024, live_rows=True,
    )
    pre = mg.compile_muse_glimmer_attention_aot(
        g, kind="swa", route="prefill", max_rows=64, ring_rows=ring_rows, kv_cache=kv_cache,
    )
    scratch = torch.empty(dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    pre_scratch = torch.empty(pre.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)

    probe = [511, 1023, 1024, 2047, 2112, 4300]
    # Note: since all keys are already in `ring`, each row is its own 1-token step (`seq_first[r] = r`).
    batch_pos = torch.tensor([probe[i % len(probe)] for i in range(64)], dtype=torch.int64, device=device)
    batch_q = q_all[batch_pos].contiguous()
    batch_kv = kv_all[batch_pos].contiguous()
    batch_rs = batch_pos % ring_rows
    batch_sf = torch.arange(64, dtype=torch.int32, device=device)
    d_live = torch.zeros(1, dtype=torch.int32, device=device)

    n1_ref: dict[int, torch.Tensor] = {}
    for idx, p in enumerate(probe):
        out1 = torch.empty((1, g.heads, 128), dtype=torch.bfloat16, device=device)
        dec.launch(
            batch_q[idx : idx + 1].contiguous(), batch_kv[idx : idx + 1].contiguous(), ring,
            batch_pos[idx : idx + 1].contiguous(), batch_rs[idx : idx + 1].contiguous(),
            torch.zeros(1, dtype=torch.int32, device=device), out1, scratch, scalars=(1,),
        )
        torch.cuda.synchronize()
        n1_ref[p] = out1[0].clone()
        if p <= 1023:
            outp = torch.empty((1, g.heads, 128), dtype=torch.bfloat16, device=device)
            pre.launch(
                batch_q[idx : idx + 1].contiguous(), batch_kv[idx : idx + 1].contiguous(), ring,
                batch_pos[idx : idx + 1].contiguous(), batch_rs[idx : idx + 1].contiguous(),
                torch.zeros(1, dtype=torch.int32, device=device), outp, pre_scratch, scalars=(1,),
            )
            torch.cuda.synchronize()
            assert torch.equal(out1[0].view(torch.uint16), outp[0].view(torch.uint16))

    for n in (1, 4, 17, 64):
        out_n = torch.full((64, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        dec.launch(
            batch_q[:n].contiguous(), batch_kv[:n].contiguous(), ring,
            batch_pos[:n].contiguous(), batch_rs[:n].contiguous(),
            torch.arange(n, dtype=torch.int32, device=device), out_n, scratch, scalars=(n,),
        )
        d_live.fill_(n)
        out_l = torch.full((64, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
        dec_live.launch(batch_q, batch_kv, ring, batch_pos, batch_rs, batch_sf, out_l, scratch, d_live, scalars=(64,))
        torch.cuda.synchronize()
        assert (out_n[n:] == POISON_BF16).all()
        assert (out_l[n:] == POISON_BF16).all()
        assert torch.equal(out_n[:n].view(torch.uint16), out_l[:n].view(torch.uint16))
        for idx in range(min(n, len(probe))):
            assert torch.equal(out_n[idx].view(torch.uint16), n1_ref[probe[idx]].view(torch.uint16))


# ---------------------------------------------------------------------------
# 8. CUDA Graph Capture/Replay, Frozen Kernel Resolution & Tail-Poison Check
# ---------------------------------------------------------------------------


def test_cuda_graph_frozen_resolution_and_tail_poison_gpu() -> None:
    """Capture & replay all decode live_rows kernels under frozen resolution, varying *live_rows_ptr & positions."""
    device = require_b12x()
    g = MUSE_GLIMMER
    cap = 64
    ring_rows = g.ring_rows

    # Precompile ALL programs before freezing kernel resolution!
    full_dec_i8 = mg.compile_muse_glimmer_attention_aot(
        g, kind="full", route="decode", max_rows=cap, kv_cache="i8", max_splits=32, split_chunk=1024, live_rows=True
    )
    full_dec_i4mr = mg.compile_muse_glimmer_attention_aot(
        g, kind="full", route="decode", max_rows=cap, kv_cache="i4mr", max_splits=32, split_chunk=1024, live_rows=True
    )
    swa_dec_i8 = mg.compile_muse_glimmer_attention_aot(
        g, kind="swa", route="decode", max_rows=cap, ring_rows=ring_rows, kv_cache="i8",
        max_splits=32, split_chunk=1024, live_rows=True,
    )
    qk_full_i4mr = mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="full", kv_cache="i4mr", live_rows=True)
    qk_swa_i8 = mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="swa", kv_cache="i8", live_rows=True)
    swa_commit_i8 = mg.compile_muse_glimmer_swa_commit_aot(g, max_rows=cap, ring_rows=ring_rows, kv_cache="i8", live_rows=True)
    attn_gate = mg.compile_muse_glimmer_attn_gate_aot(g, live_rows=True)

    # Prepare data before freezing.
    pop_i8 = _populate_full_kv(g, "i8", 256, 4, device, seed=6100)
    pop_i4mr = _populate_full_kv(g, "i4mr", 256, 4, device, seed=6200, layer=31, seal_pages=(0, 1, 2, 3))
    table = torch.tensor([[i % 4 for i in range(65)]], dtype=torch.int32, device=device)

    # SWA ring data (populated with real valid i8 records so values stay realistic & finite)
    n_swa = 2200
    cos, sin = mg.rotary_tables(torch.arange(n_swa + 8, dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    swa_init_q = _make_biased((ring_rows, g.heads, 128), device=device, seed=6290)
    swa_init_k = _make_biased((ring_rows, g.kv_heads, 128), device=device, seed=6291)
    swa_init_v = _make_biased((ring_rows, g.kv_heads, 128), device=device, seed=6292)
    swa_init_pos = torch.arange(ring_rows, dtype=torch.int64, device=device)
    swa_ring = _alloc_swa_records(ring_rows, g, "i8", device)
    mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="swa", kv_cache="i8").launch(
        swa_init_q, swa_init_k, swa_init_v, swa_init_pos, cos, sin, swa_init_pos,
        torch.empty_like(swa_init_q), swa_ring, scalars=(ring_rows,),
    )
    torch.cuda.synchronize()
    swa_q_raw = _make_biased((cap, g.heads, 128), device=device, seed=6300)
    swa_k_raw = _make_biased((cap, g.kv_heads, 128), device=device, seed=6301)
    swa_v_raw = _make_biased((cap, g.kv_heads, 128), device=device, seed=6302)
    swa_kv_step = _alloc_swa_records(cap, g, "i8", device)
    swa_q_buf = torch.full((cap, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    swa_kv_slots = torch.arange(cap, dtype=torch.int64, device=device)
    swa_pos = torch.arange(2040, 2040 + cap, dtype=torch.int64, device=device)
    swa_rslots = swa_pos % ring_rows
    swa_sf = torch.arange(cap, dtype=torch.int32, device=device)

    # Full writer buffers for i4mr
    layout_i4m = integer_record_layout(g.kv_heads, 128, 128, "i4m", swa=False)
    ch_i4m = integer_bms_channels(layout_i4m)
    full_q_raw = _make_biased((cap, g.heads, 128), device=device, seed=6400)
    full_k_raw = _make_biased((cap, g.kv_heads, 128), device=device, seed=6401)
    full_v_raw = _make_biased((cap, g.kv_heads, 128), device=device, seed=6402)
    full_q_out = torch.full((cap, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    full_kv_dst = _alloc_kv_pool(2, g, "i4mr", device)
    full_staging = torch.full((2, 64, ch_i4m), POISON_BF16, dtype=torch.bfloat16, device=device)
    full_sslots = torch.zeros(cap, dtype=torch.int32, device=device)
    full_lr = torch.full((cap, ch_i4m), POISON_BF16, dtype=torch.bfloat16, device=device)
    full_slots = torch.arange(cap, dtype=torch.int64, device=device)

    # Shared decode buffers
    q_dec = _make_biased((cap, g.heads, 128), device=device, seed=6500)
    gate_in = _make_biased((cap, g.q_width), device=device, seed=6501)
    pos_buf = torch.full((cap,), 511, dtype=torch.int64, device=device)
    d_live = torch.tensor([16], dtype=torch.int32, device=device)
    vwds_buf = pop_i4mr["vwds"].clone()
    _, (_, vwds_alt) = _make_rht_signs(55, device)
    scratch_full = torch.empty(full_dec_i8.scratch_bytes(cap)["scratch"], dtype=torch.uint8, device=device)
    scratch_swa = torch.empty(swa_dec_i8.scratch_bytes(cap)["scratch"], dtype=torch.uint8, device=device)

    out_full_i8 = torch.full((cap, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    out_full_i4mr = torch.full((cap, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    out_swa_i8 = torch.full((cap, g.heads, 128), POISON_BF16, dtype=torch.bfloat16, device=device)
    out_gate = torch.full((cap, g.q_width), POISON_BF16, dtype=torch.bfloat16, device=device)
    commit_ring = _alloc_swa_records(ring_rows, g, "i8", device)

    with kernel_resolution_guard("muse_glimmer_cuda_graph"):
        # Warm up once on capture stream before CUDA graph capture.
        cap_stream = torch.cuda.Stream()
        with torch.cuda.stream(cap_stream):
            qk_full_i4mr.launch(
                full_q_raw, full_k_raw, full_v_raw, pos_buf, cos, sin, full_slots, full_q_out, full_kv_dst,
                full_staging, full_sslots, full_lr, pop_i4mr["kwds"], vwds_buf, d_live,
                scalars=(cap, 64 * ch_i4m, ch_i4m),
            )
            qk_swa_i8.launch(
                swa_q_raw, swa_k_raw, swa_v_raw, swa_pos, cos, sin, swa_kv_slots, swa_q_buf, swa_kv_step, d_live,
                scalars=(cap,),
            )
            swa_commit_i8.launch(swa_kv_step, commit_ring, swa_rslots, swa_sf, d_live, scalars=(cap,))
            full_dec_i8.launch(q_dec, pop_i8["kv_pool"], pos_buf, table, out_full_i8, scratch_full, d_live, scalars=(cap, 0, 32))
            full_dec_i4mr.launch(q_dec, pop_i4mr["kv_pool"], pos_buf, table, out_full_i4mr, scratch_full, vwds_buf, d_live, scalars=(cap, 0, 32))
            swa_dec_i8.launch(swa_q_buf, swa_kv_step, swa_ring, swa_pos, swa_rslots, swa_sf, out_swa_i8, scratch_swa, d_live, scalars=(cap,))
            attn_gate.launch(out_full_i8, gate_in, out_gate, d_live, scalars=(cap,))
        torch.cuda.synchronize()

        # Capture the complete decode pipeline into a single CUDA graph!
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            qk_full_i4mr.launch(
                full_q_raw, full_k_raw, full_v_raw, pos_buf, cos, sin, full_slots, full_q_out, full_kv_dst,
                full_staging, full_sslots, full_lr, pop_i4mr["kwds"], vwds_buf, d_live,
                scalars=(cap, 64 * ch_i4m, ch_i4m),
            )
            qk_swa_i8.launch(
                swa_q_raw, swa_k_raw, swa_v_raw, swa_pos, cos, sin, swa_kv_slots, swa_q_buf, swa_kv_step, d_live,
                scalars=(cap,),
            )
            swa_commit_i8.launch(swa_kv_step, commit_ring, swa_rslots, swa_sf, d_live, scalars=(cap,))
            full_dec_i8.launch(q_dec, pop_i8["kv_pool"], pos_buf, table, out_full_i8, scratch_full, d_live, scalars=(cap, 0, 32))
            full_dec_i4mr.launch(q_dec, pop_i4mr["kv_pool"], pos_buf, table, out_full_i4mr, scratch_full, vwds_buf, d_live, scalars=(cap, 0, 32))
            swa_dec_i8.launch(swa_q_buf, swa_kv_step, swa_ring, swa_pos, swa_rslots, swa_sf, out_swa_i8, scratch_swa, d_live, scalars=(cap,))
            attn_gate.launch(out_full_i8, gate_in, out_gate, d_live, scalars=(cap,))
        torch.cuda.synchronize()

        # Replay across *live_rows_ptr in (0, 1, 7, 16, 64) AND changing positions (511 -> 2048 -> 1024) + v_signs!
        scenarios = [
            (0, 511, 511, pop_i4mr["vwds"]),
            (1, 511, 511, pop_i4mr["vwds"]),
            (7, 2048, 2080, pop_i4mr["vwds"]),
            (16, 1024, 1023, vwds_alt),
            (64, 2048, 2040, pop_i4mr["vwds"]),
        ]
        for lr, pos_val, swa_pos_base, signs_val in scenarios:
            # Re-poison all outputs before each replay.
            full_q_out.fill_(POISON_BF16)
            full_lr.fill_(POISON_BF16)
            swa_q_buf.fill_(POISON_BF16)
            swa_kv_step.fill_(POISON_U8)
            commit_ring.fill_(POISON_U8)
            out_full_i8.fill_(POISON_BF16)
            out_full_i4mr.fill_(POISON_BF16)
            out_swa_i8.fill_(POISON_BF16)
            out_gate.fill_(POISON_BF16)

            d_live.fill_(lr)
            pos_buf.fill_(pos_val)
            swa_pos.copy_(torch.arange(swa_pos_base, swa_pos_base + cap, dtype=torch.int64, device=device))
            swa_rslots.copy_(swa_pos % ring_rows)
            vwds_buf.copy_(signs_val)
            torch.cuda.synchronize()

            mem_before = torch.cuda.memory_allocated(device)
            graph.replay()
            torch.cuda.synchronize()
            mem_after = torch.cuda.memory_allocated(device)
            assert mem_after == mem_before, f"CUDA graph replay allocated memory ({mem_before} -> {mem_after})"

            # Verify tail poison intact for ALL outputs at [lr : cap]!
            assert (full_q_out[lr:] == POISON_BF16).all(), f"live={lr}: full_q_out tail clobbered"
            assert (full_lr[lr:] == POISON_BF16).all(), f"live={lr}: full_lr tail clobbered"
            assert (swa_q_buf[lr:] == POISON_BF16).all(), f"live={lr}: swa_q_buf tail clobbered"
            assert (swa_kv_step[lr:] == POISON_U8).all(), f"live={lr}: swa_kv_step tail clobbered"
            assert (out_full_i8[lr:] == POISON_BF16).all(), f"live={lr}: out_full_i8 tail clobbered"
            assert (out_full_i4mr[lr:] == POISON_BF16).all(), f"live={lr}: out_full_i4mr tail clobbered"
            assert (out_swa_i8[lr:] == POISON_BF16).all(), f"live={lr}: out_swa_i8 tail clobbered"
            assert (out_gate[lr:] == POISON_BF16).all(), f"live={lr}: out_gate tail clobbered"
            if lr == 0:
                assert (commit_ring == POISON_U8).all(), "live=0: swa_commit wrote ring"
            else:
                # Verify live rows match eager launch bit-for-bit!
                e_i8 = torch.empty_like(out_full_i8)
                e_i4mr = torch.empty_like(out_full_i4mr)
                e_swa = torch.empty_like(out_swa_i8)
                e_gate = torch.empty_like(out_gate)
                full_dec_i8.launch(q_dec, pop_i8["kv_pool"], pos_buf, table, e_i8, scratch_full, d_live, scalars=(cap, 0, 32))
                full_dec_i4mr.launch(q_dec, pop_i4mr["kv_pool"], pos_buf, table, e_i4mr, scratch_full, vwds_buf, d_live, scalars=(cap, 0, 32))
                swa_dec_i8.launch(swa_q_buf, swa_kv_step, swa_ring, swa_pos, swa_rslots, swa_sf, e_swa, scratch_swa, d_live, scalars=(cap,))
                attn_gate.launch(e_i8, gate_in, e_gate, d_live, scalars=(cap,))
                torch.cuda.synchronize()
                assert torch.equal(out_full_i8[:lr].view(torch.uint16), e_i8[:lr].view(torch.uint16))
                assert torch.equal(out_full_i4mr[:lr].view(torch.uint16), e_i4mr[:lr].view(torch.uint16))
                assert torch.equal(out_swa_i8[:lr].view(torch.uint16), e_swa[:lr].view(torch.uint16))
                assert torch.equal(out_gate[:lr].view(torch.uint16), e_gate[:lr].view(torch.uint16))
                # Verify committed ring slots for live rows match swa_kv_step!
                for r in range(lr):
                    slot = int(swa_rslots[r].item())
                    assert torch.equal(commit_ring[slot], swa_kv_step[r])


# ---------------------------------------------------------------------------
# 9. Compute-Sanitizer Targets (memcheck + synccheck)
# ---------------------------------------------------------------------------


def test_sanitizer_kernels_gpu() -> None:
    """Compact target exercising all representative full/SWA/writer/sealer/commit/gate kernels for memcheck & synccheck."""
    device = require_b12x()
    g = MUSE_GLIMMER
    d_live = torch.tensor([3], dtype=torch.int32, device=device)

    # Full formats: bf16, fp8, i8, i8:i4m, i4mr (writer + sealers + prefill + split-K live_rows decode + pos=-1)
    for kv_cache in ("bf16", "fp8", "i8", "i8:i4m", "i4mr"):
        is_bms = mg._base_kv(kv_cache) in GQA_BMS_FORMATS
        is_rht = kv_cache in mg.ROTATED_BMS_KV_FORMATS
        pop = _populate_full_kv(g, kv_cache, 140, 3, device, seed=7100, seal_pages=(0, 1) if is_bms else ())
        pre = mg.compile_muse_glimmer_attention_aot(g, kind="full", route="prefill", max_rows=16, kv_cache=kv_cache)
        dec = mg.compile_muse_glimmer_attention_aot(
            g, kind="full", route="decode", max_rows=16, kv_cache=kv_cache, max_splits=32, split_chunk=1024, live_rows=True
        )
        table = torch.tensor([[0, 1, 2] + [i % 2 for i in range(30)]], dtype=torch.int32, device=device)
        positions = torch.tensor([139, 2048, -1, 63], dtype=torch.int64, device=device)
        q = pop["q"][:4].contiguous()
        out_p = torch.empty_like(q)
        out_d = torch.empty_like(q)
        pre_s = torch.empty(pre.scratch_bytes(16)["scratch"], dtype=torch.uint8, device=device)
        dec_s = torch.empty(dec.scratch_bytes(16)["scratch"], dtype=torch.uint8, device=device)
        pre.launch(*([q, pop["kv_pool"], positions, table, out_p, pre_s] + ([pop["vwds"]] if is_rht else [])), scalars=(4, 0))
        dec.launch(*([q, pop["kv_pool"], positions, table, out_d, dec_s] + ([pop["vwds"]] if is_rht else []) + [d_live]), scalars=(4, 0, 32))
        torch.cuda.synchronize()
        assert torch.isfinite(out_p).all() and (out_p[2] == 0).all()
        assert torch.isfinite(out_d[:3]).all() and (out_d[2] == 0).all()

    # SWA formats: bf16, fp8, i8 (writer + commit + prefill + split-K live_rows decode crossing ring wrap)
    ring_rows = g.ring_rows
    n_tok = 2120
    q_raw = _make_biased((n_tok, g.heads, 128), device=device, seed=7200)
    k_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=7201)
    v_raw = _make_biased((n_tok, g.kv_heads, 128), device=device, seed=7202)
    cos, sin = mg.rotary_tables(torch.arange(n_tok + 8, dtype=torch.int64))
    cos, sin = cos.to(device), sin.to(device)
    all_pos = torch.arange(n_tok, dtype=torch.int64, device=device)
    for kv_cache in mg.SWA_KV_FORMATS:
        q_all = torch.empty((n_tok, g.heads, 128), dtype=torch.bfloat16, device=device)
        kv_all = _alloc_swa_records(n_tok, g, kv_cache, device)
        mg.compile_muse_glimmer_qk_norm_rope_aot(g, kind="swa", kv_cache=kv_cache).launch(
            q_raw, k_raw, v_raw, all_pos, cos, sin, all_pos, q_all, kv_all, scalars=(n_tok,)
        )
        ring = _alloc_swa_records(ring_rows, g, kv_cache, device)
        commit = mg.compile_muse_glimmer_swa_commit_aot(g, max_rows=n_tok, ring_rows=ring_rows, kv_cache=kv_cache)
        commit.launch(kv_all[:2116], ring, all_pos[:2116] % ring_rows, torch.zeros(2116, dtype=torch.int32, device=device), scalars=(2116,))
        pre = mg.compile_muse_glimmer_attention_aot(g, kind="swa", route="prefill", max_rows=16, ring_rows=ring_rows, kv_cache=kv_cache)
        dec = mg.compile_muse_glimmer_attention_aot(
            g, kind="swa", route="decode", max_rows=16, ring_rows=ring_rows, kv_cache=kv_cache,
            max_splits=32, split_chunk=1024, live_rows=True,
        )
        step_q = q_all[2116:2120].contiguous()
        step_kv = kv_all[2116:2120].contiguous()
        step_pos = torch.tensor([2116, 2117, -1, 2119], dtype=torch.int64, device=device)
        step_rs = torch.tensor([2116 % ring_rows, 2117 % ring_rows, -1, 2119 % ring_rows], dtype=torch.int64, device=device)
        step_sf = torch.tensor([0, 0, 2, 0], dtype=torch.int32, device=device)
        out_p = torch.empty_like(step_q)
        out_d = torch.empty_like(step_q)
        pre.launch(step_q, step_kv, ring, step_pos, step_rs, step_sf, out_p, torch.empty(1024, dtype=torch.uint8, device=device), scalars=(4,))
        dec.launch(step_q, step_kv, ring, step_pos, step_rs, step_sf, out_d, torch.empty(dec.scratch_bytes(16)["scratch"], dtype=torch.uint8, device=device), d_live, scalars=(4,))
        torch.cuda.synchronize()
        assert torch.isfinite(out_p).all() and (out_p[2] == 0).all()
        assert torch.isfinite(out_d[:3]).all() and (out_d[2] == 0).all()

    # Attn gate (live_rows=True)
    gate_prog = mg.compile_muse_glimmer_attn_gate_aot(g, live_rows=True)
    g_out = torch.empty((4, g.q_width), dtype=torch.bfloat16, device=device)
    gate_prog.launch(q_raw[:4], q_raw[:4].reshape(4, g.q_width), g_out, d_live, scalars=(4,))
    torch.cuda.synchronize()
    assert torch.isfinite(g_out[:3]).all()


def test_sanitizer_big_pid_gpu() -> None:
    """Compact big-PID (> 2^31 bytes) sanitizer target for memcheck & synccheck."""
    test_big_pid_int64_full_tail_gpu("i8:i4m", 100_000)
    test_big_pid_int64_full_tail_gpu("i4mr", 115_000)
    test_big_pid_int64_full_tail_gpu("i8", 70_313)
    test_big_pid_int64_full_tail_gpu("bf16", 35_000)
    test_big_pid_int64_swa_i8_tail_gpu()
