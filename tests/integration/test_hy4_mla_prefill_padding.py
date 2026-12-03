"""SWA extend tail-padding safety and extreme-Q (2^14) oracle across all 18 Hy4-flash i8 programs.

1. Evicted-token-0 tail padding (``swa_extend``):
   The windowed int prefill kernel pads the tail half-chunk of a request. Its padding records are
   masked, but their bytes still enter the value product as ``0 * scale``, so they must come from
   a live page: a windowed request has long evicted the page of token 0. Every logical page
   outside the active sliding windows is mapped to physical page 0 filled with ``0xFF`` bytes
   (NaN scales).

2. Extreme-Q (``2^14``) float64 oracle across all 18 exported Hy4-flash i8 programs:
   Applies exact power-of-two edits to the query (``* 2^14``, pushing ``|Q| > 65504`` past FP16
   range) and stored KV record bytes (latent scales ``* 2^-7``, RoPE ``/ 2^14``) so scores stay
   in an ordinary softmax range while verifying exactness against an independent float64 oracle
   decoding the edited bytes at the unchanged accuracy bars.
"""
from __future__ import annotations

import math

import pytest
import torch

from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
from b12x.integration.cuteafd import hy4_mla as m

from ..conftest import require_b12x

KVS = ("i8:bf16", "i8:i8")
ALL_18_PROGRAMS = (
    [(kind, kv, tp) for kv in KVS for tp in (1, 2) for kind in ("swa_decode", "dsa_decode", "swa_extend", "draft")]
    + [("dsa_partial", kv, 2) for kv in KVS]
)
DECODE_ROWS = 64
TOPK = 2048
WINDOW = 512
COS_MIN = 0.9999
ABS_MAX = 0.02
LSE_MAX = 0.02
Q_GAIN = 2.0 ** 14
LATENT_GAIN = 2.0 ** -7


def _case_id(case: tuple[str, str, int]) -> str:
    return f"{case[0]}-{case[1].replace(':', '_')}-tp{case[2]}"


def _build_program(kind: str, kv: str, tp: int):
    if kind == "swa_decode":
        g = m.Hy4MlaGeometry(heads=64 // tp, window_size=WINDOW, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=DECODE_ROWS, max_context=WINDOW, mode="decode", page_size=64)
    if kind == "swa_extend":
        g = m.Hy4MlaGeometry(heads=64 // tp, window_size=WINDOW, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=4096, max_context=262144, mode="extend", page_size=64)
    if kind == "dsa_decode":
        g = m.Hy4MlaGeometry(heads=32 // tp, window_size=None, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=4096, max_context=TOPK, mode="decode", page_size=1)
    if kind == "draft":
        g = m.Hy4MlaGeometry(heads=32 // tp, window_size=None, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=6 * 64, max_context=TOPK + 6, mode="decode", page_size=1)
    if kind == "dsa_partial":
        g = m.Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv)
        return m.compile_hy4_mla_dsa_partial_aot(
            g, max_rows=4096, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64
        )
    raise ValueError(kind)


def _decode_records_f64(records: torch.Tensor, kv: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent float64 decode from raw K1 packed i8 record bytes."""
    n = records.shape[0]
    rec = records.contiguous()
    codes = rec[:, :512].double().reshape(n, 8, 64)
    if kv == "i8:bf16":
        rope = rec[:, 512:640].contiguous().view(torch.bfloat16).double()
        cursor = 640
    else:
        rope_codes = rec[:, 512:576].double()
        cursor = 576
    scales = rec[:, cursor:cursor + 16].contiguous().view(torch.float16).double()
    cursor += 16
    if kv == "i8:i8":
        cursor = (cursor + 7) // 8 * 8
        meta = rec[:, cursor:cursor + 8].contiguous().view(torch.float32).double()
        rope = rope_codes * meta[:, :1] + meta[:, 1:2]
        cursor += 8
    zps = rec[:, cursor:cursor + 8].double()
    latent = ((codes - zps[:, :, None]) * scales[:, :, None]).reshape(n, 512)
    return latent, rope


def _attention_f64(q: torch.Tensor, latent: torch.Tensor, rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scores = (q.double() @ torch.cat([latent, rope], dim=-1).T) * (256.0 ** -0.5)
    return torch.softmax(scores, dim=-1) @ latent, torch.logsumexp(scores, dim=-1)


def _compare(out: torch.Tensor, lse: torch.Tensor, ref_out: torch.Tensor, ref_lse: torch.Tensor) -> dict[str, float]:
    o = out.double()
    cos = torch.nn.functional.cosine_similarity(o, ref_out, dim=-1).min().item()
    rel = ((o - ref_out).flatten(1).norm(dim=1) / ref_out.flatten(1).norm(dim=1).clamp_min(1e-12)).max().item()
    abs_err = (o - ref_out).abs().max().item()
    lse_err = (lse.double() - ref_lse).abs().max().item()
    return dict(min_cos=cos, max_rel=rel, max_abs=abs_err, max_lse_err=lse_err)


def _apply_extreme_q_rescale(query: torch.Tensor, pool: torch.Tensor, lay) -> None:
    """Exact power-of-two edits: query *= 2^14, latent scales *= 2^-7, RoPE /= 2^14."""
    query.mul_(Q_GAIN)
    rec = pool.view(-1, lay.record_bytes)
    so = int(lay.latent_scales_offset)
    scales = rec[:, so:so + 16].contiguous().view(torch.float16)
    rec[:, so:so + 16] = (scales.float() * LATENT_GAIN).to(torch.float16).view(torch.uint8)
    if lay.rope_fmt == "i8":
        mo = int(lay.rope_meta_offset)
        meta = rec[:, mo:mo + 8].contiguous().view(torch.float32)
        rec[:, mo:mo + 8] = (meta / Q_GAIN).view(torch.uint8)
    else:
        ro = int(lay.rope_payload_offset)
        rope = rec[:, ro:ro + 128].contiguous().view(torch.bfloat16)
        rec[:, ro:ro + 128] = (rope.float() / Q_GAIN).to(torch.bfloat16).view(torch.uint8)


def _run_case_with_oracle(
    kind: str,
    kv: str,
    tp: int,
    ctx: int,
    *,
    conc: int,
    q: int,
    extreme_q: bool = False,
    seed: int = 6,
    rows_pick: list[int] | None = None,
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = require_b12x()
    program = _build_program(kind, kv, tp)
    lay = parse_mla_kv_cache(kv, latent_dim=512, rope_dim=64)
    rb = lay.record_bytes
    swa = kind.startswith("swa")
    heads = 16 if kind == "dsa_partial" else ((64 if swa else 32) // tp)
    q_heads = 32 if kind == "dsa_partial" else heads
    rows = conc * q
    splits = 1 if kind == "swa_extend" else (4 if kind == "swa_decode" else 16)

    gen = torch.Generator(device="cpu").manual_seed(seed + ctx)
    query = torch.randn(rows, q_heads, 576, generator=gen).to(dev, torch.bfloat16)

    if swa:
        first_token = max(0, ctx - q - WINDOW + 1) // 64 * 64
        live_pages = (ctx + 63) // 64 - first_token // 64
        total_pages = conc * live_pages + 1
        pool = torch.empty((total_pages, 64, rb), dtype=torch.uint8, device=dev)
        pool[0].fill_(0xFF)  # Poison physical page 0 with NaN scales for out-of-window pages.
        phys = (torch.randperm(total_pages - 1, generator=gen) + 1).reshape(conc, live_pages)
        ptw = (ctx + 63) // 64
        table = torch.full((conc, ptw), 0, dtype=torch.int32, device=dev)
        table[:, first_token // 64:] = phys.to(dev, torch.int32)
        pool_tokens = live_pages * 64
        for c in range(conc):
            lat = (torch.randn(pool_tokens, 512, generator=gen) * 0.4).to(dev, torch.bfloat16)
            rope = (torch.randn(pool_tokens, 64, generator=gen) * 0.4).to(dev, torch.bfloat16)
            pool[phys[c].to(dev)] = pack_mla_record_torch(lat, rope, lay).reshape(live_pages, 64, rb)
        if extreme_q:
            # Rescale live pages only; keep page 0 poisoned with 0xFF.
            _apply_extreme_q_rescale(query, pool[1:], lay)
        lens = torch.full((conc,), ctx, dtype=torch.int32, device=dev)
        cu = torch.arange(0, rows + 1, q, dtype=torch.int32, device=dev)
        scalars = (rows, conc, ptw, splits)
    else:
        pool_tokens = min(ctx, 8192)
        pool = torch.empty((conc * pool_tokens, rb), dtype=torch.uint8, device=dev)
        for c in range(conc):
            lat = (torch.randn(pool_tokens, 512, generator=gen) * 0.4).to(dev, torch.bfloat16)
            rope = (torch.randn(pool_tokens, 64, generator=gen) * 0.4).to(dev, torch.bfloat16)
            at = c * pool_tokens
            pool[at:at + pool_tokens] = pack_mla_record_torch(lat, rope, lay)
        if extreme_q:
            _apply_extreme_q_rescale(query, pool, lay)
        ptw = 2054 if kind == "draft" else TOPK
        table = torch.full((rows, ptw), -1, dtype=torch.int32, device=dev)
        lens_list = []
        limit = ptw // 2 if kind == "dsa_partial" else ptw
        for r in range(rows):
            c = r // q
            end = ctx - q + (r % q) + 1
            take = max(1, min(end, limit, pool_tokens))
            pick = torch.randperm(pool_tokens, generator=gen)[:take] + c * pool_tokens
            table[r, :take] = pick.to(dev, torch.int32)
            lens_list.append(take)
        lens = torch.tensor(lens_list, dtype=torch.int32, device=dev)
        cu = torch.arange(rows + 1, dtype=torch.int32, device=dev)
        scalars = (rows, ptw, splits) if kind == "dsa_partial" else (rows, rows, ptw, splits)

    out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((rows, heads), float("nan"), dtype=torch.float32, device=dev)
    scratch_bytes = max(
        1024,
        max(program.scratch_bytes(min(rows, 4096)).values(), default=0),
        max(program.scratch_bytes(DECODE_ROWS).values(), default=0),
    )
    scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=dev)

    program.launch(query, pool, table, lens, cu, out, lse, scratch, scalars=scalars)
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out).all() and torch.isfinite(lse).all(), (kind, kv, tp, ctx, conc, q)
    assert torch.count_nonzero(out) > 0.9 * out.numel(), (kind, kv, tp)

    lse_nat = lse * math.log(2.0) if kind == "dsa_partial" else lse
    pick_rows = list(range(rows)) if rows_pick is None else rows_pick
    ref_outs, ref_lses = [], []
    for r in pick_rows:
        if swa:
            req = r // q
            end = ctx - q + (r % q) + 1
            begin = max(0, end - WINDOW)
            tokens = torch.arange(begin, end, device=dev)
            pages = table[req].long()[tokens // 64]
            records = pool[pages, tokens % 64]
            q_row = query[r]
        else:
            n = int(lens[r].item())
            records = pool[table[r, :n].long()]
            q_row = query[r, :16] if kind == "dsa_partial" else query[r]
        latent, rope = _decode_records_f64(records, kv)
        ro, rl = _attention_f64(q_row, latent, rope)
        ref_outs.append(ro)
        ref_lses.append(rl)

    got = _compare(out[pick_rows], lse_nat[pick_rows], torch.stack(ref_outs), torch.stack(ref_lses))
    return got, pool, table, query


@torch.inference_mode()
@pytest.mark.parametrize("kv", KVS)
@pytest.mark.parametrize("tp", (1, 2))
def test_extend_tail_padding_reads_a_live_page(kv: str, tp: int) -> None:
    """Masked tail-padding lanes in SWA extend must never read poisoned physical page 0."""
    for ctx, conc, q in ((700, 1, 64), (1500, 1, 70), (900, 40, 3)):
        rows = list(range(0, conc * q, 7)) + [conc * q - 1]
        got, pool, table, _ = _run_case_with_oracle(
            "swa_extend", kv, tp, ctx, conc=conc, q=q, extreme_q=False, rows_pick=rows
        )
        assert int(table.min().item()) == 0 and bool((pool[0] == 0xFF).all().item())
        assert got["min_cos"] >= COS_MIN and got["max_abs"] < ABS_MAX and got["max_lse_err"] < LSE_MAX, (
            kv, tp, ctx, conc, q, got
        )


@torch.inference_mode()
@pytest.mark.parametrize("case", ALL_18_PROGRAMS, ids=_case_id)
def test_extreme_q_oracle_all_18_programs(case: tuple[str, str, int]) -> None:
    """Query values past +-65504 (uniform 2^14 gain) against the float64 oracle at unchanged bars."""
    kind, kv, tp = case
    cells = {
        "swa_extend": [(700, 1, 150), (900, 3, 40)],
        "draft": [(2054, 5, 1), (97, 3, 1)],
    }.get(kind, [(8221, 3, 8), (513, 2, 6), (37, 2, 8), (2048, 2, 4)])
    for ctx, conc, q in cells:
        pick = list(range(0, conc * q, 11)) + [conc * q - 1] if conc * q > 32 else None
        got, _, _, query = _run_case_with_oracle(
            kind, kv, tp, ctx, conc=conc, q=q, extreme_q=True, rows_pick=pick
        )
        peak = float(query.float().abs().max().item())
        assert peak > 65504.0, (kind, kv, tp, ctx, peak)
        # Outputs carry the 2^-7 latent gain, so the absolute bar is scaled with them.
        assert got["min_cos"] >= COS_MIN and got["max_abs"] < ABS_MAX * LATENT_GAIN and got["max_lse_err"] < LSE_MAX, (
            kind, kv, tp, ctx, conc, q, peak, got
        )


@torch.inference_mode()
@pytest.mark.parametrize(
    "case",
    [
        ("dsa_decode", "i8:bf16", 1),
        ("dsa_decode", "i8:i8", 2),
        ("swa_decode", "i8:bf16", 1),
        ("swa_decode", "i8:i8", 2),
        ("dsa_partial", "i8:bf16", 2),
    ],
    ids=_case_id,
)
def test_i8_split_partial_merge_above_fp16_max(case: tuple[str, str, int]) -> None:
    """Multi-split i8 partials with finite values > 65504 (~1e5) must not overflow to inf."""
    dev = require_b12x()
    kind, kv, tp = case
    program = _build_program(kind, kv, tp)
    lay = parse_mla_kv_cache(kv, latent_dim=512, rope_dim=64)
    rb = lay.record_bytes
    swa = kind.startswith("swa")
    heads = 16 if kind == "dsa_partial" else ((64 if swa else 32) // tp)
    q_heads = 32 if kind == "dsa_partial" else heads
    ctx = 512 if swa else 256
    rows = 2
    splits = 4 if swa else 8

    # Zero queries -> uniform weights across splits; latent values ~100,000 (> FP16 max 65504)
    # represented by valid i8 records (FP16 scale ~512.0 * (code=200 - zp=0) = 102,400).
    query = torch.zeros((rows, q_heads, 576), dtype=torch.bfloat16, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(404 + tp)
    if swa:
        pages = (ctx + 63) // 64
        pool = torch.empty((pages, 64, rb), dtype=torch.uint8, device=dev)
        lat = (100_000.0 + torch.randn(pages * 64, 512, generator=gen) * 5_000.0).to(dev, torch.bfloat16)
        rope = torch.zeros((pages * 64, 64), dtype=torch.bfloat16, device=dev)
        pool[:] = pack_mla_record_torch(lat, rope, lay).reshape(pages, 64, rb)
        table = torch.arange(pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(1, pages).contiguous()
        lens = torch.tensor([ctx], dtype=torch.int32, device=dev)
        cu = torch.tensor([0, rows], dtype=torch.int32, device=dev)
        scalars = (rows, 1, pages, splits)
    else:
        pool = torch.empty((ctx, rb), dtype=torch.uint8, device=dev)
        lat = (100_000.0 + torch.randn(ctx, 512, generator=gen) * 5_000.0).to(dev, torch.bfloat16)
        rope = torch.zeros((ctx, 64), dtype=torch.bfloat16, device=dev)
        pool[:] = pack_mla_record_torch(lat, rope, lay)
        ptw = TOPK
        table = torch.full((rows, ptw), -1, dtype=torch.int32, device=dev)
        table[:, :ctx] = torch.arange(ctx, dtype=torch.int32, device=dev).unsqueeze(0)
        lens = torch.full((rows,), ctx, dtype=torch.int32, device=dev)
        cu = torch.arange(rows + 1, dtype=torch.int32, device=dev)
        scalars = (rows, ptw, splits) if kind == "dsa_partial" else (rows, rows, ptw, splits)

    out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((rows, heads), float("nan"), dtype=torch.float32, device=dev)
    scratch_bytes = max(
        1024,
        max(program.scratch_bytes(rows).values(), default=0),
        max(program.scratch_bytes(DECODE_ROWS).values(), default=0),
    )
    scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=dev)
    program.launch(query, pool, table, lens, cu, out, lse, scratch, scalars=scalars)
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out).all() and torch.isfinite(lse).all(), (kind, kv, tp)
    assert float(out.float().abs().min().item()) > 70_000.0, (kind, kv, tp, out.float().abs().min().item())

    lse_nat = lse * math.log(2.0) if kind == "dsa_partial" else lse
    ref_outs, ref_lses = [], []
    for r in range(rows):
        if swa:
            end = ctx - rows + r + 1
            records = pool.reshape(-1, rb)[:end]
            q_row = query[r]
        else:
            records = pool[:ctx]
            q_row = query[r, :16] if kind == "dsa_partial" else query[r]
        lat_f64, rope_f64 = _decode_records_f64(records, kv)
        ro, rl = _attention_f64(q_row, lat_f64, rope_f64)
        ref_outs.append(ro)
        ref_lses.append(rl)
    got = _compare(out, lse_nat, torch.stack(ref_outs), torch.stack(ref_lses))
    assert got["min_cos"] >= COS_MIN and got["max_rel"] < 0.01 and got["max_lse_err"] < LSE_MAX, (kind, kv, tp, got)


@torch.inference_mode()
@pytest.mark.parametrize(
    "case",
    [
        ("swa_extend", "i8:bf16", 1),
        ("swa_extend", "i8:i8", 2),
        ("dsa_decode", "i8:bf16", 1),
        ("dsa_decode", "i8:i8", 2),
        ("dsa_partial", "i8:bf16", 2),
        ("swa_decode", "i8:bf16", 1),
    ],
    ids=_case_id,
)
def test_i8_tiny_subnormal_scale_pv(case: tuple[str, str, int]) -> None:
    """Tiny subnormal FP16 KV scales (2^-24) must not underflow to zero in FP16 PV paths."""
    dev = require_b12x()
    kind, kv, tp = case
    program = _build_program(kind, kv, tp)
    lay = parse_mla_kv_cache(kv, latent_dim=512, rope_dim=64)
    rb = lay.record_bytes
    swa = kind.startswith("swa")
    heads = 16 if kind == "dsa_partial" else ((64 if swa else 32) // tp)
    q_heads = 32 if kind == "dsa_partial" else heads
    # 4 visible keys -> uniform prob = 0.25; scale = 2^-24, (code - zp) = 255 -> 0.25 * 2^-24 * 255 = 3.8e-6.
    # Also include a 5th key with a large normal scale (100.0) and suppressed score (prob ~ 0) in the same
    # 16-key slab to cover mixed normal + subnormal scale slabs.
    ctx = 5
    rows = 1
    splits = 1 if kind == "swa_extend" else 2

    # Craft raw records directly: keys 0..3 have scale = 2^-24 (FP16 bits 0x0001), zp = 0,
    # codes = 255 on key 0 and 0 on keys 1..3 (so exact output = 0.25 * 255 * 2^-24 = 3.7998e-6).
    # Key 4 has scale = 100.0 and negative RoPE dot product so its softmax weight is ~0.
    raw = torch.zeros((64, rb), dtype=torch.uint8, device=dev)
    so = int(lay.latent_scales_offset)
    zo = int(lay.latent_zps_offset)
    # Keys 0..3: scale = 2^-24 (u16 = 1), zp = 0
    raw[0:4, so:so + 16] = torch.full((4, 8), 1, dtype=torch.uint16, device=dev).view(torch.uint8)
    raw[0, :512] = 255
    raw[0:4, zo:zo + 8] = 0
    # Key 4: large scale = 100.0, codes = 200, RoPE = -10.0 so query RoPE = +10.0 suppresses key 4
    raw[4, :512] = 200
    raw[4, so:so + 16] = torch.full((8,), 100.0, dtype=torch.float16, device=dev).view(torch.uint8)
    raw[4, zo:zo + 8] = 0
    if lay.rope_fmt == "i8":
        mo = int(lay.rope_meta_offset)
        # Keys 0..3: rope = 0 (code=0, scale=0, offset=0); Key 4: rope = -10.0 (code=0, scale=0, offset=-10.0)
        raw[4, mo:mo + 8] = torch.tensor([0.0, -10.0], dtype=torch.float32, device=dev).view(torch.uint8)
    else:
        ro = int(lay.rope_payload_offset)
        raw[4, ro:ro + 128] = torch.full((64,), -10.0, dtype=torch.bfloat16, device=dev).view(torch.uint8)

    query = torch.zeros((rows, q_heads, 576), dtype=torch.bfloat16, device=dev)
    query[:, :, 512:] = 10.0  # Key 4 score = 64 * 10 * (-10) / 16 = -400 -> exp(-400) == 0

    if swa:
        pool = raw.unsqueeze(0).contiguous()  # [1, 64, rb]
        table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        lens = torch.tensor([ctx], dtype=torch.int32, device=dev)
        cu = torch.tensor([0, rows], dtype=torch.int32, device=dev)
        scalars = (rows, 1, 1, splits)
    else:
        pool = raw[:ctx].contiguous()
        ptw = TOPK
        table = torch.full((rows, ptw), -1, dtype=torch.int32, device=dev)
        table[0, :ctx] = torch.arange(ctx, dtype=torch.int32, device=dev)
        lens = torch.tensor([ctx], dtype=torch.int32, device=dev)
        cu = torch.tensor([0, rows], dtype=torch.int32, device=dev)
        scalars = (rows, ptw, splits) if kind == "dsa_partial" else (rows, rows, ptw, splits)

    out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((rows, heads), float("nan"), dtype=torch.float32, device=dev)
    scratch_bytes = max(
        1024,
        max(program.scratch_bytes(rows).values(), default=0),
        max(program.scratch_bytes(DECODE_ROWS).values(), default=0),
    )
    scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=dev)
    program.launch(query, pool, table, lens, cu, out, lse, scratch, scalars=scalars)
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out).all() and torch.isfinite(lse).all(), (kind, kv, tp)
    lat_f64, rope_f64 = _decode_records_f64(raw[:ctx], kv)
    q_row = query[0, :16] if kind == "dsa_partial" else query[0]
    ref_o, ref_l = _attention_f64(q_row, lat_f64, rope_f64)
    lse_nat = lse * math.log(2.0) if kind == "dsa_partial" else lse
    got = _compare(out, lse_nat, ref_o.unsqueeze(0), ref_l.unsqueeze(0))
    # Exact expected value is 0.25 * 255 * 2^-24 ~= 3.80e-6; must not underflow to zero.
    assert float(out.float().mean().item()) > 3.0e-6, (kind, kv, tp, out.float().mean().item(), ref_o.mean().item())
    assert got["min_cos"] >= COS_MIN and got["max_rel"] < 0.02 and got["max_lse_err"] < LSE_MAX, (kind, kv, tp, got)


@torch.inference_mode()
@pytest.mark.parametrize("kv", KVS)
def test_windowed_page_size_1_decode_past_window(kv: str) -> None:
    """Windowed page_size=1 decode with ctx > window_size must offset tokens by chunk_origin."""
    dev = require_b12x()
    g = m.Hy4MlaGeometry(heads=32, window_size=WINDOW, kv_cache=kv)
    program = m.compile_hy4_mla_attention_aot(g, max_rows=64, max_context=2048, mode="decode", page_size=1)
    lay = g.kv_layout
    rb = lay.record_bytes
    ctx = 900  # > WINDOW (512): visible_begin = 900 - 512 = 388
    rows = 3
    splits = 4

    gen = torch.Generator(device="cpu").manual_seed(606)
    query = (torch.randn(rows, 32, 576, generator=gen) * 1.5).to(dev, torch.bfloat16)
    # Slot 0 is poisoned (0xFF NaN scales); slots 1..ctx hold valid packed records.
    pool = torch.empty((ctx + 1, rb), dtype=torch.uint8, device=dev)
    pool[0].fill_(0xFF)
    lat = (torch.randn(ctx, 512, generator=gen) * 0.4).to(dev, torch.bfloat16)
    rope = (torch.randn(ctx, 64, generator=gen) * 0.4).to(dev, torch.bfloat16)
    pool[1:] = pack_mla_record_torch(lat, rope, lay)

    # Map evicted tokens (< ctx - rows - WINDOW) to poisoned slot 0; live tokens to shuffled slots.
    perm = torch.randperm(ctx, generator=gen) + 1
    table = perm.unsqueeze(0).expand(rows, ctx).contiguous().to(dev, torch.int32)
    evicted_end = max(0, ctx - rows - WINDOW)
    table[:, :evicted_end] = 0
    lens = torch.tensor([ctx - rows + r + 1 for r in range(rows)], dtype=torch.int32, device=dev)
    cu = torch.arange(rows + 1, dtype=torch.int32, device=dev)

    out = torch.full((rows, 32, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((rows, 32), float("nan"), dtype=torch.float32, device=dev)
    scratch = torch.empty(max(1024, max(program.scratch_bytes(rows).values(), default=0)), dtype=torch.uint8, device=dev)
    program.launch(query, pool, table, lens, cu, out, lse, scratch, scalars=(rows, rows, ctx, splits))
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out).all() and torch.isfinite(lse).all(), kv
    ref_outs, ref_lses = [], []
    for r in range(rows):
        end = int(lens[r].item())
        begin = max(0, end - WINDOW)
        records = pool[table[r, begin:end].long()]
        lat_f64, rope_f64 = _decode_records_f64(records, kv)
        ro, rl = _attention_f64(query[r], lat_f64, rope_f64)
        ref_outs.append(ro)
        ref_lses.append(rl)
    got = _compare(out, lse, torch.stack(ref_outs), torch.stack(ref_lses))
    assert got["min_cos"] >= COS_MIN and got["max_abs"] < ABS_MAX and got["max_lse_err"] < LSE_MAX, (kv, got)


@torch.inference_mode()
def test_hy4_attention_no_warp8_32h_qk_2i8() -> None:
    """_Hy4Attention(..., use_warp8_tma=False, qk_f16=False) 32-head path reloads sum_q from sum_q_addr."""
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    dev = require_b12x()
    kv = "i8:bf16"
    g = m.Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv)
    launch = m._Hy4Attention(
        g, 64, 2048, "decode", page_size=1, use_warp8_tma=False, qk_f16=False, pv_f16=True
    )
    assert launch.use_i8_decode_fast and launch.i8_has_h32 and (not launch.i8_use_warp8) and (not launch.i8_qk_f16)
    program = compile_program(
        launch,
        name="hy4_mla_test_no_warp8_32h_qk_2i8",
        operands=(
            Operand("query", torch.bfloat16, "[rows,32,576]"),
            Operand("kv_cache", torch.uint8, f"[pool_tokens,{g.record_bytes}]"),
            Operand("page_table", torch.int32, "[batch,page_table_width]", align=4),
            Operand("cache_seqlens", torch.int32, "[batch]", align=4),
            Operand("cu_seqlens_q", torch.int32, "[batch+1]", align=4),
            Operand("attn", torch.bfloat16, "[rows,32,512]", "out"),
            Operand("lse", torch.float32, "[rows,32]", "out", align=4),
            Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"),
        ),
        scalars=(Scalar("rows"), Scalar("batch"), Scalar("page_table_width", "int64"), Scalar("active_splits")),
        key=("test_no_warp8_32h_qk_2i8", g),
        scratch={"scratch": lambda r: m.hy4_attention_layout(g, r, max_context=2048, mode="decode")["scratch_bytes"]},
    )

    ctx = 192
    rows = 2
    splits = 4
    gen = torch.Generator(device="cpu").manual_seed(1212)
    query = (torch.randn(rows, 32, 576, generator=gen) * 1.5).to(dev, torch.bfloat16)
    lat = (torch.randn(ctx, 512, generator=gen) * 0.4 + 0.5).to(dev, torch.bfloat16)  # nonzero mean -> nonzero zp
    rope = (torch.randn(ctx, 64, generator=gen) * 0.4).to(dev, torch.bfloat16)
    pool = pack_mla_record_torch(lat, rope, g.kv_layout)
    table = torch.arange(ctx, dtype=torch.int32, device=dev).unsqueeze(0).expand(rows, ctx).contiguous()
    lens = torch.full((rows,), ctx, dtype=torch.int32, device=dev)
    cu = torch.arange(rows + 1, dtype=torch.int32, device=dev)
    out = torch.full((rows, 32, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((rows, 32), float("nan"), dtype=torch.float32, device=dev)
    scratch = torch.empty(max(1024, max(program.scratch_bytes(rows).values(), default=0)), dtype=torch.uint8, device=dev)

    program.launch(query, pool, table, lens, cu, out, lse, scratch, scalars=(rows, rows, ctx, splits))
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    lat_f64, rope_f64 = _decode_records_f64(pool, kv)
    ref_outs, ref_lses = [], []
    for r in range(rows):
        ro, rl = _attention_f64(query[r], lat_f64, rope_f64)
        ref_outs.append(ro)
        ref_lses.append(rl)
    got = _compare(out, lse, torch.stack(ref_outs), torch.stack(ref_lses))
    assert got["min_cos"] >= COS_MIN and got["max_abs"] < ABS_MAX and got["max_lse_err"] < LSE_MAX, got


@torch.inference_mode()
@pytest.mark.parametrize("kv", KVS)
def test_swa_decode_extreme_q_above_2p126(kv: str) -> None:
    """Finite BF16 queries with amax > 2^126 (~1e38) must not flush inv_s to 0 in SWA decode."""
    dev = require_b12x()
    program = _build_program("swa_decode", kv, 1)
    lay = parse_mla_kv_cache(kv, latent_dim=512, rope_dim=64)
    rb = lay.record_bytes
    ctx = 64
    rows = 1
    splits = 4

    # Construct a query with amax = 1e38 (> 2^126 ~= 8.5e37) on latent channels and zero RoPE.
    # Give key 0 positive latent values and keys 1..63 negative latent values so non-zero scores
    # strictly select key 0 (distinct from the uniform mean that zeroed Q would produce).
    query = torch.zeros((rows, 64, 576), dtype=torch.bfloat16, device=dev)
    query[:, :, :64] = torch.tensor(1.0e38, dtype=torch.bfloat16, device=dev)
    assert float(query.float().abs().max().item()) > (2.0 ** 126)

    # Small latent magnitudes so Q * K stays well below FP32 overflow (~1e38 * 1e-4 / 16 ~= 6e32).
    lat = torch.full((64, 512), -1.0e-4, dtype=torch.bfloat16, device=dev)
    lat[0, :64] = 1.0e-4
    lat[0, 64:] = 0.5
    lat[1:, 64:] = -0.5
    rope = torch.zeros((64, 64), dtype=torch.bfloat16, device=dev)
    pool = pack_mla_record_torch(lat, rope, lay).reshape(1, 64, rb).contiguous()
    table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    lens = torch.tensor([ctx], dtype=torch.int32, device=dev)
    cu = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    out = torch.full((rows, 64, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((rows, 64), float("nan"), dtype=torch.float32, device=dev)
    scratch = torch.empty(
        max(1024, max(program.scratch_bytes(DECODE_ROWS).values(), default=0)),
        dtype=torch.uint8,
        device=dev,
    )

    program.launch(query, pool, table, lens, cu, out, lse, scratch, scalars=(rows, 1, 1, splits))
    torch.cuda.synchronize(dev)

    assert torch.isfinite(out).all() and torch.isfinite(lse).all(), kv
    # If inv_s had flushed to 0, scores would all be 0 -> lse == ln(64) ~= 4.16 and out[:, :, 64:] ~= -0.484.
    # With non-zero quantized Q, key 0 wins cleanly -> out[:, :, 64:] ~= +0.5 and lse >> 100.
    assert float(lse.min().item()) > 1.0e30, (kv, float(lse.min().item()))
    assert float(out[:, :, 64:].float().mean().item()) > 0.45, (kv, float(out[:, :, 64:].float().mean().item()))


def test_hy4_i8_forward_rejects_invalid_stages_and_schedule_configs() -> None:
    """CPU validation: invalid stages_override and unsupported non-warp8 hpb=16 reg_q=False fail closed."""
    lay = parse_mla_kv_cache("i8:bf16", latent_dim=512, rope_dim=64)

    # Non-warp8 schedules stage Q in kv[1] / alternate slots 0 & 1 and require stages >= 2;
    # warp8 requires stages >= 1; all schedules reserve 4 token-mask slots (stages <= 4).
    with pytest.raises(ValueError, match="stages"):
        m._Hy4I8MlaForward(
            total_q_heads=64, num_heads=64, hpb=16, bi=32, page_size=64, window_size=512,
            max_splits=4, kv_layout=lay, use_warp8_tma=False, reg_q=True, stages_override=1,
        )
    with pytest.raises(ValueError, match="stages"):
        m._Hy4I8MlaForward(
            total_q_heads=32, num_heads=32, hpb=32, bi=32, page_size=1, window_size=None,
            max_splits=16, kv_layout=lay, use_warp8_tma=False, reg_q=False, stages_override=1,
        )
    with pytest.raises(ValueError, match="stages"):
        m._Hy4I8MlaForward(
            total_q_heads=16, num_heads=16, hpb=16, bi=32, page_size=1, window_size=None,
            max_splits=16, kv_layout=lay, use_warp8_tma=True, stages_override=0,
        )
    with pytest.raises(ValueError, match="stages"):
        m._Hy4I8MlaForward(
            total_q_heads=16, num_heads=16, hpb=16, bi=32, page_size=1, window_size=None,
            max_splits=16, kv_layout=lay, use_warp8_tma=True, stages_override=5,
        )

    # Unsupported non-warp8 hpb=16 with reg_q=False must fail closed instead of allocating 2048B qk_part.
    with pytest.raises(ValueError, match="reg_q=False"):
        m._Hy4I8MlaForward(
            total_q_heads=16, num_heads=16, hpb=16, bi=32, page_size=1, window_size=None,
            max_splits=16, kv_layout=lay, use_warp8_tma=False, reg_q=False,
        )
