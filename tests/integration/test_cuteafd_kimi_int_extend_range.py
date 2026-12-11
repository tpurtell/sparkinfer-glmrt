"""Range safety of the Kimi K1 int extend reader.

A K1 record is legal for any BF16 latent (its FP16 group scale reaches 65504,
so a dequantized value can reach 255 * 65504) and a query is arbitrary BF16.
The extend kernel runs BF16 tensor-core math with FP32 accumulation, so it
must stay finite and BF16-tier accurate against the FP32 oracle on all of it:
latent groups up to 1e6, groups down to 1e-6, queries up to 1e6, and a query
row whose features span twelve decades.

Run as a script to print the table:
    python3 tests/integration/test_cuteafd_kimi_int_extend_range.py
"""

from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
from tests.integration.test_cuteafd_mla_k2_int_bf16 import _dense_mla_fp32_oracle
from tests.conftest import require_b12x

FORMATS = ("i8:bf16", "i8:i8", "i4:bf16", "i4:i8")
# name -> (latent magnitude of group 2, query magnitude on group 5).  The
# scaled latent group is matched by a small query there (and the scaled query
# features by small latents) so the FP32 scores stay finite and non-degenerate.
CASES = {
    "control": (None, None),
    "latent_6e4": (6.0e4, None),
    "latent_1e5": (1.0e5, None),
    "latent_1e6": (1.0e6, None),
    "latent_1e-4": (1.0e-4, None),
    "latent_1e-6": (1.0e-6, None),
    "query_3e4": (None, 3.0e4),
    "query_7e4": (None, 7.0e4),
    "query_1e6": (None, 1.0e6),
}
# Query spans.  ``query_1e12_span``: one group's query features are 1e12 against
# 0.3 elsewhere (its latents 1e-13, so the FP32 scores stay ordinary); an
# operand format narrower than BF16's exponent range, scaled per row, drops the
# other groups' score terms.  ``query_1e12_in_group``: every other feature of
# that group is 1e12 (their latents exactly zero) and the rest stay 0.3 against
# ordinary latents, so a per-group scaling fails as well.
SPAN_CASES = {"query_1e12_span": (None, 1.0e12), "query_1e12_in_group": (None, -1.0e12)}
CASES_ALL = {**CASES, **SPAN_CASES}
# BF16-tier bound against the FP32 oracle: the reader measures 0.0023-0.0026 on
# every case; the K2 reader gate is 0.008.
RMSE_BOUND = 0.004
ROWS, CTX, PAGES = 8, 200, 4


def _inputs(kv_cache: str, case: str):
    lat_mag, q_mag = CASES_ALL[case]
    gen = torch.Generator(device="cuda").manual_seed(977)
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    slots = PAGES * 64
    lat = torch.randn((slots, 512), generator=gen, device="cuda") * 0.5
    rope = torch.randn((slots, 64), generator=gen, device="cuda") * 0.5
    q = torch.randn((ROWS, 96, 576), generator=gen, device="cuda") * 0.3
    if lat_mag is not None:
        lat[:, 128:192] = torch.randn((slots, 64), generator=gen, device="cuda") * (lat_mag / 3.0)
        lat[:, 128:192].clamp_(-lat_mag, lat_mag)
        q[:, :, 128:192] *= 0.1 / lat_mag
    if q_mag is not None and q_mag < 0:
        big = -q_mag
        q[:, :, 320:384:2] = torch.randn((ROWS, 96, 32), generator=gen, device="cuda").clamp_(-3, 3) * (big / 3.0)
        lat[:, 320:384:2] = 0.0
    elif q_mag is not None:
        q[:, :, 320:384] = torch.randn((ROWS, 96, 64), generator=gen, device="cuda") * (q_mag / 3.0)
        q[:, :, 320:384].clamp_(-q_mag, q_mag)
        lat[:, 320:384] *= 0.1 / q_mag
    lat = lat.to(torch.bfloat16)
    rope = rope.to(torch.bfloat16)
    q = q.to(torch.bfloat16).contiguous()
    cache = pack_mla_record_torch(lat, rope, lay).view(PAGES, 64, lay.record_bytes).contiguous()
    page_table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")
    cache_seqlens = torch.tensor([CTX], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, ROWS], dtype=torch.int32, device="cuda")
    return q, cache, page_table, cache_seqlens, cu


def _exact_record_reference(q, cache, page_table, kv_cache, softmax_scale):
    """FP64 attention over the records' unrounded ``(code - zp) * scale`` latents."""
    from b12x.attention._shared.kv_int_quant import unpack_mla_record_torch

    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    pos = torch.arange(CTX, device="cuda")
    slots = page_table[0, pos // 64].long() * 64 + pos % 64
    recs = cache.view(-1, lay.record_bytes)[slots]
    _, rope = unpack_mla_record_torch(recs, lay)
    payload = recs[:, : lay.latent_payload_bytes]
    if lay.content_fmt == "i4":
        codes = torch.stack([payload & 0xF, payload >> 4], dim=-1).reshape(CTX, 512)
        zb = recs[:, lay.latent_zps_offset : lay.latent_zps_offset + 4]
        zps = torch.stack([zb & 0xF, zb >> 4], dim=-1).reshape(CTX, 8)
    else:
        codes = payload
        zps = recs[:, lay.latent_zps_offset : lay.latent_zps_offset + 8]
    scales = recs[:, lay.latent_scales_offset : lay.latent_scales_offset + 16].contiguous().view(torch.float16)
    lat = ((codes.double().view(CTX, 8, 64) - zps.double()[:, :, None]) * scales.double()[:, :, None]).view(CTX, 512)
    keys = torch.cat([lat, rope.double()], dim=-1)
    out = []
    for r in range(ROWS):
        hi = CTX - ROWS + r + 1
        p = torch.softmax(q[r].double() @ keys[:hi].T * softmax_scale, dim=-1)
        out.append(p @ lat[:hi])
    return torch.stack(out)


def _run(kv_cache: str, case: str):
    q, cache, page_table, cache_seqlens, cu = _inputs(kv_cache, case)
    g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
    prog = compile_kimi_dense_mla_aot(g, max_rows=ROWS, max_context=256, mode="extend")
    attn = torch.full((ROWS, 96, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((ROWS, 96), dtype=torch.float32, device="cuda")
    scratch = torch.empty((1024,), dtype=torch.uint8, device="cuda")
    prog.launch(q, cache, page_table, cache_seqlens, cu, attn, lse, scratch,
                scalars=(ROWS, 1, page_table.shape[1], 1))
    torch.cuda.synchronize()
    oracle = _dense_mla_fp32_oracle(q, cache, page_table, cache_seqlens, cu, kv_cache=kv_cache,
                                    page_rows=64, softmax_scale=g.softmax_scale)
    assert torch.isfinite(oracle).all(), "case construction: the FP32 oracle must be finite"
    out = attn.float()
    finite = bool(torch.isfinite(out).all().item())
    bad = int((~torch.isfinite(out)).sum().item())
    safe = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    diff = (safe - oracle).double()
    rmse = float((diff.pow(2).sum() / oracle.double().pow(2).sum().clamp_min(1e-300)).sqrt().item())
    cos = float(torch.nn.functional.cosine_similarity(
        safe.double().flatten(), oracle.double().flatten(), dim=0).item())
    exact = _exact_record_reference(q, cache, page_table, kv_cache, g.softmax_scale)
    rmse_exact = float(((safe.double() - exact).pow(2).sum()
                        / exact.pow(2).sum().clamp_min(1e-300)).sqrt().item())
    return {"finite": finite, "nonfinite": bad, "cos": cos, "rmse": rmse, "rmse_exact": rmse_exact,
            "max_abs_err": float(diff.abs().max().item()),
            "max_abs_ref": float(oracle.abs().max().item())}


@pytest.mark.parametrize("case", list(CASES_ALL))
@pytest.mark.parametrize("kv_cache", FORMATS)
def test_extend_is_finite_and_bf16_tier_over_the_legal_range(kv_cache, case):
    require_b12x()
    r = _run(kv_cache, case)
    assert r["finite"], f"{kv_cache} {case}: {r['nonfinite']} Inf/NaN outputs"
    assert r["cos"] > 0.9999, f"{kv_cache} {case}: cos {r['cos']:.7f}"
    assert r["rmse"] < RMSE_BOUND, f"{kv_cache} {case}: rRMSE {r['rmse']:.6f}"


if __name__ == "__main__":
    print(f"{'format':<8} {'case':<16} finite rRMSE(unpack) rRMSE(exact) max|err|")
    for kv in FORMATS:
        for case in CASES_ALL:
            r = _run(kv, case)
            print(f"{kv:<8} {case:<16} {str(r['finite']):<6} {r['rmse']:.6f}      {r['rmse_exact']:.6f}     {r['max_abs_err']:.3e}", flush=True)
