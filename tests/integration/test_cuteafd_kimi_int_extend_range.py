"""Range safety of the Kimi K1 int extend latent math.

A K1 record is legal for any BF16 latent (its FP16 group scale reaches 65504,
so a dequantized value can reach 255 * 65504) and a query is arbitrary BF16.
The ``f16`` build must stay finite on all of it and must not be less accurate
against the FP32 oracle than the ``bf16`` build on the same inputs.

Two references are scored.  ``_dense_mla_fp32_oracle`` attends the K1 unpack
oracle's values, which are the dequantized latents rounded to BF16 (exactly
what the ``bf16`` build feeds its value MMA).  The exact-record reference
attends ``(code - zp) * scale`` unrounded, which is what the ``f16`` build
feeds: against it the f16 build must be at least as accurate outright.

Run as a script to print the comparison table:
    python3 tests/integration/test_cuteafd_kimi_int_extend_range.py
"""

from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
from tests.integration.test_cuteafd_mla_k2_int_bf16 import _dense_mla_fp32_oracle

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
# Known accuracy limit of an FP16 query operand (see dense_mla._prefill_int):
# the row is normalized by one power of two, so latent features more than 2^28
# below the row maximum lose bits and those 2^39 below it vanish.  Here one
# group's features are 1e12 against 0.3 elsewhere (and its latents 1e-13, so
# the FP32 scores stay ordinary): the f16 build stays finite but drops the
# other groups' score terms; the bf16 build is exact.  Finite-only for f16.
SPAN_CASES = {"query_1e12_span": (None, 1.0e12)}
CASES_ALL = {**CASES, **SPAN_CASES}
# Against the BF16-rounded unpack oracle the f16 build is charged the oracle's
# own rounding of V, which it does not reproduce: one BF16 round-to-nearest,
# at most 2^-9 relative and 2^-9 / sqrt(3) RMS per value, uncorrelated with
# every other error.  The allowance adds exactly that in quadrature (about
# +10% at the shared 0.0024 floor); measured excess is 2-9%.
V_ROUNDING_RMS = 2.0 ** -9 / 3.0 ** 0.5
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
    if q_mag is not None:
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


def _run(kv_cache: str, case: str, math: str):
    q, cache, page_table, cache_seqlens, cu = _inputs(kv_cache, case)
    g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
    prog = compile_kimi_dense_mla_aot(g, max_rows=ROWS, max_context=256, mode="extend",
                                      int_extend_math=math)
    assert prog.geometry["int_extend_math"] == math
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


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("kv_cache", FORMATS)
def test_f16_extend_is_finite_and_no_worse_than_bf16(kv_cache, case):
    f16 = _run(kv_cache, case, "f16")
    bf16 = _run(kv_cache, case, "bf16")
    assert bf16["finite"], f"{kv_cache} {case}: bf16 build non-finite ({bf16})"
    assert f16["finite"], f"{kv_cache} {case}: f16 build produced {f16['nonfinite']} Inf/NaN"
    allowed = (bf16["rmse"] ** 2 + V_ROUNDING_RMS ** 2) ** 0.5
    assert f16["rmse"] <= allowed, (
        f"{kv_cache} {case}: f16 rRMSE {f16['rmse']:.6f} > bf16 {bf16['rmse']:.6f} (+V rounding {allowed:.6f})"
    )
    assert f16["rmse_exact"] <= bf16["rmse_exact"], (
        f"{kv_cache} {case}: exact-record rRMSE f16 {f16['rmse_exact']:.6f} > bf16 {bf16['rmse_exact']:.6f}"
    )
    assert f16["cos"] > 0.9999


@pytest.mark.parametrize("kv_cache", FORMATS)
def test_f16_extend_query_span_beyond_fp16_is_finite(kv_cache):
    f16 = _run(kv_cache, "query_1e12_span", "f16")
    bf16 = _run(kv_cache, "query_1e12_span", "bf16")
    assert bf16["finite"] and bf16["cos"] > 0.9999
    assert f16["finite"], f"{kv_cache}: f16 build produced {f16['nonfinite']} Inf/NaN"


def test_default_and_switch_identity():
    from b12x.integration.cuteafd.kimi_mla_prefill_int import (
        DEFAULT_INT_EXTEND_MATH, INT_EXTEND_MATH_ENV, resolve_int_extend_math)

    assert DEFAULT_INT_EXTEND_MATH == "bf16"
    import os
    if not os.environ.get(INT_EXTEND_MATH_ENV):
        assert resolve_int_extend_math(None) == DEFAULT_INT_EXTEND_MATH
    assert resolve_int_extend_math("bf16") == "bf16"
    assert resolve_int_extend_math("f16") == "f16"
    with pytest.raises(ValueError):
        resolve_int_extend_math("fp32")
    g = KimiMlaGeometry(heads=96, kv_cache="i8:bf16")
    a = compile_kimi_dense_mla_aot(g, max_rows=ROWS, max_context=256, mode="extend", int_extend_math="f16")
    b = compile_kimi_dense_mla_aot(g, max_rows=ROWS, max_context=256, mode="extend", int_extend_math="bf16")
    assert a.compiled is not b.compiled


if __name__ == "__main__":
    import sys

    maths = sys.argv[1].split(",") if len(sys.argv) > 1 else ["bf16", "f16"]
    print(f"{'format':<8} {'case':<12} " + " | ".join(f"{m:>5}: finite rRMSE(unpack) rRMSE(exact) max|err|" for m in maths))
    for kv in FORMATS:
        for case in CASES_ALL:
            cells = []
            for m in maths:
                r = _run(kv, case, m)
                cells.append(f"{m:>5}: {str(r['finite']):<6} {r['rmse']:.6f}      {r['rmse_exact']:.6f}     {r['max_abs_err']:.3e}")
            print(f"{kv:<8} {case:<12} " + " | ".join(cells), flush=True)
