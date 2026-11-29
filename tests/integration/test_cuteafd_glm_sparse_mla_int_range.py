"""Range safety of the GLM sparse MLA K1 int readers (decode and prefill).

A K1 record is legal for any BF16 latent (its FP16 group scale reaches 65504,
so a dequantized value can reach 255 * 65504) and a query is arbitrary BF16.
The readers run BF16 tensor-core math with FP32 accumulation and must stay
finite and BF16-tier accurate against the FP32 oracle on all of it: 64-wide
latent groups at |x| = 6e4, 1e5 and 1e6 (with the matching query features zero
or tiny so the scores stay ordinary) and a query group at 1e12 against 0.3
elsewhere.  Record slot 0 is 0xFF-poisoned and referenced only through masked
indices; outputs start NaN-filled.
"""

from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
from tests.integration.test_cuteafd_mla_k2_int_bf16 import _cosine, _rel_rmse, _sparse_mla_fp32_oracle

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

FAMILIES = {
    "glm53": (GLM53, 64, ("i8:bf16", "i8:i8", "i4:bf16", "i4:i8")),
    "glmf": (GLM53_FLASH, 0, ("i8", "i4")),
}
# (latent or query magnitude, query mode)
CASES = [(m, q) for m in (6.0e4, 1.0e5, 1.0e6) for q in ("q0", "qsmall")] + [(1.0e12, "qspan")]
ROUTES = (("decode", 64), ("prefill", 8))
# The readers measure 0.0023-0.0027 on every case; the K2 reader gate is 0.008.
RMSE_BOUND = 0.004
PARAMS = [
    pytest.param(fam, kv, route, max_rows, mag, qmode, id=f"{fam}-{kv}-{route}-{mag:.0e}-{qmode}")
    for fam, (_, _, fmts) in FAMILIES.items()
    for kv in fmts
    for route, max_rows in ROUTES
    for mag, qmode in CASES
]


@pytest.mark.parametrize("fam,kv_cache,route,max_rows,mag,qmode", PARAMS)
def test_sparse_mla_int_reader_is_finite_and_bf16_tier_over_the_legal_range(
    fam, kv_cache, route, max_rows, mag, qmode
):
    g, rope_dim, _ = FAMILIES[fam]
    topk = int(getattr(g, "sparse_topk", g.index_topk))
    lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    gen = torch.Generator(device="cuda").manual_seed(77)
    pages = 16
    slots = pages * g.page_rows
    lat = torch.randn((slots, 512), generator=gen, device="cuda") * 0.5
    rope = (torch.randn((slots, rope_dim), generator=gen, device="cuda") * 0.5).to(torch.bfloat16) if rope_dim else None
    rows = 4
    q = torch.randn((rows, g.heads, 512 + rope_dim), generator=gen, device="cuda") * 0.3
    if qmode == "qspan":
        q[:, :, 320:384] = torch.randn((rows, g.heads, 64), generator=gen, device="cuda").clamp_(-3, 3) * (mag / 3.0)
        lat[:, 320:384] *= 1e-13
    else:
        big = torch.sign(torch.randn((slots, 64), generator=gen, device="cuda")) * mag * (
            0.5 + 0.5 * torch.rand((slots, 64), generator=gen, device="cuda"))
        lat[:, 128:192] = big
        lat[::7, 320:384] = big[::7] * 0.5
        q[:, :, 128:192] *= 0.0 if qmode == "q0" else 1e-6
        q[:, :, 320:384] *= 0.0 if qmode == "q0" else 1e-6
    q = q.to(torch.bfloat16)
    cache = pack_mla_record_torch(lat.to(torch.bfloat16), rope, lay).view(
        pages, g.page_rows * lay.record_bytes).contiguous()
    cache[0, : lay.record_bytes].fill_(0xFF)

    indices = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([topk, 137, 64, 700], dtype=torch.int32, device="cuda")
    for r in range(rows):
        ln = int(lengths[r].item())
        indices[r, :ln] = torch.randint(1, slots, (ln,), generator=gen, dtype=torch.int32, device="cuda")
        indices[r, 3] = -1

    prog = compile_glm_sparse_mla_aot(g, route=route, max_rows=max_rows, kv_cache=kv_cache)
    scratch = torch.empty((max(1024, prog.scratch_bytes(max_rows)["scratch"]),), dtype=torch.uint8, device="cuda")
    out = torch.full((rows, g.heads, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    prog.launch(q, cache, indices, lengths, out, scratch,
                scalars=((rows, max_rows) if route == "decode" else (rows,)))
    torch.cuda.synchronize()

    oracle = _sparse_mla_fp32_oracle(q, cache, indices, lengths, kv_cache=kv_cache, page_rows=g.page_rows,
                                     softmax_scale=g.softmax_scale, rope_dim=rope_dim)
    assert torch.isfinite(oracle).all(), "case construction: the FP32 oracle must be finite"
    assert torch.isfinite(out).all(), f"{int((~torch.isfinite(out)).sum())} Inf/NaN outputs"
    assert _cosine(out, oracle) > 0.9999
    assert _rel_rmse(out, oracle) < RMSE_BOUND, f"rRMSE {_rel_rmse(out, oracle):.6f}"
