"""Bitwise oracle, per-row split-K batch-invariance, and verify-vs-decode checks for Inkling global attention."""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from ..conftest import require_b12x


def _pack_and_dequant_fp8(k: torch.Tensor, v: torch.Tensor, g):
    """Pack BF16 K/V [context, kv_heads, 128] into native FP8 records and return (fp8_cache, bf16_dequant_cache)."""
    from b12x.integration.cuteafd.inkling2_attention import record_bytes
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    context = k.shape[0]
    pages = (context + g.page_rows - 1) // g.page_rows
    slots = torch.arange(context, device="cuda", dtype=torch.int64)
    fp8_cache = torch.zeros((pages * g.page_rows, record_bytes(g, "fp8")), dtype=torch.uint8, device="cuda")
    pack = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=torch.bfloat16,
        max_rows=max(context, 4096), kv_format="fp8",
    )
    pack.launch(k.contiguous(), v.contiguous(), slots, fp8_cache, scalars=(context,))
    torch.cuda.synchronize()

    # Exact host-equivalent dequantization matching _e4m3x8_scaled_bf16: bf16(f32(e4m3) * f32(scale)).
    plane_bytes = g.kv_heads * g.head_dim
    scales = fp8_cache[:, 2 * plane_bytes:].contiguous().view(torch.float32).reshape(-1, 2, g.kv_heads)
    bf16_cache = torch.zeros((pages * g.page_rows, g.record_elems), dtype=torch.bfloat16, device="cuda")
    for plane in range(2):
        raw = fp8_cache[:, plane * plane_bytes:(plane + 1) * plane_bytes].contiguous()
        e4m3 = raw.view(torch.float8_e4m3fn).float().reshape(-1, g.kv_heads, g.head_dim)
        deq = (e4m3 * scales[:, plane, :, None]).to(torch.bfloat16).reshape(-1, plane_bytes)
        bf16_cache[:, plane * plane_bytes:(plane + 1) * plane_bytes] = deq
    return fp8_cache, bf16_cache


def _launch_global(program, q, cache, positions, tables, indices, first, tile_rows, rel, sinks,
                   scratch=None, sm_count=None):
    out = torch.empty_like(q)
    rows = q.shape[0]
    if scratch is None:
        scratch = torch.empty(max(program.scratch_bytes(rows)["scratch"], 1024), dtype=torch.uint8, device="cuda")
    scalars = (rows, tables.shape[-1], tile_rows.shape[0])
    if sm_count is not None and program.geometry.get("runtime_sm_count"):
        scalars = (*scalars, sm_count)
    program.launch(q, cache, positions, tables, indices, first, tile_rows, rel, sinks, out, scratch, scalars=scalars)
    return out


@pytest.mark.parametrize("geom_name", ["small_tp1", "small_tp2", "mini"])
@pytest.mark.parametrize("context", [400, 512, 513, 2131, 4096, 8192, 16384])
def test_fp8_global_decode_bit_identical_to_dequant_bf16(geom_name, context):
    """Async cp.async FP8 decode matches BF16 decode over dequantized FP8 KV bit-for-bit across
    per-row split counts n=1..32, and rows with n==1 leave split scratch untouched."""
    require_b12x()
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, row_splits

    geoms = {
        "small_tp1": INKLING2_SMALL,
        "small_tp2": replace(INKLING2_SMALL, heads=24, kv_heads=4),
        "mini": INKLING2_MINI,
    }
    g = geoms[geom_name]
    torch.manual_seed(1701 + context)
    rows = 5
    pages = (context + g.page_rows - 1) // g.page_rows
    k = torch.randn((context, g.kv_heads, g.head_dim), device="cuda").bfloat16()
    v = torch.randn_like(k)
    fp8_cache, bf16_cache = _pack_and_dequant_fp8(k, v, g)

    # Permute pages to exercise non-contiguous page table lookup.
    perm = torch.randperm(pages, device="cuda").int()
    fp8_perm = torch.zeros_like(fp8_cache)
    bf16_perm = torch.zeros_like(bf16_cache)
    for logical in range(pages):
        phys = int(perm[logical])
        fp8_perm[phys * g.page_rows:(phys + 1) * g.page_rows] = fp8_cache[logical * g.page_rows:(logical + 1) * g.page_rows]
        bf16_perm[phys * g.page_rows:(phys + 1) * g.page_rows] = bf16_cache[logical * g.page_rows:(logical + 1) * g.page_rows]

    tables = perm[None, :].contiguous()
    positions = torch.arange(context - rows, context, device="cuda", dtype=torch.int64)
    indices = torch.zeros(rows, device="cuda", dtype=torch.int32)
    first = torch.zeros(rows, device="cuda", dtype=torch.int32)
    tile_rows = torch.arange(rows, device="cuda", dtype=torch.int32)
    q = torch.randn((rows, g.heads, g.head_dim), device="cuda").bfloat16()
    rel = (torch.randn((rows, g.heads, g.rel_extent), device="cuda") * 2.0).bfloat16()
    sinks = (torch.randn((rows, g.heads), device="cuda") + 4.0).float()

    prog_fp8 = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format="fp8")
    prog_bf16 = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format="bf16")
    scratch_fp8 = torch.full((max(prog_fp8.scratch_bytes(rows)["scratch"], 1024),), 0xA5, dtype=torch.uint8, device="cuda")
    out_fp8 = _launch_global(prog_fp8, q, fp8_perm, positions, tables, indices, first, tile_rows, rel, sinks, scratch=scratch_fp8)
    out_bf16 = _launch_global(prog_bf16, q, bf16_perm, positions, tables, indices, first, tile_rows, rel, sinks)
    torch.cuda.synchronize()
    assert torch.equal(out_fp8, out_bf16), (
        f"{geom_name} ctx={context}: max diff {(out_fp8.float() - out_bf16.float()).abs().max().item()}"
    )
    if all(row_splits(int(p) + 1) == 1 for p in positions.tolist()):
        assert torch.all(scratch_fp8 == 0xA5), f"{geom_name} ctx={context}: n==1 rows unexpectedly wrote scratch"


@pytest.mark.parametrize("geom_name", ["small_tp1", "small_tp2"])
@pytest.mark.parametrize("rows", [1, 17, 137])
def test_fp8_global_prefill_bit_identical_to_dequant_bf16(geom_name, rows):
    """2-stage pipelined async FP8 prefill matches BF16 prefill over dequantized FP8 KV bit-for-bit."""
    require_b12x()
    from b12x.integration.cuteafd import INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, prefill_tokens

    g = INKLING2_SMALL if geom_name == "small_tp1" else replace(INKLING2_SMALL, heads=24, kv_heads=4)
    torch.manual_seed(1801 + rows)
    context = 1403  # crosses rel_extent=1024 and non-page-aligned
    pages = (context + g.page_rows - 1) // g.page_rows
    k = torch.randn((context, g.kv_heads, g.head_dim), device="cuda").bfloat16()
    v = torch.randn_like(k)
    fp8_cache, bf16_cache = _pack_and_dequant_fp8(k, v, g)

    tables = torch.arange(pages, device="cuda", dtype=torch.int32)[None, :].contiguous()
    positions = torch.arange(context - rows, context, device="cuda", dtype=torch.int64)
    indices = torch.zeros(rows, device="cuda", dtype=torch.int32)
    first = torch.zeros(rows, device="cuda", dtype=torch.int32)
    tile_rows = torch.arange(0, rows, prefill_tokens(g), device="cuda", dtype=torch.int32)
    q = torch.randn((rows, g.heads, g.head_dim), device="cuda").bfloat16()
    rel = (torch.randn((rows, g.heads, g.rel_extent), device="cuda") * 2.0).bfloat16()
    sinks = (torch.randn((rows, g.heads), device="cuda") + 4.0).float()

    prog_fp8 = compile_inkling2_attention_aot(g, kind="global", route="prefill", max_rows=4096, kv_format="fp8")
    prog_bf16 = compile_inkling2_attention_aot(g, kind="global", route="prefill", max_rows=4096, kv_format="bf16")
    out_fp8 = _launch_global(prog_fp8, q, fp8_cache, positions, tables, indices, first, tile_rows, rel, sinks)
    out_bf16 = _launch_global(prog_bf16, q, bf16_cache, positions, tables, indices, first, tile_rows, rel, sinks)
    torch.cuda.synchronize()
    assert torch.equal(out_fp8, out_bf16), (
        f"{geom_name} prefill rows={rows}: max diff {(out_fp8.float() - out_bf16.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("geom_name", ["small_tp1", "mini"])
@pytest.mark.parametrize("sm_count", [None, 48, 84, 170, 188])
def test_fp8_global_decode_batch_invariance(geom_name, sm_count):
    """Same row run alone vs packed with BOTH shorter and longer rows produces 0 bit differences
    under both live device SM count and simulated SM tiers (GB10 48, 84, RTX 5090 170, PRO 6000 188)."""
    require_b12x()
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot

    g = INKLING2_SMALL if geom_name == "small_tp1" else INKLING2_MINI
    torch.manual_seed(1901 if geom_name == "small_tp1" else 1902)
    max_ctx = 17000
    pages = (max_ctx + g.page_rows - 1) // g.page_rows
    k = torch.randn((max_ctx, g.kv_heads, g.head_dim), device="cuda").bfloat16()
    v = torch.randn_like(k)
    fp8_cache, _ = _pack_and_dequant_fp8(k, v, g)
    tables = torch.arange(pages, device="cuda", dtype=torch.int32)[None, :].contiguous()
    prog = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format="fp8")

    # Target positions covering n=1, n=1->2 edge, n=2->3 edge, n=8->9 edge, n=16, n=32.
    target_positions = [399, 511, 512, 1023, 1024, 4095, 4096, 8191, 16383]
    # Pack with a very short row (n=1) AND a very long row (n=32) plus intermediate rows.
    batch_positions = [64, *target_positions, 16999, 128, 16500]
    n_batch = len(batch_positions)
    q_batch = torch.randn((n_batch, g.heads, g.head_dim), device="cuda").bfloat16()
    rel_batch = (torch.randn((n_batch, g.heads, g.rel_extent), device="cuda") * 2.0).bfloat16()
    sinks_batch = (torch.randn((n_batch, g.heads), device="cuda") + 4.0).float()
    pos_batch = torch.tensor(batch_positions, device="cuda", dtype=torch.int64)
    idx_batch = torch.zeros(n_batch, device="cuda", dtype=torch.int32)
    first_batch = torch.arange(n_batch, device="cuda", dtype=torch.int32)
    tiles_batch = torch.arange(n_batch, device="cuda", dtype=torch.int32)

    out_batch = _launch_global(prog, q_batch, fp8_cache, pos_batch, tables, idx_batch, first_batch, tiles_batch,
                               rel_batch, sinks_batch, sm_count=sm_count)
    torch.cuda.synchronize()

    z1 = torch.zeros(1, device="cuda", dtype=torch.int32)
    for row_idx in range(1, 1 + len(target_positions)):
        out_alone = _launch_global(
            prog,
            q_batch[row_idx:row_idx + 1].contiguous(),
            fp8_cache,
            pos_batch[row_idx:row_idx + 1].contiguous(),
            tables, z1, z1, z1,
            rel_batch[row_idx:row_idx + 1].contiguous(),
            sinks_batch[row_idx:row_idx + 1].contiguous(),
            sm_count=sm_count,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_alone[0], out_batch[row_idx]), (
            f"{geom_name} sm_count={sm_count} pos={batch_positions[row_idx]}: alone vs mixed-batch drifted "
            f"(max diff {(out_alone[0].float() - out_batch[row_idx].float()).abs().max().item()})"
        )


@pytest.mark.parametrize("geom_name", ["small_tp1", "mini"])
@pytest.mark.parametrize("sm_count", [None, 48, 170, 188])
def test_fp8_global_decode_verify_matches_decode_across_bucket_edges(geom_name, sm_count):
    """Multi-row speculative verify straddling split-count bucket edges matches 1-by-1 decode bit-for-bit."""
    require_b12x()
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot

    g = INKLING2_SMALL if geom_name == "small_tp1" else INKLING2_MINI
    torch.manual_seed(2001 if geom_name == "small_tp1" else 2002)
    max_ctx = 16500
    pages = (max_ctx + g.page_rows - 1) // g.page_rows
    k = torch.randn((max_ctx, g.kv_heads, g.head_dim), device="cuda").bfloat16()
    v = torch.randn_like(k)
    fp8_cache, _ = _pack_and_dequant_fp8(k, v, g)
    tables = torch.arange(pages, device="cuda", dtype=torch.int32)[None, :].contiguous()
    prog = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format="fp8")

    # 5-row verify windows straddling bucket boundaries (511/512, 1023/1024, 4095/4096, 8191/8192, 15871/15872, 16383/16384).
    z1 = torch.zeros(1, device="cuda", dtype=torch.int32)
    for start_pos in (510, 1022, 4094, 8190, 15870, 16382):
        verify_rows = 5
        q = torch.randn((verify_rows, g.heads, g.head_dim), device="cuda").bfloat16()
        rel = (torch.randn((verify_rows, g.heads, g.rel_extent), device="cuda") * 2.0).bfloat16()
        sinks = (torch.randn((verify_rows, g.heads), device="cuda") + 4.0).float()
        positions = torch.arange(start_pos, start_pos + verify_rows, device="cuda", dtype=torch.int64)
        idx = torch.zeros(verify_rows, device="cuda", dtype=torch.int32)
        first = torch.zeros(verify_rows, device="cuda", dtype=torch.int32)
        tiles = torch.arange(verify_rows, device="cuda", dtype=torch.int32)

        out_verify = _launch_global(prog, q, fp8_cache, positions, tables, idx, first, tiles, rel, sinks,
                                    sm_count=sm_count)
        torch.cuda.synchronize()
        for r in range(verify_rows):
            out_decode = _launch_global(
                prog,
                q[r:r + 1].contiguous(),
                fp8_cache,
                positions[r:r + 1].contiguous(),
                tables, z1, z1, z1,
                rel[r:r + 1].contiguous(),
                sinks[r:r + 1].contiguous(),
                sm_count=sm_count,
            )
            torch.cuda.synchronize()
            assert torch.equal(out_verify[r], out_decode[0]), (
                f"{geom_name} sm_count={sm_count} verify start={start_pos} pos={start_pos + r}: verify vs decode drifted "
                f"(max diff {(out_verify[r].float() - out_decode[0].float()).abs().max().item()})"
            )


@pytest.mark.parametrize("geom_name", ["small_tp1", "small_tp2", "mini"])
@pytest.mark.parametrize("prefix", [1023, 1087, 2175])
def test_fp8_local_ring_step_wrap_and_width(geom_name, prefix):
    """Native generated K/V: independently decoded oracle, mixed member wrap,
    exact full row commit and decode m64/m128/eager/graph/serial equality."""
    require_b12x()
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, prefill_tokens

    g = {"small_tp1": INKLING2_SMALL,
         "small_tp2": replace(INKLING2_SMALL, heads=24, kv_heads=4),
         "mini": INKLING2_MINI}[geom_name]
    torch.manual_seed(2301 + prefix)
    torch.backends.cuda.matmul.allow_tf32 = False
    counts = (1, 8)
    length = 1 + prefix + counts[1]
    k = torch.randn((length, g.kv_heads, 128), device="cuda").bfloat16()
    # Independent head/plane/token scales, not a zero or repeated fixture.
    v = (torch.randn_like(k) * 3).contiguous()
    codes, deq = _pack_and_dequant_fp8(k, v, g)
    records = torch.cat((codes[:1], codes[1+prefix: length]))
    rows = len(records)
    pos = torch.tensor([0, *range(prefix,prefix+counts[1])], device="cuda", dtype=torch.int64)
    slots = pos % g.ring_rows
    slots[1:] += g.ring_rows
    first = torch.tensor([0] + [1]*counts[1], device="cuda", dtype=torch.int32)
    q = torch.randn((rows,g.heads,128), device="cuda").bfloat16()
    rel = torch.randn((rows,g.heads,g.window), device="cuda").bfloat16()
    sinks = torch.randn((rows,g.heads), device="cuda").float()
    ring0 = torch.full((2*g.ring_rows,codes.shape[1]),0xA5,device="cuda",dtype=torch.uint8)
    # Only chronological retained prior rows may be stored in the second ring.
    lo = max(0,prefix-g.ring_rows)
    ring0[g.ring_rows + torch.arange(lo,prefix,device="cuda") % g.ring_rows] = codes[1+lo:1+prefix]
    expected = ring0.clone()
    expected[slots] = records
    scratch = torch.empty(1024,device="cuda",dtype=torch.uint8)

    def launch(reader, ring, rs, qr, pr, sr, fr, tr, rr, sk):
        out = torch.empty_like(qr)
        reader.launch(qr,rs,ring,pr,sr,fr,tr,rr,sk,out,scratch,
                      scalars=(len(qr),len(tr)))
        return out

    # Independent biased/sink F32 oracle over exactly the decoded stored K/V.
    ref = torch.empty_like(q,dtype=torch.float32)
    for row in range(rows):
        p = int(pos[row])
        start = 0 if row == 0 else 1
        low = max(0,p-g.window+1)
        keys,vals = deq[start+low:start+p+1].reshape(-1,2,g.kv_heads,128).unbind(1)
        keys = keys.float().repeat_interleave(g.heads//g.kv_heads,1)
        vals = vals.float().repeat_interleave(g.heads//g.kv_heads,1)
        score = torch.einsum("hd,khd->hk",q[row].float(),keys) * g.softmax_scale
        score += rel[row].float()[:,torch.arange(p-low,-1,-1,device="cuda")]
        prob = torch.cat((score,sinks[row,:,None]),1).softmax(1)[:,:-1]
        ref[row] = torch.einsum("hk,khd->hd",prob,vals)

    def fresh():
        return ring0.clone()

    tiles = torch.arange(rows,device="cuda",dtype=torch.int32)
    decode64 = compile_inkling2_attention_aot(g,kind="local",route="decode",max_rows=64,kv_format="fp8")
    ring = fresh()
    out = launch(decode64,ring,records,q,pos,slots,first,tiles,rel,sinks)
    torch.cuda.synchronize()
    assert torch.equal(ring,expected)
    # Every row alone, including same-member speculative rows, must be
    # identical to the packed result and leave exactly the same byte state.
    sequential = fresh()
    z = torch.zeros(1,device="cuda",dtype=torch.int32)
    for row in range(rows):
        sl = slice(row,row+1)
        one = launch(decode64,sequential,records[sl],q[sl],pos[sl],slots[sl],z,z,rel[sl],sinks[sl])
        torch.cuda.synchronize()
        assert torch.equal(one[0],out[row])
    assert torch.equal(sequential,expected)
    decode128 = compile_inkling2_attention_aot(g,kind="local",route="decode",max_rows=128,kv_format="fp8")
    wide = fresh()
    wide_out = launch(decode128,wide,records,q,pos,slots,first,tiles,rel,sinks)
    torch.cuda.synchronize()
    assert torch.equal(wide_out,out) and torch.equal(wide,expected)
    # Graph replay starts from the exact same restored ring, including scales.
    graph_out = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode128.launch(q,records,wide,pos,slots,first,tiles,rel,sinks,graph_out,scratch,scalars=(rows,rows))
    wide.copy_(ring0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out,out) and torch.equal(wide,expected)

    prefill = compile_inkling2_attention_aot(g,kind="local",route="prefill",max_rows=4096,kv_format="fp8")
    ptiles = torch.tensor([0,*range(1,rows,prefill_tokens(g))],device="cuda",dtype=torch.int32)
    pref_ring = fresh()
    pout = launch(prefill,pref_ring,records,q,pos,slots,first,ptiles,rel,sinks)
    torch.cuda.synchronize()
    assert torch.equal(pref_ring,expected)
    # Strict BF16 attention-tier ceiling on the same decoded storage.
    # This is not the storage-loss comparison; model panels are separate.
    deq_records = torch.cat((deq[:1],deq[1+prefix:length]))
    bf16_ring0 = torch.full((2*g.ring_rows,g.record_elems),17,device="cuda",dtype=torch.bfloat16)
    bf16_ring0[g.ring_rows + torch.arange(lo,prefix,device="cuda") % g.ring_rows] = deq[1+lo:1+prefix]
    for route,cap,actual,tr in (("decode",64,out,tiles),("prefill",4096,pout,ptiles)):
        strict_bf16 = compile_inkling2_attention_aot(g,kind="local",route=route,max_rows=cap,kv_format="bf16")
        baseline = launch(strict_bf16,bf16_ring0.clone(),deq_records,q,pos,slots,first,tr,rel,sinks)
        torch.cuda.synchronize()
        assert torch.isfinite(actual).all()
        cosine = torch.nn.functional.cosine_similarity(actual.float().flatten(1),ref.flatten(1),dim=1)
        assert torch.min(cosine).item() > 0.9999
        candidate_error = (actual.float()-ref).square().sum((1,2))
        baseline_error = (baseline.float()-ref).square().sum((1,2))
        assert torch.all(candidate_error <= baseline_error), (
            f"{geom_name} {route} prefix={prefix}: FP8-decoded attention exceeds strict BF16 F32-oracle error"
        )


@pytest.mark.parametrize("geom_name", ["small_tp1", "small_tp2", "mini"])
def test_fp8_local_prefill_last_write_after_multiple_live_wraps(geom_name):
    """A prefill unit can traverse a ring more than twice. Only the last
    logical writer to each slot may publish payload + descales."""
    require_b12x()
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, prefill_tokens
    from .test_cuteafd_inkling2_attention import _Inputs
    g = {"small_tp1": INKLING2_SMALL,
         "small_tp2": replace(INKLING2_SMALL, heads=24, kv_heads=4),
         "mini": INKLING2_MINI}[geom_name]
    rows = 2*g.ring_rows+7
    x = _Inputs(g,"local",rows,seed=2311)
    codes,_ = _pack_and_dequant_fp8(x.k,x.v,g)
    ring = torch.full((g.ring_rows,codes.shape[1]),0xA5,device="cuda",dtype=torch.uint8)
    pos = torch.arange(rows,device="cuda",dtype=torch.int64)
    slots = pos % g.ring_rows
    first = torch.zeros(rows,device="cuda",dtype=torch.int32)
    tiles = torch.arange(0,rows,prefill_tokens(g),device="cuda",dtype=torch.int32)
    out = torch.empty_like(x.q)
    scratch = torch.empty(1024,device="cuda",dtype=torch.uint8)
    reader = compile_inkling2_attention_aot(g,kind="local",route="prefill",max_rows=4096,kv_format="fp8")
    reader.launch(x.q,codes[:rows],ring,pos,slots,first,tiles,x.rel,x.sinks,out,scratch,
                  scalars=(rows,len(tiles)))
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    last = pos[-g.ring_rows:]
    assert torch.equal(ring[last%g.ring_rows],codes[last])
