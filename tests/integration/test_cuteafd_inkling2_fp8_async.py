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


def _local_geometry(geom_name):
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    return {"small_tp1": INKLING2_SMALL,
            "small_tp2": replace(INKLING2_SMALL, heads=24, kv_heads=4),
            "mini": INKLING2_MINI}[geom_name]


def _same_kernel_bf16_local(g, route, max_rows):
    """Use the same generic biased-sink kernel, not Mini's specialized BF16
    prefill. The predicate override is scoped to compilation of this control."""
    from unittest.mock import patch
    from b12x.integration.cuteafd import inkling2_attention as a

    if route == "prefill" and a._is_inkling2_mini_geometry(g):
        with patch.object(a, "_is_inkling2_mini_geometry", return_value=False):
            assert isinstance(a._LocalAttention(g, route, "bf16").attn, a.InklingGqaAttention)
            return a.compile_inkling2_attention_aot(g, kind="local", route=route,
                                                     max_rows=max_rows, kv_format="bf16")
    assert isinstance(a._LocalAttention(g, route, "bf16").attn, a.InklingGqaAttention)
    return a.compile_inkling2_attention_aot(g, kind="local", route=route,
                                             max_rows=max_rows, kv_format="bf16")


def _local_f32_oracle(g, q, rel, sinks, decoded, positions, starts):
    """Independent F32 oracle over the exact BF16-decoded FP8 record bytes.

    positions/starts describe the original sequence, not physical ring slots.
    For a long prefill callers may select boundary/upper-warp rows; the native
    candidate is separately matched bitwise against every row of its control.
    """
    out = torch.empty_like(q, dtype=torch.float32)
    for row, (pos, start) in enumerate(zip(positions, starts, strict=True)):
        lo = max(0, pos-g.window+1)
        keys, vals = decoded[start+lo:start+pos+1].reshape(-1, 2, g.kv_heads, 128).unbind(1)
        keys = keys.float().repeat_interleave(g.heads//g.kv_heads, 1)
        vals = vals.float().repeat_interleave(g.heads//g.kv_heads, 1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys) * g.softmax_scale
        distance = torch.arange(pos-lo, -1, -1, device="cuda")
        scores += rel[row].float()[:, distance]
        prob = torch.cat((scores, sinks[row,:,None]), 1).softmax(1)[:, :-1]
        out[row] = torch.einsum("hk,khd->hd", prob, vals)
    return out


def _check_local_f32(label, actual, ref):
    from .test_cuteafd_inkling2_attention import COS, ULPS
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual)
    cosine = torch.nn.functional.cosine_similarity(actual.float().flatten(1), ref.flatten(1), dim=1)
    # The repo's established BF16 bound uses the maximum magnitude of
    # the reference step, not a zero-margin comparison to a different kernel.
    delta = (actual.float()-ref).abs().max()
    bound = ref.abs().max() * (ULPS * 2.0 ** -8)
    assert torch.min(cosine).item() >= COS, (label, cosine.tolist())
    assert delta <= bound, (label, delta.item(), bound.item())


def _exercise_fp8_local(reader, ring, tail, initial, expected_one, expected_all,
                        step, q, positions, slots, first, tiles, rel, sinks, scratch,
                        *, canary=None):
    """Real reader at 1/full runtime counts; no new kernel resolution, no
    replay allocation, unused output rows poisoned and every physical ring
    byte (including scales) checked after eager and graph launch."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    rows = len(q)
    graph_out = torch.empty_like(q)
    operands = (q, step, ring, positions, slots, first, tiles, rel, sinks, graph_out, scratch)
    pointers = tuple(t.data_ptr() for t in operands)
    single = None
    with kernel_resolution_guard("Inkling FP8 local live counts and replay"):
        for n, expected in ((1, expected_one), (rows, expected_all)):
            count_tiles = 1 if n == 1 else len(tiles)

            def launch():
                reader.launch(*operands, scalars=(n, count_tiles))

            tail.copy_(initial)
            graph_out.fill_(float("nan"))
            launch()
            torch.cuda.synchronize()
            assert torch.isfinite(graph_out[:n]).all()
            assert torch.count_nonzero(graph_out[:n])
            assert torch.isnan(graph_out[n:]).all()
            assert torch.equal(tail, expected)
            if canary is not None:
                assert (canary == 0x5A).all()
            eager = graph_out[:n].clone()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch()
            # Replay must actually rewrite the output and update the original
            # ring rather than accidentally comparing a prior eager result.
            tail.copy_(initial)
            graph_out.fill_(float("nan"))
            allocated = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated
            assert tuple(t.data_ptr() for t in operands) == pointers
            assert torch.equal(graph_out[:n], eager)
            assert torch.isnan(graph_out[n:]).all()
            assert torch.equal(tail, expected)
            if canary is not None:
                assert (canary == 0x5A).all()
            if n == 1:
                single = graph_out[:1].clone()
            else:
                assert torch.equal(single, graph_out[:1])
    return graph_out


def _mixed_local_case(geom_name, prefix, *, big_pid):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, prefill_tokens

    g = _local_geometry(geom_name)
    torch.manual_seed(2301 + prefix)
    torch.backends.cuda.matmul.allow_tf32 = False
    # This exceeds both geometries' prefill M tiles (Small=10, Mini=21)
    # and exercises their upper M warps and a second partial tile.
    counts = (1, 25)
    length = 1 + prefix + counts[1]
    k = torch.randn((length, g.kv_heads, 128), device="cuda").bfloat16()
    v = (torch.randn_like(k) * 3).contiguous()
    codes, deq = _pack_and_dequant_fp8(k, v, g)
    step = torch.cat((codes[:1], codes[1+prefix:length]))
    rows = len(step)
    logical_positions = [0, *range(prefix, prefix+counts[1])]
    positions = torch.tensor(logical_positions, device="cuda", dtype=torch.int64)
    logical_slots = positions % g.ring_rows
    logical_slots[1:] += g.ring_rows
    first = torch.tensor([0] + [1]*counts[1], device="cuda", dtype=torch.int32)
    q = torch.randn((rows, g.heads, 128), device="cuda").bfloat16()
    rel = torch.randn((rows, g.heads, g.window), device="cuda").bfloat16()
    sinks = torch.randn((rows, g.heads), device="cuda").float()
    width = codes.shape[1]
    initial = torch.full((2*g.ring_rows, width), 0xA5, device="cuda", dtype=torch.uint8)
    lo = max(0, prefix-g.ring_rows)
    retained = g.ring_rows + torch.arange(lo, prefix, device="cuda") % g.ring_rows
    initial[retained] = codes[1+lo:1+prefix]
    expected_one = initial.clone()
    expected_one[logical_slots[:1]] = step[:1]
    expected_all = initial.clone()
    expected_all[logical_slots] = step

    # A legitimately allocated mostly-uninitialized backing, not forged
    # pointers or a sliced base: absolute slot * record_bytes exceeds 2^31.
    # Keep two real rings at its tail and a canary at the actual low offset.
    high = (1 << 31) // (g.ring_rows*width) + 2 if big_pid else 0
    if big_pid:
        assert high*g.ring_rows*width > (1 << 31)
    pool = torch.empty(((high+2)*g.ring_rows, width), device="cuda", dtype=torch.uint8)
    tail = pool[high*g.ring_rows:]
    slots = logical_slots + high*g.ring_rows
    canary = pool[0] if big_pid else None
    if canary is not None:
        canary.fill_(0x5A)
    scratch = torch.empty(1024, device="cuda", dtype=torch.uint8)
    dtiles = torch.arange(rows, device="cuda", dtype=torch.int32)
    ptiles = torch.tensor([0, *range(1, rows, prefill_tokens(g))], device="cuda", dtype=torch.int32)
    ref = _local_f32_oracle(g, q, rel, sinks, deq, logical_positions, [0] + [1]*counts[1])

    # The same program instance handles live counts and captures without
    # resolving another kernel. Big-PID uses the same full pool each time.
    decode_outputs = []
    for cap in (64, 128):
        decoder = compile_inkling2_attention_aot(g, kind="local", route="decode", max_rows=cap, kv_format="fp8")
        decode_outputs.append(_exercise_fp8_local(
            decoder, pool, tail, initial, expected_one, expected_all, step, q,
            positions, slots, first, dtiles, rel, sinks, scratch, canary=canary))
        if cap == 64:
            # Every row in isolation must reproduce packed verify and exactly
            # the same byte state, even for the 25-row member across the wrap.
            tail.copy_(initial)
            z = torch.zeros(1, device="cuda", dtype=torch.int32)
            one = torch.empty_like(q[:1])
            with kernel_resolution_guard("Inkling FP8 local serial decode"):
                for row in range(rows):
                    sl = slice(row, row+1)
                    one.fill_(float("nan"))
                    decoder.launch(q[sl], step[sl], pool, positions[sl], slots[sl], z, z,
                                   rel[sl], sinks[sl], one, scratch, scalars=(1, 1))
                    torch.cuda.synchronize()
                    assert torch.equal(one[0], decode_outputs[0][row])
            assert torch.equal(tail, expected_all)
            if canary is not None:
                assert (canary == 0x5A).all()
    assert torch.equal(*decode_outputs)
    prefill = compile_inkling2_attention_aot(g, kind="local", route="prefill", max_rows=4096, kv_format="fp8")
    pout = _exercise_fp8_local(prefill, pool, tail, initial, expected_one, expected_all,
                               step, q, positions, slots, first, ptiles, rel, sinks, scratch, canary=canary)

    # Every candidate route, including Mini prefill, must match the identical
    # generic kernel on independently decoded BF16 storage bit-for-bit. Do
    # not compare zero-margin errors against Mini's different BF16 algorithm.
    bf16_step = torch.cat((deq[:1], deq[1+prefix:length]))
    bf16_initial = torch.full((2*g.ring_rows, g.record_elems), 17, device="cuda", dtype=torch.bfloat16)
    bf16_initial[retained] = deq[1+lo:1+prefix]
    bf16_expected = bf16_initial.clone()
    bf16_expected[logical_slots] = bf16_step
    for route, cap, actual, tiles in (("decode", 64, decode_outputs[0], dtiles),
                                      ("decode", 128, decode_outputs[1], dtiles),
                                      ("prefill", 4096, pout, ptiles)):
        control = _same_kernel_bf16_local(g, route, cap)
        control_ring = bf16_initial.clone()
        baseline = torch.empty_like(q)
        with kernel_resolution_guard("Inkling same-kernel BF16 local control"):
            control.launch(q, bf16_step, control_ring, positions, logical_slots, first, tiles,
                           rel, sinks, baseline, scratch, scalars=(rows, len(tiles)))
        torch.cuda.synchronize()
        assert torch.equal(control_ring, bf16_expected)
        assert torch.equal(actual, baseline), (
            geom_name, route, cap, prefix, "FP8 vs same-kernel decoded BF16 differs"
        )
        _check_local_f32((geom_name, route, cap, prefix, big_pid), actual, ref)


@pytest.mark.parametrize("geom_name", ["small_tp1", "small_tp2", "mini"])
@pytest.mark.parametrize("prefix", [1023, 1087, 1120, 2175])
def test_fp8_local_ring_step_wrap_and_width(geom_name, prefix):
    """Mixed member, numerical upper-warp prefill and wrapped historical
    reads (1120 crosses physical 1087->0), exact serial/verify/graph bytes."""
    require_b12x()
    _mixed_local_case(geom_name, prefix, big_pid=False)


@pytest.mark.parametrize("geom_name", ["small_tp1", "small_tp2", "mini"])
def test_fp8_local_big_pid_ring(geom_name):
    """Both decode capacities and prefill with true ring byte offsets >2 GiB."""
    require_b12x()
    _mixed_local_case(geom_name, 1120, big_pid=True)


@pytest.mark.parametrize("geom_name", ["small_tp1", "small_tp2", "mini"])
def test_fp8_local_prefill_last_write_after_multiple_live_wraps(geom_name):
    """More than two live wraps in one unit: latest row wins each slot,
    all output rows match decoded BF16 and independent boundary oracles."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot, prefill_tokens
    from .test_cuteafd_inkling2_attention import _Inputs

    g = _local_geometry(geom_name)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = 2*g.ring_rows+7
    x = _Inputs(g, "local", rows, seed=2311)
    codes, deq = _pack_and_dequant_fp8(x.k, x.v, g)
    step = codes[:rows]
    initial = torch.full((g.ring_rows, codes.shape[1]), 0xA5, device="cuda", dtype=torch.uint8)
    ring = torch.empty_like(initial)
    pos = torch.arange(rows, device="cuda", dtype=torch.int64)
    slots = pos % g.ring_rows
    first = torch.zeros(rows, device="cuda", dtype=torch.int32)
    tiles = torch.arange(0, rows, prefill_tokens(g), device="cuda", dtype=torch.int32)
    scratch = torch.empty(1024, device="cuda", dtype=torch.uint8)
    expected_one = initial.clone()
    expected_one[0] = step[0]
    latest = pos[-g.ring_rows:]
    expected_all = initial.clone()
    expected_all[latest % g.ring_rows] = step[latest]
    reader = compile_inkling2_attention_aot(g, kind="local", route="prefill", max_rows=4096, kv_format="fp8")
    out = _exercise_fp8_local(reader, ring, ring, initial, expected_one, expected_all,
                              step, x.q, pos, slots, first, tiles, x.rel, x.sinks, scratch)

    control = _same_kernel_bf16_local(g, "prefill", 4096)
    bf16_ring = torch.full((g.ring_rows, g.record_elems), 17, device="cuda", dtype=torch.bfloat16)
    baseline = torch.empty_like(x.q)
    with kernel_resolution_guard("Inkling multiwrap same-kernel BF16 control"):
        control.launch(x.q, deq[:rows], bf16_ring, pos, slots, first, tiles, x.rel,
                       x.sinks, baseline, scratch, scalars=(rows, len(tiles)))
    torch.cuda.synchronize()
    assert torch.equal(out, baseline)
    assert torch.equal(bf16_ring[latest % g.ring_rows], deq[latest])

    # Independent F32 arithmetic at window/ring rollovers, partial tiles,
    # upper M warps, and the last row. Bitwise equality above covers every
    # output row; these boundary probes independently bound the arithmetic.
    tile = prefill_tokens(g)
    probes = sorted({0, 1, tile-1, tile, tile+1, 2*tile-1, rows-1,
                     *[p for center in (g.window, g.ring_rows, 2*g.ring_rows)
                       for p in (center-1, center, center+1, center+6) if p < rows]})
    indices = torch.tensor(probes, device="cuda", dtype=torch.int64)
    ref = _local_f32_oracle(g, x.q[indices], x.rel[indices], x.sinks[indices], deq, probes, [0]*len(probes))
    _check_local_f32((geom_name, "multiwrap", probes), out[indices], ref)
