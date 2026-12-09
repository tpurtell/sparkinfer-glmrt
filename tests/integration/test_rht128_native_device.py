"""Actual native Qwen4/Qwen4-MoE/Qwen-Dense/LFM3 rotated BMS and inverse device coverage.

Covers:
- V-only ``i8:i4mr`` (omits ``k_signs``, Q and INT8 K unrotated, V rotated) AND
  full Q+K+V ``i4mr`` across Qwen4, Qwen4-MoE, Qwen Dense (qwen3_5 & qwen3_8), and LFM3.
- Exact-row native ABI (``live_rows=False``, no trailing live pointer) AND
  ``live_rows=True`` (``live_rows_ptr`` CUDA graph replay under ``kernel_resolution_guard``).
- Fused direct-output inverse RHT in Qwen4 / Qwen4-MoE selected attention (2,048 B m64,
  32,768 B m4096 — 0 B extra scratch!) and fused ``_RhtSplitMerge256`` in dense Qwen.
- Big-pid ``> 2 GiB`` Int64 pool-scaled addressing on LFM3, Qwen4-MoE, and Qwen Dense.

The CPU preparation harness may replace ``_program`` with linked, validated
AOT wrappers; ordinary GPU tests compile the exact same program factories.
"""
from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention._shared.gqa_bms_rht128 import (
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import integer_page_layout, integer_record_layout
from b12x.attention._shared.kv_int_quant import (
    pack_gqa_record_torch,
    seal_gqa_bms_page_torch,
    unpack_gqa_bms_page_torch,
)
from b12x.attention._shared.rht128 import (
    rht128_fp32_emulate,
    rht128_seed,
    rht128_sign_words,
    rht128_signs,
)
from b12x.integration.cuteafd import gqa_bms_rht128_post, lfm3, lfm3_rht128, qwen_dense
from b12x.integration.cuteafd._common import (
    QWEN35_9B,
    QWEN38_27B,
    QWEN38_FLASH_NEXT,
    QWEN4_MOE,
)
from b12x.integration.cuteafd.gqa_bms_seal import (
    compile_gqa_bms_seal_aot,
    compile_gqa_bms_seal_from_launch_rows_aot,
)
from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_post_aot
from b12x.integration.cuteafd.qwen4_rht128 import (
    compile_qwen4_rht128_post_aot,
    compile_qwen4_rht128_selected_attention_aot,
)
from tests.integration import test_lfm3_rht128_cpu as lfm_test
from tests.integration.test_cuteafd_mimo_gqa_bms import _assert_close_to_oracle, _make_biased
from ..conftest import require_b12x


@pytest.fixture(autouse=True)
def _device():
    require_b12x()


_QWEN4_GEOMS = {"qwen4": QWEN38_FLASH_NEXT, "qwen4_moe": QWEN4_MOE}
_DENSE_GEOMS = {"qwen35": QWEN35_9B, "qwen38": QWEN38_27B}


def _program(key):
    if key.startswith("inverse-"):
        parts = key.split("-")
        dim = int(parts[1])
        live = len(parts) > 2 and parts[2] == "live"
        return gqa_bms_rht128_post.compile_gqa_rht128_inverse_aot(
            heads=4, dim=dim, max_rows=64, live_rows=live
        )
    if key.startswith(("seal-", "directseal-")):
        mode, d, kv, fmt = key.split("-")
        fn = compile_gqa_bms_seal_aot if mode == "seal" else compile_gqa_bms_seal_from_launch_rows_aot
        return fn(kv_heads=int(kv), head_dim=int(d), kv_format=fmt[:-1])
    if key.startswith("lfm3-base-"):
        _, _, kv = key.split("-")
        return lfm3.compile_qkv_post(kv_heads=int(kv), fmt="bf16", active_pairs=32, with_gate=True)
    if key.startswith("lfm3-baseungated-"):
        _, _, kv = key.split("-")
        return lfm3.compile_qkv_post(kv_heads=int(kv), fmt="bf16", active_pairs=32, with_gate=False)
    if key.startswith("lfm3-"):
        parts = key.split("-")
        live = parts[-1] == "live"
        if live:
            parts = parts[:-1]
        _, op, kv, fmt = parts
        with_gate = not op.endswith("ungated")
        fn = (
            lfm3_rht128.compile_lfm3_rht128_post_aot
            if op.startswith("post")
            else lfm3_rht128.compile_lfm3_rht128_gqa_aot
        )
        return fn(kv_heads=int(kv), kv_format=fmt, max_rows=64, with_gate=with_gate, live_rows=live)
    if key.startswith(("qwen4-", "qwen4_moe-")):
        parts = key.split("-")
        geom = _QWEN4_GEOMS[parts[0]]
        if parts[1] == "base":
            return compile_qwen4_attn_post_aot(g=geom, max_rows=64, kv_format="bf16")
        live = parts[-1] == "live"
        if live:
            parts = parts[:-1]
        op = parts[1]
        if op == "post":
            fmt = parts[2]
            return compile_qwen4_rht128_post_aot(g=geom, max_rows=64, kv_format=fmt, live_rows=live)
        # qwen4_moe-attn-m64-i4mr or qwen4_moe-attn-m4096-i4mr
        cap_tag, fmt = parts[2], parts[3]
        cap = int(cap_tag[1:])
        route = "decode" if cap <= 64 else "prefill"
        return compile_qwen4_rht128_selected_attention_aot(
            g=geom, max_rows=cap, kv_format=fmt, route=route, live_rows=live
        )
    if key.startswith(("qwen35-", "qwen38-")):
        parts = key.split("-")
        geom = _DENSE_GEOMS[parts[0]]
        if parts[1] == "base":
            return qwen_dense.compile_qwen_dense_post_aot(g=geom, max_rows=64, kv_format="bf16")
        live = parts[-1] == "live"
        if live:
            parts = parts[:-1]
        op = parts[1]
        if op == "post":
            fmt = parts[2]
            return qwen_dense.compile_qwen_dense_rht128_post_aot(
                g=geom, max_rows=64, kv_format=fmt, live_rows=live
            )
        cap_tag, fmt = parts[2], parts[3]
        cap = int(cap_tag[1:])
        return qwen_dense.compile_qwen_dense_rht128_full_gqa_aot(
            g=geom, max_rows=cap, max_splits=1, kv_format=fmt, live_rows=live
        )
    raise ValueError(f"unknown device test program key: {key!r}")


def _signs(dim):
    s = tuple(rht128_signs(dim, rht128_seed(3, r)) for r in ("k", "v"))
    return s, tuple(rht128_sign_words(x).cuda() for x in s)


def _rot(x, s, layout):
    return rht128_fp32_emulate(x.cpu(), s, layout=layout).bfloat16()


def _seal_both(dim, kv, fmt, kr, vr, cache, stage, launch_rows):
    """Actual native staging and launch-rows sealers on rotated BF16 owners."""
    rec = integer_record_layout(kv, dim, dim, fmt[:-1])
    expected = seal_gqa_bms_page_torch(kr, vr, rec)
    st, dr = cache.clone(), cache.clone()
    zero = torch.full((1,), 0, device="cuda", dtype=torch.int32)
    c = launch_rows.shape[1]
    _program(f"seal-{dim}-{kv}-{fmt}").launch(stage, st, zero, zero, scalars=(64 * c, 1, 1))
    _program(f"directseal-{dim}-{kv}-{fmt}").launch(launch_rows, dr, zero, zero, scalars=(1, 1))
    torch.cuda.synchronize()
    assert torch.equal(st.cpu().flatten(), expected)
    assert torch.equal(dr, st)
    return st


@pytest.mark.parametrize("kv", [2, 4])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
def test_lfm3_actual_sealers(kv, fmt):
    heads = 4 * kv
    device = torch.device("cuda")
    src, qw, kw, cos, sin, pos = lfm_test._make_fixture(kv, device)
    (ks, vs), (kwds, vwds) = _signs(128)
    rotates_k = rotated_bms_rotates_k(fmt)
    sign_args = (kwds, vwds) if rotates_k else (vwds,)
    page = integer_page_layout(kv, 128, 128, fmt[:-1])
    query = torch.empty((64, heads, 128), device=device, dtype=torch.bfloat16)
    gate = torch.empty((64, heads), device=device, dtype=torch.bfloat16)
    cache_bf = torch.empty((64, 2 * kv * 128), device=device, dtype=torch.bfloat16)
    basep = _program(f"lfm3-base-{kv}")
    basep.launch(src, qw, kw, cos, sin, pos, pos, query, cache_bf, gate, scalars=(64,))
    torch.cuda.synchronize()
    k, v = cache_bf.cpu().reshape(64, 2, kv, 128).unbind(1)
    q_ref = query.cpu().clone()
    kr = _rot(k, ks, "strided32") if rotates_k else k
    qr = _rot(q_ref, ks, "strided32") if rotates_k else q_ref
    vr = _rot(v, vs, "strided32")
    # Exact-row ABI (live_rows=False, no live pointer, V-only i8:i4mr omits k_signs).
    prog = _program(f"lfm3-post-{kv}-{fmt}")
    c = prog.geometry["staging_channels"]
    cache = torch.full((1, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    stage_slots = torch.full((64,), 0, device=device, dtype=torch.int32)
    stage = torch.empty((1, 64, c), device=device, dtype=torch.bfloat16)
    launch_rows = torch.empty_like(stage[0])
    query.fill_(-91)
    prog.launch(
        src, qw, kw, cos, sin, pos, pos, query, cache, gate, stage, stage_slots,
        launch_rows, *sign_args, scalars=(64, 64 * c, c),
    )
    torch.cuda.synchronize()
    assert torch.equal(query.cpu(), qr)
    _seal_both(128, kv, fmt, kr, vr, cache, stage, launch_rows)


@pytest.mark.parametrize("arch", ["qwen4", "qwen4_moe"])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
def test_qwen_native_post_reader_and_actual_seal(arch, fmt):
    device = torch.device("cuda")
    g = _QWEN4_GEOMS[arch]
    heads, kv, d = g.heads, g.kv_heads, g.head_dim
    rotates_k = rotated_bms_rotates_k(fmt)
    proj = _make_biased((64, g.attn_in_width), device=device, seed=51)
    gen = torch.Generator(device=device).manual_seed(51)
    norms = [(torch.randn(dim, device=device, generator=gen) * 0.1).bfloat16() for dim in (256, 256, 128, 128)]
    pos = torch.arange(64, device=device, dtype=torch.int32)[:, None].expand(-1, 3).contiguous()
    block_pos = pos.clone()
    slots = torch.arange(64, device=device, dtype=torch.int64)
    pool_slots = torch.full_like(slots, -1)
    # Actual native pool path on the final token of complete four-token blocks.
    pool_slots[3::4] = torch.arange(16, device=device, dtype=torch.int64)
    block_pos[3::4] -= 3
    query = torch.empty((64, heads, d), device=device, dtype=torch.bfloat16)
    gate = torch.empty((64, heads * d), device=device, dtype=torch.bfloat16)
    index_q = torch.empty((64, g.index_heads, g.index_head_dim), device=device, dtype=torch.bfloat16)
    raw = torch.empty((64, g.index_head_dim), device=device, dtype=torch.bfloat16)
    index_cache = torch.empty((16, g.index_head_dim), device=device, dtype=torch.bfloat16)
    cache_bf = torch.empty((64, g.kv_record_bytes("bf16")), device=device, dtype=torch.uint8)
    _program(f"{arch}-base").launch(
        proj, *norms, pos, block_pos, slots, pool_slots, cache_bf, raw, index_cache,
        query, gate, index_q, scalars=(64,),
    )
    torch.cuda.synchronize()
    k0, v0 = cache_bf.cpu().view(torch.bfloat16).reshape(64, 2, kv, d).unbind(1)
    (ks, vs), (kwds, vwds) = _signs(d)
    sign_args = (kwds, vwds) if rotates_k else (vwds,)
    qr = _rot(query, ks, "contig4") if rotates_k else query.cpu().clone()
    kr = _rot(k0, ks, "contig4") if rotates_k else k0
    vr = _rot(v0, vs, "contig4")
    gate_ref, index_q_ref, raw_ref, pool_ref = [x.clone() for x in (gate, index_q, raw, index_cache)]
    rec = integer_record_layout(kv, d, d, fmt[:-1])
    page = integer_page_layout(kv, d, d, fmt[:-1])
    expected = pack_gqa_record_torch(kr, vr, rec)
    stage_expected = vr.flatten(1) if not rotates_k else torch.cat((kr.flatten(1), vr.flatten(1)), dim=1)

    # 1. Exact-row native post (live_rows=False, no live pointer).
    prog_exact = _program(f"{arch}-post-{fmt}")
    c = prog_exact.geometry["staging_channels"]
    cache = torch.full((1, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    stage = torch.empty((1, 64, c), device=device, dtype=torch.bfloat16)
    launch_rows = torch.empty_like(stage[0])
    stage_slots = torch.full((64,), 0, device=device, dtype=torch.int32)
    for n in (0, 1, 7, 64):
        query.fill_(-91)
        gate.fill_(-91)
        index_q.fill_(-91)
        raw.fill_(-91)
        index_cache.fill_(-91)
        stage.fill_(-91)
        launch_rows.fill_(-91)
        cache.fill_(0xA5)
        prog_exact.launch(
            proj, *norms, pos, block_pos, slots, pool_slots, cache, raw, index_cache,
            query, gate, index_q, stage, stage_slots, launch_rows, *sign_args,
            scalars=(n, 64 * c, c),
        )
        torch.cuda.synchronize()
        assert torch.equal(query[:n].cpu(), qr[:n])
        assert torch.equal(gate[:n], gate_ref[:n])
        assert torch.equal(index_q[:n], index_q_ref[:n])
        assert torch.equal(raw[:n], raw_ref[:n])
        assert torch.equal(index_cache[: n // 4], pool_ref[: n // 4])
        assert (query[n:] == -91).all() and (gate[n:] == -91).all() and (index_q[n:] == -91).all()
        assert (raw[n:] == -91).all() and (index_cache[n // 4 :] == -91).all()
        assert torch.equal(stage[0, :n].cpu(), stage_expected[:n])
        assert torch.equal(launch_rows[:n].cpu(), stage_expected[:n])
        assert (stage[0, n:] == -91).all() and (launch_rows[n:] == -91).all()
        record = cache.flatten()[: page.headers_offset].reshape(64, rec.record_bytes)
        assert torch.equal(record[:n].cpu(), expected[:n])
        assert (record[n:] == 0xA5).all()
        assert (cache.flatten()[page.headers_offset :] == (0 if n else 0xA5)).all()

    # 2. Live-rows post graph replay (live_rows=True).
    prog_live = _program(f"{arch}-post-{fmt}-live")
    live = torch.full((1,), 64, device=device, dtype=torch.int32)

    def issue():
        prog_live.launch(
            proj, *norms, pos, block_pos, slots, pool_slots, cache, raw, index_cache,
            query, gate, index_q, stage, stage_slots, launch_rows, *sign_args, live,
            scalars=(64, 64 * c, c),
        )

    issue()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        issue()
    with kernel_resolution_guard(f"{arch} rotated native post"):
        for n in (0, 1, 3, 15, 16, 17, 63, 64):
            query.fill_(-91)
            gate.fill_(-91)
            index_q.fill_(-91)
            raw.fill_(-91)
            index_cache.fill_(-91)
            stage.fill_(-91)
            launch_rows.fill_(-91)
            cache.fill_(0xA5)
            live.fill_(n)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(query[:n].cpu(), qr[:n])
            assert torch.equal(gate[:n], gate_ref[:n])
            assert torch.equal(index_q[:n], index_q_ref[:n])
            assert torch.equal(raw[:n], raw_ref[:n])
            assert torch.equal(index_cache[: n // 4], pool_ref[: n // 4])
            assert (query[n:] == -91).all() and (gate[n:] == -91).all() and (index_q[n:] == -91).all()
            assert (raw[n:] == -91).all() and (index_cache[n // 4 :] == -91).all()
            assert torch.equal(stage[0, :n].cpu(), stage_expected[:n])
            assert torch.equal(launch_rows[:n].cpu(), stage_expected[:n])
            assert (stage[0, n:] == -91).all() and (launch_rows[n:] == -91).all()
            record = cache.flatten()[: page.headers_offset].reshape(64, rec.record_bytes)
            assert torch.equal(record[:n].cpu(), expected[:n])
            assert (record[n:] == 0xA5).all()
            assert (cache.flatten()[page.headers_offset :] == (0 if n else 0xA5)).all()

    cache_sealed = _seal_both(d, kv, fmt, kr, vr, cache, stage, launch_rows)

    # 3. Fused direct-output selected BMS reader (m64 decode exact + live + m4096 prefill exact).
    rows = 16
    pos64 = torch.arange(rows, device=device, dtype=torch.int64)
    page_table = torch.full((1, 1), 0, device=device, dtype=torch.int32)
    idx = torch.full((rows, g.sparse_topk), -1, device=device, dtype=torch.int32)
    for r in range(rows):
        idx[r, : r + 1] = torch.arange(r + 1, device=device, dtype=torch.int32)
    out = torch.empty((rows, heads, d), device=device, dtype=torch.bfloat16)

    attn_m64 = _program(f"{arch}-attn-m64-{fmt}")
    assert attn_m64.scratch_bytes(64)["scratch"] == 2_048
    scratch_m64 = torch.empty(attn_m64.scratch_bytes(64)["scratch"], device=device, dtype=torch.uint8)

    attn_m64_live = _program(f"{arch}-attn-m64-{fmt}-live")
    assert attn_m64_live.scratch_bytes(64)["scratch"] == 2_048

    attn_m4096 = _program(f"{arch}-attn-m4096-{fmt}")
    assert attn_m4096.scratch_bytes(4096)["scratch"] == 32_768
    scratch_m4096 = torch.empty(attn_m4096.scratch_bytes(4096)["scratch"], device=device, dtype=torch.uint8)

    for physical in (cache, cache_sealed):
        # Exact-row m64 launch + decode-width bitwise invariance across n=1,3,15,16.
        out.fill_(-91)
        attn_m64.launch(
            query[:rows], physical, pos64, page_table, idx, out, scratch_m64, vwds,
            scalars=(rows, 1, 0, rows),
        )
        torch.cuda.synchronize()
        full = out.clone()
        for n in (0, 1, 3, 15):
            out.fill_(-91)
            attn_m64.launch(
                query[:rows], physical, pos64, page_table, idx, out, scratch_m64, vwds,
                scalars=(n, 1, 0, n),
            )
            torch.cuda.synchronize()
            assert torch.equal(out[:n], full[:n])
            assert (out[n:] == -91).all()

        # Exact-row m4096 prefill launch must match m64 bitwise on the same rows!
        out.fill_(-91)
        attn_m4096.launch(
            query[:rows], physical, pos64, page_table, idx, out, scratch_m4096, vwds,
            scalars=(rows, 1, 0, rows),
        )
        torch.cuda.synchronize()
        assert torch.equal(out, full)

        # Live-rows m64 graph replay under kernel_resolution_guard.
        live.fill_(rows)

        def run():
            attn_m64_live.launch(
                query[:rows], physical, pos64, page_table, idx, out, scratch_m64, vwds, live,
                scalars=(rows, 1, 0, rows),
            )

        run()
        torch.cuda.synchronize()
        assert torch.equal(out, full)
        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):
            run()
        with kernel_resolution_guard(f"{arch} rotated selected reader"):
            for n in (0, 1, 3, 15, 16):
                live.fill_(n)
                out.fill_(-91)
                graph2.replay()
                torch.cuda.synchronize()
                assert torch.equal(out[:n], full[:n])
                assert (out[n:] == -91).all()

        kd, vd = unpack_gqa_bms_page_torch(physical[0].cpu(), rec)
        kf = kd.float().repeat_interleave(heads // kv, dim=1)
        vf = vd.float().repeat_interleave(heads // kv, dim=1)
        ref = []
        for r in range(rows):
            scores = torch.einsum("hd,shd->hs", qr[r].float(), kf[: r + 1]) * g.softmax_scale
            prob = torch.softmax(scores, dim=-1).bfloat16().float()
            ref.append(torch.einsum("hs,shd->hd", prob, vf[: r + 1]))
        ref = rht128_fp32_emulate(torch.stack(ref), vs, inverse=True, layout="strided32").bfloat16()
        _assert_close_to_oracle(full.cpu(), ref, label=f"{arch} actual rotated BMS {fmt}")


@pytest.mark.parametrize("geom_name", ["qwen35", "qwen38"])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
def test_qwen_dense_native_post_reader_and_actual_seal(geom_name, fmt):
    """Dense Qwen (qwen3_5 9B & qwen3_8 27B) RHT_128 post + sealers + fused _RhtSplitMerge256."""
    device = torch.device("cuda")
    g = _DENSE_GEOMS[geom_name]
    heads, kv, d = g.heads, g.kv_heads, g.head_dim
    rotates_k = rotated_bms_rotates_k(fmt)
    proj = _make_biased((64, g.attn_in_width), device=device, seed=71)
    gen = torch.Generator(device=device).manual_seed(71)
    q_norm = (torch.randn(d, device=device, generator=gen) * 0.1).bfloat16()
    k_norm = (torch.randn(d, device=device, generator=gen) * 0.1).bfloat16()
    rope_pos = torch.arange(64, device=device, dtype=torch.int32)[:, None].expand(-1, 3).contiguous()
    slots = torch.arange(64, device=device, dtype=torch.int64)
    query = torch.empty((64, heads, d), device=device, dtype=torch.bfloat16)
    gate = torch.empty((64, heads * d), device=device, dtype=torch.bfloat16)
    cache_bf = torch.empty((64, g.kv_record_bytes("bf16")), device=device, dtype=torch.uint8)
    _program(f"{geom_name}-base").launch(
        proj, q_norm, k_norm, rope_pos, slots, cache_bf, query, gate, scalars=(64,)
    )
    torch.cuda.synchronize()
    k0, v0 = cache_bf.cpu().view(torch.bfloat16).reshape(64, 2, kv, d).unbind(1)
    (ks, vs), (kwds, vwds) = _signs(d)
    sign_args = (kwds, vwds) if rotates_k else (vwds,)
    qr = _rot(query, ks, "contig4") if rotates_k else query.cpu().clone()
    kr = _rot(k0, ks, "contig4") if rotates_k else k0
    vr = _rot(v0, vs, "contig4")
    gate_ref = gate.clone()
    rec = integer_record_layout(kv, d, d, fmt[:-1])
    page = integer_page_layout(kv, d, d, fmt[:-1])
    expected = pack_gqa_record_torch(kr, vr, rec)
    stage_expected = vr.flatten(1) if not rotates_k else torch.cat((kr.flatten(1), vr.flatten(1)), dim=1)

    # 1. Exact-row dense post (live_rows=False, V-only i8:i4mr omits k_signs).
    post_exact = _program(f"{geom_name}-post-{fmt}")
    c = post_exact.geometry["staging_channels"]
    cache = torch.full((1, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    stage = torch.empty((1, 64, c), device=device, dtype=torch.bfloat16)
    launch_rows = torch.empty_like(stage[0])
    stage_slots = torch.full((64,), 0, device=device, dtype=torch.int32)
    for n in (0, 1, 7, 64):
        query.fill_(-91)
        gate.fill_(-91)
        stage.fill_(-91)
        launch_rows.fill_(-91)
        cache.fill_(0xA5)
        post_exact.launch(
            proj, q_norm, k_norm, rope_pos, slots, cache, query, gate,
            stage, stage_slots, launch_rows, *sign_args, scalars=(n, 64 * c, c),
        )
        torch.cuda.synchronize()
        assert torch.equal(query[:n].cpu(), qr[:n])
        assert torch.equal(gate[:n], gate_ref[:n])
        assert (query[n:] == -91).all() and (gate[n:] == -91).all()
        assert torch.equal(stage[0, :n].cpu(), stage_expected[:n])
        assert torch.equal(launch_rows[:n].cpu(), stage_expected[:n])
        assert (stage[0, n:] == -91).all() and (launch_rows[n:] == -91).all()
        record = cache.flatten()[: page.headers_offset].reshape(64, rec.record_bytes)
        assert torch.equal(record[:n].cpu(), expected[:n])
        assert (record[n:] == 0xA5).all()
        assert (cache.flatten()[page.headers_offset :] == (0 if n else 0xA5)).all()

    cache_sealed = _seal_both(d, kv, fmt, kr, vr, cache, stage, launch_rows)

    # 2. Dense full_gqa m64 (decode exact + live graph) and m4096 (prefill exact).
    rows = 16
    pos64 = torch.arange(rows, device=device, dtype=torch.int64)
    pos64_neg = pos64.clone()
    pos64_neg[-1] = -1
    page_table = torch.full((1, 1), 0, device=device, dtype=torch.int32)
    out = torch.empty((rows, heads, d), device=device, dtype=torch.bfloat16)

    gqa_m64 = _program(f"{geom_name}-attn-m64-{fmt}")
    gqa_m64_live = _program(f"{geom_name}-attn-m64-{fmt}-live")
    gqa_m4096 = _program(f"{geom_name}-attn-m4096-{fmt}")
    scratch_m64 = torch.empty(gqa_m64.scratch_bytes(64)["scratch"], device=device, dtype=torch.uint8)
    scratch_m4096 = torch.empty(gqa_m4096.scratch_bytes(rows)["scratch"], device=device, dtype=torch.uint8)
    live = torch.full((1,), rows, device=device, dtype=torch.int32)

    for physical in (cache, cache_sealed):
        # Exact-row m64 decode + decode-width invariance + negative position -> 0.
        out.fill_(-91)
        gqa_m64.launch(
            query[:rows], physical, pos64_neg, page_table, out, scratch_m64, vwds,
            scalars=(rows, 0, 1),
        )
        torch.cuda.synchronize()
        full = out.clone()
        assert (full[-1] == 0).all()
        for n in (0, 1, 3, 15):
            out.fill_(-91)
            gqa_m64.launch(
                query[:rows], physical, pos64_neg, page_table, out, scratch_m64, vwds,
                scalars=(n, 0, 1),
            )
            torch.cuda.synchronize()
            assert torch.equal(out[:n], full[:n])
            assert (out[n:] == -91).all()

        # Live-rows m64 CUDA graph replay under kernel_resolution_guard.
        live.fill_(rows)

        def run_live():
            gqa_m64_live.launch(
                query[:rows], physical, pos64_neg, page_table, out, scratch_m64, vwds, live,
                scalars=(rows, 0, 1),
            )

        run_live()
        torch.cuda.synchronize()
        assert torch.equal(out, full)
        g_live = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_live):
            run_live()
        with kernel_resolution_guard(f"{geom_name} rotated full_gqa"):
            for n in (0, 1, 3, 15, 16):
                live.fill_(n)
                out.fill_(-91)
                g_live.replay()
                torch.cuda.synchronize()
                assert torch.equal(out[:n], full[:n])
                assert (out[n:] == -91).all()

        # Exact-row m4096 prefill (multi-token CTA) over contiguous positions 0..rows-1.
        out.fill_(-91)
        gqa_m4096.launch(
            query[:rows], physical, pos64, page_table, out, scratch_m4096, vwds,
            scalars=(rows, 0, 1),
        )
        torch.cuda.synchronize()
        prefill_out = out.clone()

        kd, vd = unpack_gqa_bms_page_torch(physical[0].cpu(), rec)
        kf = kd.float().repeat_interleave(heads // kv, dim=1)
        vf = vd.float().repeat_interleave(heads // kv, dim=1)
        ref = []
        for r in range(rows):
            scores = torch.einsum("hd,shd->hs", qr[r].float(), kf[: r + 1]) * g.softmax_scale
            prob = torch.softmax(scores, dim=-1).bfloat16().float()
            ref.append(torch.einsum("hs,shd->hd", prob, vf[: r + 1]))
        ref = rht128_fp32_emulate(torch.stack(ref), vs, inverse=True, layout="strided32").bfloat16()
        _assert_close_to_oracle(full[:-1].cpu(), ref[:-1], label=f"{geom_name} decode rotated BMS {fmt}")
        _assert_close_to_oracle(prefill_out.cpu(), ref, label=f"{geom_name} prefill rotated BMS {fmt}")


@pytest.mark.parametrize("dim", [128, 256])
def test_inverse_exact_device(dim):
    device = torch.device("cuda")
    (_, vs), (_, vwds) = _signs(dim)
    from tests.attention.test_gqa_bms_sealkv_i4 import _make_bms_test_kv

    v, _ = _make_bms_test_kv(64, 4, dim, 0, device=device, seed=404)
    partial = v.float()
    expected = rht128_fp32_emulate(partial.cpu(), vs, inverse=True, layout="strided32").bfloat16()
    out = torch.empty_like(v)

    # Exact-row ABI (live_rows=False).
    exact_kernel = _program(f"inverse-{dim}")
    for r in (0, 1, 17, 64):
        out.fill_(-91)
        exact_kernel.launch(partial, out, vwds, scalars=(r,))
        torch.cuda.synchronize()
        assert torch.equal(out[:r].cpu(), expected[:r])
        assert (out[r:] == -91).all()

    # Live-rows ABI (live_rows=True) under CUDA graph replay.
    live = torch.full((1,), 64, device=device, dtype=torch.int32)
    live_kernel = _program(f"inverse-{dim}-live")

    def run():
        live_kernel.launch(partial, out, vwds, live, scalars=(64,))

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    with kernel_resolution_guard("inverse exact device"):
        for r in (0, 1, 3, 15, 16, 17, 63, 64):
            live.fill_(r)
            out.fill_(-91)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out[:r].cpu(), expected[:r])
            assert (out[r:] == -91).all()


@pytest.mark.parametrize("kv", [2, 4])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
def test_lfm3_large_physical_page_ungated(kv, fmt):
    """Exercise actual >2 GiB addressing, sparse staging and disabled launch rows."""
    device = torch.device("cuda")
    heads = 4 * kv
    rotates_k = rotated_bms_rotates_k(fmt)
    src, qw, kw, cos, sin, pos = lfm_test._make_fixture(kv, device)
    src = src[:, : (heads + 2 * kv) * 128].contiguous()
    (ks, vs), (kwds, vwds) = _signs(128)
    sign_args = (kwds, vwds) if rotates_k else (vwds,)
    rec = integer_record_layout(kv, 128, 128, fmt[:-1])
    page = integer_page_layout(kv, 128, 128, fmt[:-1])
    pid = (1 << 31) // page.page_stride_bytes + 1
    assert pid * page.page_stride_bytes > 1 << 31
    query = torch.empty((64, heads, 128), device=device, dtype=torch.bfloat16)
    cache_bf = torch.empty((64, 2 * kv * 128), device=device, dtype=torch.bfloat16)
    _program(f"lfm3-baseungated-{kv}").launch(src, qw, kw, cos, sin, pos, pos, query, cache_bf, scalars=(64,))
    torch.cuda.synchronize()
    k, v = cache_bf.cpu().reshape(64, 2, kv, 128).unbind(1)
    qr = _rot(query, ks, "strided32") if rotates_k else query.cpu().clone()
    kr = _rot(k, ks, "strided32") if rotates_k else k
    vr = _rot(v, vs, "strided32")
    expected = pack_gqa_record_torch(kr, vr, rec)
    stage_expected = vr.flatten(1) if not rotates_k else torch.cat((kr.flatten(1), vr.flatten(1)), dim=1)
    # Allocate the genuine backing store; initialize only the accessed pages.
    cache = torch.empty((pid + 1, page.page_stride_bytes), device=device, dtype=torch.uint8)
    cache[0].fill_(0x5A)
    cache[pid].fill_(0xA5)
    slots = pos + 64 * pid
    slots[7] = -1
    stage_slots = torch.full((64,), 1, device=device, dtype=torch.int32)
    stage_slots[9] = -1
    live = torch.full((1,), 64, device=device, dtype=torch.int32)
    post = _program(f"lfm3-postungated-{kv}-{fmt}-live")
    c = post.geometry["staging_channels"]
    stage = torch.full((2, 64, c), -91, device=device, dtype=torch.bfloat16)
    launch_rows = torch.full_like(stage[0], -91)

    def issue():
        post.launch(
            src, qw, kw, cos, sin, pos, slots, query, cache, stage, stage_slots, launch_rows,
            *sign_args, live, scalars=(64, 64 * c, 0),
        )

    issue()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        issue()
    with kernel_resolution_guard("LFM3 big-pid post"):
        for n in (0, 1, 7, 8, 9, 10, 64):
            query.fill_(-91)
            cache[pid].fill_(0xA5)
            stage.fill_(-91)
            live.fill_(n)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(query[:n].cpu(), qr[:n])
            assert (query[n:] == -91).all() and (cache[0] == 0x5A).all()
            mask = (torch.arange(64) < n) & (torch.arange(64) != 7)
            stage_mask = mask & (torch.arange(64) != 9)
            actual = cache[pid, : page.headers_offset].reshape(64, rec.record_bytes).cpu()
            assert torch.equal(actual[mask], expected[mask])
            assert (actual[~mask] == 0xA5).all()
            assert (cache[pid, page.headers_offset :] == (0 if n else 0xA5)).all()
            assert torch.equal(stage[1].cpu()[stage_mask], stage_expected[stage_mask])
            assert (stage[1].cpu()[~stage_mask] == -91).all()
            assert (stage[0] == -91).all() and (launch_rows == -91).all()
    # Open page: read only populated causal prefix; negative position reads none.
    rows, splits = 8, 4
    positions = pos[:rows].clone()
    positions[-1] = -1
    table = torch.full((1, 1), pid, device=device, dtype=torch.int32)
    out = torch.empty((rows, heads, 128), device=device, dtype=torch.bfloat16)
    attn = _program(f"lfm3-attungated-{kv}-{fmt}-live")
    scratch = torch.empty(attn.scratch_bytes(rows)["scratch"], device=device, dtype=torch.uint8)
    live.fill_(rows)

    def read():
        attn.launch(query[:rows], cache, positions, table, out, scratch, vwds, live, scalars=(rows, 0, splits))

    read()
    torch.cuda.synchronize()
    full = out.clone()
    reader_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reader_graph):
        read()
    with kernel_resolution_guard("LFM3 big-pid reader"):
        for n in (0, 1, 3, 7, 8):
            out.fill_(-91)
            live.fill_(n)
            reader_graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out[:n], full[:n]) and (out[n:] == -91).all()
    kd, vd = unpack_gqa_bms_page_torch(cache[pid].cpu(), rec)
    ref = lfm_test._finish_o(
        torch.stack([lfm_test._split_reference(qr[r], kd, vd, int(positions[r]), splits) for r in range(rows)]),
        vs,
        None,
    )
    _assert_close_to_oracle(full.cpu(), ref, label="LFM3 large physical-page native open reader")
    assert (full[-1] == 0).all()


@pytest.mark.parametrize("family", ["qwen4_moe", "qwen38"])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
def test_qwen_large_physical_page_int64_addressing(family, fmt):
    """Exercise >2 GiB Int64 page addressing on Qwen4-MoE and dense Qwen3.8 RHT_128 kernels."""
    device = torch.device("cuda")
    is_moe = family == "qwen4_moe"
    g = QWEN4_MOE if is_moe else QWEN38_27B
    heads, kv, d = g.heads, g.kv_heads, g.head_dim
    rotates_k = rotated_bms_rotates_k(fmt)
    rec = integer_record_layout(kv, d, d, fmt[:-1])
    page = integer_page_layout(kv, d, d, fmt[:-1])
    pid = (1 << 31) // page.page_stride_bytes + 1
    assert pid * page.page_stride_bytes > 1 << 31

    proj = _make_biased((64, g.attn_in_width), device=device, seed=83)
    gen = torch.Generator(device=device).manual_seed(83)
    q_norm = (torch.randn(d, device=device, generator=gen) * 0.1).bfloat16()
    k_norm = (torch.randn(d, device=device, generator=gen) * 0.1).bfloat16()
    rope_pos = torch.arange(64, device=device, dtype=torch.int32)[:, None].expand(-1, 3).contiguous()
    slots0 = torch.arange(64, device=device, dtype=torch.int64)
    query = torch.empty((64, heads, d), device=device, dtype=torch.bfloat16)
    gate = torch.empty((64, heads * d), device=device, dtype=torch.bfloat16)
    cache_bf = torch.empty((64, g.kv_record_bytes("bf16")), device=device, dtype=torch.uint8)

    if is_moe:
        iq_norm = (torch.randn(128, device=device, generator=gen) * 0.1).bfloat16()
        ik_norm = (torch.randn(128, device=device, generator=gen) * 0.1).bfloat16()
        pool_slots = torch.full_like(slots0, -1)
        raw = torch.empty((64, 128), device=device, dtype=torch.bfloat16)
        index_cache = torch.empty((16, 128), device=device, dtype=torch.bfloat16)
        index_q = torch.empty((64, g.index_heads, 128), device=device, dtype=torch.bfloat16)
        _program("qwen4_moe-base").launch(
            proj, q_norm, k_norm, iq_norm, ik_norm, rope_pos, rope_pos, slots0, pool_slots,
            cache_bf, raw, index_cache, query, gate, index_q, scalars=(64,),
        )
    else:
        _program("qwen38-base").launch(
            proj, q_norm, k_norm, rope_pos, slots0, cache_bf, query, gate, scalars=(64,)
        )
    torch.cuda.synchronize()
    k0, v0 = cache_bf.cpu().view(torch.bfloat16).reshape(64, 2, kv, d).unbind(1)
    (ks, vs), (kwds, vwds) = _signs(d)
    sign_args = (kwds, vwds) if rotates_k else (vwds,)
    qr = _rot(query, ks, "contig4") if rotates_k else query.cpu().clone()
    kr = _rot(k0, ks, "contig4") if rotates_k else k0
    vr = _rot(v0, vs, "contig4")
    expected = pack_gqa_record_torch(kr, vr, rec)

    cache = torch.empty((pid + 1, page.page_stride_bytes), device=device, dtype=torch.uint8)
    cache[0].fill_(0x5A)
    cache[pid].fill_(0xA5)
    slots_hi = slots0 + 64 * pid
    post = _program(f"{family}-post-{fmt}")
    c = post.geometry["staging_channels"]
    stage = torch.full((1, 64, c), -91, device=device, dtype=torch.bfloat16)
    launch_rows = torch.full_like(stage[0], -91)
    stage_slots = torch.full((64,), 0, device=device, dtype=torch.int32)
    query.fill_(-91)
    if is_moe:
        raw_hi = torch.empty(((pid + 1) * 64, 128), device=device, dtype=torch.bfloat16)
        raw_hi[:64].fill_(-91)
        post.launch(
            proj, q_norm, k_norm, iq_norm, ik_norm, rope_pos, rope_pos, slots_hi, pool_slots,
            cache, raw_hi, index_cache, query, gate, index_q, stage, stage_slots, launch_rows,
            *sign_args, scalars=(64, 64 * c, 0),
        )
    else:
        raw_hi = None
        post.launch(
            proj, q_norm, k_norm, rope_pos, slots_hi, cache, query, gate,
            stage, stage_slots, launch_rows, *sign_args, scalars=(64, 64 * c, 0),
        )
    torch.cuda.synchronize()
    assert (cache[0] == 0x5A).all()
    if raw_hi is not None:
        assert (raw_hi[:64] == -91).all()
        assert torch.equal(raw_hi[64 * pid : 64 * pid + 64], raw)
        del raw_hi
    assert torch.equal(query.cpu(), qr)
    actual = cache[pid, : page.headers_offset].reshape(64, rec.record_bytes).cpu()
    assert torch.equal(actual, expected)
    assert (cache[pid, page.headers_offset :] == 0).all()

    # Read from physical page `pid` (> 2 GiB offset).
    rows = 8
    pos64 = torch.arange(rows, device=device, dtype=torch.int64)
    table = torch.full((1, 1), pid, device=device, dtype=torch.int32)
    out = torch.full((rows, heads, d), -91, device=device, dtype=torch.bfloat16)
    attn = _program(f"{family}-attn-m64-{fmt}")
    scratch = torch.empty(attn.scratch_bytes(64)["scratch"], device=device, dtype=torch.uint8)
    if is_moe:
        idx = torch.full((rows, g.sparse_topk), -1, device=device, dtype=torch.int32)
        for r in range(rows):
            idx[r, : r + 1] = torch.arange(r + 1, device=device, dtype=torch.int32)
        attn.launch(
            query[:rows], cache, pos64, table, idx, out, scratch, vwds,
            scalars=(rows, 1, 0, rows),
        )
    else:
        attn.launch(
            query[:rows], cache, pos64, table, out, scratch, vwds,
            scalars=(rows, 0, 1),
        )
    torch.cuda.synchronize()
    assert (cache[0] == 0x5A).all()
    kd, vd = unpack_gqa_bms_page_torch(cache[pid].cpu(), rec)
    kf = kd.float().repeat_interleave(heads // kv, dim=1)
    vf = vd.float().repeat_interleave(heads // kv, dim=1)
    ref = []
    for r in range(rows):
        scores = torch.einsum("hd,shd->hs", qr[r].float(), kf[: r + 1]) * g.softmax_scale
        prob = torch.softmax(scores, dim=-1).bfloat16().float()
        ref.append(torch.einsum("hs,shd->hd", prob, vf[: r + 1]))
    ref = rht128_fp32_emulate(torch.stack(ref), vs, inverse=True, layout="strided32").bfloat16()
    _assert_close_to_oracle(out.cpu(), ref, label=f"{family} big-pid >2GiB rotated BMS {fmt}")
