"""Review #2745 / Duel #717 Gate 2 regression suite: uniform decode/verify routing.

Verifies that every Duel #717 decode/verify path uses ONE uniform route per
static geometry/device across singleton (Q=1), batched (Q=2, 16, 17, 32, 33, 64),
and live_rows (cap=64) CUDA-graph twins, with:
  - Zero batch-row-count dispatch in Qwen4 HC (_Hc, Qwen4TmaHcUpMix) and
    #717-tuned Qwen4-MoE HC w_di / GDN a|b decode tiles (<= 64 rows).
  - Identical CUDA graph kernel node counts and kernel symbol sequences across
    Q = 1, 2, 16, 17, 32, 33, 64 (exact) and matching live_rows twins.
  - 0-bit difference on row_0 (and all shared prefix rows) across all widths.
"""
from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
import torch

TEST_ROWS = (1, 2, 16, 17, 32, 33, 64)


def _assert_no_rows_branch_ast(fn, *, allow_zero_guard: bool = True) -> None:
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            if "rows" not in names:
                continue
            text = ast.unparse(node)
            if allow_zero_guard and text.replace(" ", "") in ("rows>Int32(0)", "rows>0"):
                continue
            bad.append(text)
    assert not bad, f"{fn.__qualname__} branches on batch rows: {bad}"


def test_qwen4_hc_and_gdn_ba_uniform_route_contract_cpu():
    """CPU-only contract: zero singleton/row-band routing in #717 HC & GDN_ba paths."""
    from b12x.integration.cuteafd import _common, _qwen4_hc_fused, qwen4

    assert not hasattr(_qwen4_hc_fused, "Qwen4RowTiledTmaHcUpMix")
    assert not hasattr(_qwen4_hc_fused, "Qwen4TmaHcFoldUpMix")

    hc_moe = qwen4._Hc(_common.QWEN4_MOE, post=True, inject=True)
    hc_fn = qwen4._Hc(_common.QWEN38_FLASH_NEXT, post=True, inject=True)
    assert isinstance(hc_moe.up_mix, _qwen4_hc_fused.Qwen4TmaHcUpMix)
    assert isinstance(hc_fn.up_mix, _qwen4_hc_fused.Qwen4TmaHcUpMix)
    assert not hasattr(hc_moe, "fold_up_mix")
    assert not hasattr(hc_fn, "fold_up_mix")
    assert hc_moe.up_mix.tile_m == 16 and hc_fn.up_mix.tile_m == 16

    _assert_no_rows_branch_ast(qwen4._Hc._tail, allow_zero_guard=False)
    _assert_no_rows_branch_ast(_qwen4_hc_fused.Qwen4TmaHcUpMix._launch, allow_zero_guard=True)

    for shape in ((260, 8192), (256, 8192), (64, 2048)):
        tiles = _common.qwen4moe_decode_tiles(*shape)
        assert len(tiles) == 1 and tiles[0][0] == 64, (
            f"QWEN4_MOE_DECODE_TILES[{shape}] must use one uniform <=64 decode/verify tile, got {tiles}"
        )


def _graph_kernel_symbols(graph: torch.cuda.CUDAGraph) -> list[str]:
    import cuda.bindings.driver as cuda

    handle = cuda.CUgraph(graph.raw_cuda_graph())
    err, _, count = cuda.cuGraphGetNodes(handle, 0)
    assert err == cuda.CUresult.CUDA_SUCCESS
    err, nodes, _ = cuda.cuGraphGetNodes(handle, count)
    assert err == cuda.CUresult.CUDA_SUCCESS
    out = []
    for node in nodes:
        err, ntype = cuda.cuGraphNodeGetType(node)
        assert err == cuda.CUresult.CUDA_SUCCESS
        if ntype == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err, params = cuda.cuGraphKernelNodeGetParams(node)
            assert err == cuda.CUresult.CUDA_SUCCESS
            err2, raw = cuda.cuFuncGetName(params.func)
            assert err2 == cuda.CUresult.CUDA_SUCCESS
            out.append(raw.decode() if isinstance(raw, bytes) else str(raw))
    return out


def _bits_eq(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    ba = a.contiguous().view(torch.uint8)
    bb = b.contiguous().view(torch.uint8)
    diff = int((ba != bb).sum().item())
    assert diff == 0, f"{label}: {diff} byte mismatches"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen4moe_hc_uniform_topology_and_bitwise_invariance_gpu():
    from b12x.integration.cuteafd import qwen4
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(274501)
    h, s_cnt, c, r = g.hidden, g.hc_count, g.hc_width, g.hc_lowrank
    max_q = max(TEST_ROWS)

    res_in = (torch.randn((max_q, s_cnt, h), generator=gen, device=dev) * 0.2).bfloat16()
    delta = (torch.randn((max_q, h), generator=gen, device=dev) * 0.1).bfloat16()
    delta2 = (torch.randn((max_q, h), generator=gen, device=dev) * 0.1).bfloat16()
    inj_in = torch.ones((max_q, s_cnt), dtype=torch.bfloat16, device=dev)
    norm_w = (torch.randn((c,), generator=gen, device=dev) * 0.1).bfloat16()
    w_di = (torch.randn((r + s_cnt, c), generator=gen, device=dev) * (c ** -0.5)).bfloat16()
    w_down = w_di[:r].contiguous()
    w_up = (torch.randn((c, r), generator=gen, device=dev) * (r ** -0.5)).bfloat16()

    p_pre = qwen4.compile_qwen4_hc_pre_aot(g, live_rows=False)
    p_pre_l = qwen4.compile_qwen4_hc_pre_aot(g, live_rows=True)
    p_pp = qwen4.compile_qwen4_hc_post_pre_aot(g, live_rows=False)
    p_pp_l = qwen4.compile_qwen4_hc_post_pre_aot(g, live_rows=True)
    p_apn = qwen4.compile_qwen4_add_post_norm_aot(g, live_rows=False)
    p_apn_l = qwen4.compile_qwen4_add_post_norm_aot(g, live_rows=True)
    p_nrm = qwen4.compile_qwen4_hc_normed_aot(g, live_rows=False)
    p_nrm_l = qwen4.compile_qwen4_hc_normed_aot(g, live_rows=True)
    p_head = qwen4.compile_qwen4_head_aot(g, live_rows=False)
    p_head_l = qwen4.compile_qwen4_head_aot(g, live_rows=True)

    sc_bytes = max(
        p_pre.scratch_bytes(max_q)["scratch"],
        p_pp.scratch_bytes(max_q)["scratch"],
        p_nrm.scratch_bytes(max_q)["scratch"],
        p_head.scratch_bytes(max_q)["scratch"],
    )
    sc = torch.empty(sc_bytes, dtype=torch.uint8, device=dev)
    res_out = torch.empty_like(res_in)
    y_out = torch.empty((max_q, h), dtype=torch.bfloat16, device=dev)
    inj_out = torch.empty_like(inj_in)
    normed = torch.empty_like(res_in)
    delta_out = torch.empty_like(delta)
    d_live = torch.tensor([max_q], dtype=torch.int32, device=dev)

    # hc_post_pre: topology + row_0 / prefix invariance across exact & live_cap64
    exact_syms = {}
    exact_outs = {}
    for q in TEST_ROWS:
        inj_work = inj_in[:q].clone()
        p_pp.launch(delta[:q], res_in[:q], inj_work, norm_w, w_di, w_up, res_out[:q], y_out[:q], sc, scalars=(q,))
        torch.cuda.synchronize()
        inj_work = inj_in[:q].clone()
        gr = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(gr):
            p_pp.launch(delta[:q], res_in[:q], inj_work, norm_w, w_di, w_up, res_out[:q], y_out[:q], sc, scalars=(q,))
        gr.replay()
        torch.cuda.synchronize()
        exact_syms[q] = _graph_kernel_symbols(gr)
        exact_outs[q] = (y_out[:q].clone(), inj_work.clone(), res_out[:q].clone())

    ref_syms = exact_syms[1]
    assert len(ref_syms) == 4, f"expected 4 kernels in hc_post_pre, got {len(ref_syms)}"
    for q in TEST_ROWS:
        assert exact_syms[q] == ref_syms, f"hc_post_pre symbol mismatch at Q={q}: {exact_syms[q]} vs {ref_syms}"
        _bits_eq(exact_outs[q][0][:1], exact_outs[1][0], f"hc_post_pre exact y row_0 Q={q}")
        _bits_eq(exact_outs[q][1][:1], exact_outs[1][1], f"hc_post_pre exact inject row_0 Q={q}")
        _bits_eq(exact_outs[q][2][:1], exact_outs[1][2], f"hc_post_pre exact res row_0 Q={q}")

    inj_live = inj_in.clone()
    d_live.fill_(max_q)
    p_pp_l.launch(delta, res_in, inj_live, norm_w, w_di, w_up, res_out, y_out, sc, d_live, scalars=(max_q,))
    torch.cuda.synchronize()
    gr_l = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(gr_l):
        p_pp_l.launch(delta, res_in, inj_live, norm_w, w_di, w_up, res_out, y_out, sc, d_live, scalars=(max_q,))
    live_syms = _graph_kernel_symbols(gr_l)
    assert len(live_syms) == len(ref_syms), f"hc_post_pre live node count {len(live_syms)} != exact {len(ref_syms)}"
    for q in TEST_ROWS:
        inj_live.copy_(inj_in)
        y_out.fill_(float("nan"))
        res_out.fill_(float("nan"))
        d_live.fill_(q)
        gr_l.replay()
        torch.cuda.synchronize()
        _bits_eq(y_out[:q], exact_outs[q][0], f"hc_post_pre live vs exact y Q={q}")
        _bits_eq(inj_live[:q], exact_outs[q][1], f"hc_post_pre live vs exact inject Q={q}")
        _bits_eq(res_out[:q], exact_outs[q][2], f"hc_post_pre live vs exact res Q={q}")

    # hc_pre, add_post_norm, hc_normed, head: topology + row_0 invariance
    for name, fn_e, fn_l, expected_nodes in (
        (
            "hc_pre",
            lambda q: p_pre.launch(res_in[:q], norm_w, w_di, w_up, y_out[:q], inj_out[:q], sc, scalars=(q,)),
            lambda: p_pre_l.launch(res_in, norm_w, w_di, w_up, y_out, inj_out, sc, d_live, scalars=(max_q,)),
            4,
        ),
        (
            "add_post_norm",
            lambda q: p_apn.launch(delta[:q], delta2[:q], res_in[:q], inj_in[:q], norm_w, delta_out[:q], res_out[:q], normed[:q], scalars=(q,)),
            lambda: p_apn_l.launch(delta, delta2, res_in, inj_in, norm_w, delta_out, res_out, normed, d_live, scalars=(max_q,)),
            1,
        ),
        (
            "hc_normed",
            lambda q: p_nrm.launch(normed[:q], inj_out[:q], w_di, w_up, y_out[:q], sc, scalars=(q,)),
            lambda: p_nrm_l.launch(normed, inj_out, w_di, w_up, y_out, sc, d_live, scalars=(max_q,)),
            3,
        ),
        (
            "head",
            lambda q: p_head.launch(res_in[:q], norm_w, w_down, w_up, y_out[:q], sc, scalars=(q,)),
            lambda: p_head_l.launch(res_in, norm_w, w_down, w_up, y_out, sc, d_live, scalars=(max_q,)),
            4,
        ),
    ):
        syms_by_q = {}
        y_by_q = {}
        for q in TEST_ROWS:
            fn_e(q)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(gr):
                fn_e(q)
            gr.replay()
            torch.cuda.synchronize()
            syms_by_q[q] = _graph_kernel_symbols(gr)
            y_by_q[q] = (normed[:q].clone() if name == "add_post_norm" else y_out[:q].clone())
        assert len(syms_by_q[1]) == expected_nodes, f"{name}: expected {expected_nodes} nodes, got {len(syms_by_q[1])}"
        for q in TEST_ROWS:
            assert syms_by_q[q] == syms_by_q[1], f"{name}: symbol mismatch at Q={q}"
            _bits_eq(y_by_q[q][:1], y_by_q[1], f"{name} exact row_0 Q={q}")
        d_live.fill_(max_q)
        fn_l()
        torch.cuda.synchronize()
        gr_l = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(gr_l):
            fn_l()
        assert len(_graph_kernel_symbols(gr_l)) == expected_nodes, f"{name}: live node count mismatch"
        for q in TEST_ROWS:
            d_live.fill_(q)
            gr_l.replay()
            torch.cuda.synchronize()
            got = normed[:q] if name == "add_post_norm" else y_out[:q]
            _bits_eq(got, y_by_q[q], f"{name} live vs exact Q={q}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen4moe_attn_and_gdn_uniform_topology_and_bitwise_invariance_gpu():
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(274502)
    max_q = max(TEST_ROWS)
    d_live = torch.tensor([max_q], dtype=torch.int32, device=dev)

    # 1. Sparse GQA FP8 & BF16 (direct GQA8, 1 node uniformly across Q=1..64 & live_cap64)
    for stem, fmt in (("qwen4moe_sparse_gqa_kv_fp8_m64", "fp8"), ("qwen4moe_sparse_gqa_m64", "bf16")):
        prog_e = compile_qwen4moe_core(stem, live_rows=False)
        prog_l = compile_qwen4moe_core(stem, live_rows=True)
        sc = torch.empty(prog_e.scratch_bytes(max_q)["scratch"], dtype=torch.uint8, device=dev)
        pages = 4
        rec_b = g.kv_record_bytes(fmt)
        kvc = torch.randint(0, 64, (pages, g.page_rows * rec_b), generator=gen, dtype=torch.uint8, device=dev)
        if fmt == "fp8":
            view = kvc.view(pages, g.page_rows, rec_b)
            view[:, :, 2 * g.kv_heads * g.head_dim:] = torch.ones(
                (pages, g.page_rows, 2 * g.kv_heads), dtype=torch.float32, device=dev
            ).view(torch.uint8)
        else:
            kvc.view(-1).view(torch.bfloat16).copy_(
                (torch.randn(kvc.numel() // 2, generator=gen, device=dev) * 0.25).bfloat16()
            )
        query = (torch.randn((max_q, g.heads, g.head_dim), generator=gen, device=dev) * 0.25).bfloat16()
        pos = torch.arange(180, 180 + max_q, dtype=torch.int64, device=dev)
        pt = torch.arange(pages, dtype=torch.int32, device=dev)
        idx = torch.full((max_q, g.sparse_topk), -1, dtype=torch.int32, device=dev)
        idx[:, :128] = torch.arange(128, dtype=torch.int32, device=dev)
        out = torch.empty((max_q, g.heads * g.head_dim), dtype=torch.bfloat16, device=dev)

        syms_by_q, outs_by_q = {}, {}
        for q in TEST_ROWS:
            prog_e.launch(query[:q], kvc, pos[:q], pt, idx[:q], out[:q], sc, scalars=(q, pages, 0, max_q))
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(gr):
                prog_e.launch(query[:q], kvc, pos[:q], pt, idx[:q], out[:q], sc, scalars=(q, pages, 0, max_q))
            gr.replay()
            torch.cuda.synchronize()
            syms_by_q[q] = _graph_kernel_symbols(gr)
            outs_by_q[q] = out[:q].clone()
        assert len(syms_by_q[1]) == 1
        for q in TEST_ROWS:
            assert syms_by_q[q] == syms_by_q[1], f"{stem} symbol mismatch at Q={q}"
            _bits_eq(outs_by_q[q][:1], outs_by_q[1], f"{stem} row_0 Q={q}")
        d_live.fill_(max_q)
        prog_l.launch(query, kvc, pos, pt, idx, out, sc, d_live, scalars=(max_q, pages, 0, max_q))
        torch.cuda.synchronize()
        gr_l = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(gr_l):
            prog_l.launch(query, kvc, pos, pt, idx, out, sc, d_live, scalars=(max_q, pages, 0, max_q))
        assert len(_graph_kernel_symbols(gr_l)) == 1
        for q in TEST_ROWS:
            d_live.fill_(q)
            gr_l.replay()
            torch.cuda.synchronize()
            _bits_eq(out[:q], outs_by_q[q], f"{stem} live vs exact Q={q}")

    # 2. GDN projected (ba_proj [64, 2048] + conv + recurrent + gated_norm: 4 nodes uniformly)
    proj_e = compile_qwen4moe_core("qwen4moe_gdn_projected_m64", live_rows=False)
    proj_l = compile_qwen4moe_core("qwen4moe_gdn_projected_m64", live_rows=True)
    h, c, v, vh = g.hidden, g.gdn_conv_width, g.gdn_value_width, g.gdn_value_heads
    w_ba = (torch.randn((2 * vh, h), generator=gen, device=dev) * (h ** -0.5)).bfloat16()
    conv_w = (torch.randn((c, 4), generator=gen, device=dev) * 0.2).float()
    a_log = (torch.randn((vh,), generator=gen, device=dev) * 0.2).float()
    dt_bias = (torch.randn((vh,), generator=gen, device=dev) * 0.2).float()
    norm_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    x = (torch.randn((max_q, h), generator=gen, device=dev) * 0.2).bfloat16()
    qkv = (torch.randn((max_q, c), generator=gen, device=dev) * 0.2).bfloat16()
    z = (torch.randn((max_q, v), generator=gen, device=dev) * 0.2).bfloat16()
    conv_s = torch.zeros((2, 3, c), dtype=torch.bfloat16, device=dev)
    state = torch.zeros((2, vh, 128, 128), dtype=torch.float32, device=dev)
    slots = torch.zeros((max_q,), dtype=torch.int32, device=dev)
    first = torch.zeros((max_q,), dtype=torch.int32, device=dev)
    out_v = torch.empty((max_q, v), dtype=torch.bfloat16, device=dev)
    rep = torch.empty((proj_e.geometry["replay_bytes"] // 4,), dtype=torch.float32, device=dev)
    sc_p = torch.empty((proj_e.scratch_bytes(max_q)["scratch"],), dtype=torch.uint8, device=dev)

    syms_by_q, outs_by_q = {}, {}
    for q in TEST_ROWS:
        proj_e.launch(x[:q], qkv[:q], z[:q], w_ba, conv_w, a_log, dt_bias, norm_w, conv_s, state,
                      slots[:q], first[:q], out_v[:q], rep, sc_p, scalars=(q, 1))
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(gr):
            proj_e.launch(x[:q], qkv[:q], z[:q], w_ba, conv_w, a_log, dt_bias, norm_w, conv_s, state,
                          slots[:q], first[:q], out_v[:q], rep, sc_p, scalars=(q, 1))
        gr.replay()
        torch.cuda.synchronize()
        syms_by_q[q] = _graph_kernel_symbols(gr)
        outs_by_q[q] = out_v[:q].clone()
    for q in TEST_ROWS:
        assert syms_by_q[q] == syms_by_q[1], f"gdn_projected symbol mismatch at Q={q}: {syms_by_q[q]} vs {syms_by_q[1]}"
        _bits_eq(outs_by_q[q][:1], outs_by_q[1], f"gdn_projected row_0 Q={q}")

    d_live.fill_(max_q)
    proj_l.launch(x, qkv, z, w_ba, conv_w, a_log, dt_bias, norm_w, conv_s, state,
                  slots, first, out_v, rep, sc_p, d_live, scalars=(max_q, 1))
    torch.cuda.synchronize()
    gr_l = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(gr_l):
        proj_l.launch(x, qkv, z, w_ba, conv_w, a_log, dt_bias, norm_w, conv_s, state,
                      slots, first, out_v, rep, sc_p, d_live, scalars=(max_q, 1))
    assert len(_graph_kernel_symbols(gr_l)) == len(syms_by_q[1])
    for q in TEST_ROWS:
        d_live.fill_(q)
        gr_l.replay()
        torch.cuda.synchronize()
        _bits_eq(out_v[:q], outs_by_q[q], f"gdn_projected live vs exact Q={q}")
