"""Oracle, invariance, frozen-callable, and CUDA-graph tests for 3-stream Wide Residual."""

from __future__ import annotations

import pytest
import torch

import b12x
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.norm import wide_residual
from b12x.norm.wide_residual import reference
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not wide_residual.is_supported(),
    reason="requires CUDA and CuTe DSL",
)


def _make_inputs(
    rows: int,
    hidden_size: int,
    *,
    streams: int = 3,
    logit_dtype: torch.dtype = torch.float32,
    seed: int = 20261218,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x_streams = (
        torch.randn((rows, streams * hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    update = (
        torch.randn((rows, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    extra_update = (
        torch.randn((rows, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
        * 0.25
    )
    read_logit = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    read_logit2 = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    write_logit = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    retention_logit = torch.randn((streams,), generator=gen, device="cuda", dtype=logit_dtype)
    weight = torch.randn((hidden_size,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    weight2 = torch.randn((hidden_size,), generator=gen, device="cuda", dtype=torch.bfloat16) + 1.0
    return (
        x_streams,
        update,
        extra_update,
        read_logit,
        read_logit2,
        write_logit,
        retention_logit,
        weight,
        weight2,
    )


@pytest.mark.parametrize("hidden_size", [3072, 5632])
@pytest.mark.parametrize("rows", [1, 4, 16, 64, 128, 2048])
@pytest.mark.parametrize("logit_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_wide_residual_read_norm_and_write_oracle(hidden_size: int, rows: int, logit_dtype: torch.dtype):
    (
        x_streams,
        update,
        extra_update,
        read_logit,
        read_logit2,
        write_logit,
        retention_logit,
        weight,
        weight2,
    ) = _make_inputs(rows, hidden_size, logit_dtype=logit_dtype)

    # 1. Single read_norm
    out = wide_residual.read_norm(x_streams, read_logit, weight, eps=1e-5)
    ref_out = reference.wide_residual_read_norm_ref(x_streams, read_logit, weight, 1e-5, 3)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out).item() > 0
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref_out.float().flatten(), dim=0
    ).item()
    assert cos > 0.99999, f"low cosine similarity {cos}"

    # 2. Dual read_norm (mixer + shortcut_moe pre-attention read)
    out1, out2 = wide_residual.read_norm(
        x_streams,
        read_logit,
        weight,
        eps=1e-5,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
    )
    ref_out2 = reference.wide_residual_read_norm_ref(x_streams, read_logit2, weight2, 1e-5, 3)
    assert torch.equal(out1, out)
    torch.testing.assert_close(out2.float(), ref_out2.float(), atol=2e-2, rtol=2e-2)

    # 3. Standalone write (out-of-place, in-place, and with extra_update)
    new_s = wide_residual.write(x_streams, update, write_logit, retention_logit, max_forget=0.1)
    ref_s = reference.wide_residual_write_ref(x_streams, update, write_logit, retention_logit, 0.1, 3)
    torch.testing.assert_close(new_s.float(), ref_s.float(), atol=2e-2, rtol=2e-2)

    inplace_s = x_streams.clone()
    wide_residual.write(
        inplace_s, update, write_logit, retention_logit, max_forget=0.1, out_streams=inplace_s
    )
    assert torch.equal(inplace_s, new_s)

    new_s_ext = wide_residual.write(
        x_streams,
        update,
        write_logit,
        retention_logit,
        max_forget=0.1,
        extra_update=extra_update,
    )
    ref_s_ext = reference.wide_residual_write_ref(
        x_streams, update, write_logit, retention_logit, 0.1, 3, extra_update=extra_update
    )
    torch.testing.assert_close(new_s_ext.float(), ref_s_ext.float(), atol=2e-2, rtol=2e-2)

    # 4. Fused write_read_norm must match write + read_norm bit-for-bit!
    fused_s, fused_o1, fused_o2 = wide_residual.write_read_norm(
        x_streams,
        update,
        write_logit,
        retention_logit,
        read_logit,
        weight,
        max_forget=0.1,
        eps=1e-5,
        extra_update=extra_update,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
    )
    seq_o1, seq_o2 = wide_residual.read_norm(
        new_s_ext,
        read_logit,
        weight,
        eps=1e-5,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
    )
    assert torch.equal(fused_s, new_s_ext)
    assert torch.equal(fused_o1, seq_o1)
    assert torch.equal(fused_o2, seq_o2)


@pytest.mark.parametrize("hidden_size", [3072, 5632])
@pytest.mark.parametrize("rows", [1, 17, 64, 128, 129])
@torch.inference_mode()
def test_wide_residual_fused_mxfp8_quant(hidden_size: int, rows: int):
    x_streams, update, _, read_logit, read_logit2, write_logit, retention_logit, weight, weight2 = (
        _make_inputs(rows, hidden_size)
    )
    groups = hidden_size // 32
    m_tiles = (rows + 127) // 128
    k_tiles = (groups + 3) // 4
    mma_nbytes = m_tiles * k_tiles * 512

    out1 = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
    q1 = torch.empty((rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
    sr1 = torch.empty((rows, groups), dtype=torch.uint8, device="cuda")
    smma1 = torch.full((mma_nbytes,), 0xA5, dtype=torch.uint8, device="cuda")

    out2 = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
    q2 = torch.empty((rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
    sr2 = torch.empty((rows, groups), dtype=torch.uint8, device="cuda")
    smma2 = torch.full((mma_nbytes,), 0x5A, dtype=torch.uint8, device="cuda")

    wide_residual.write_read_norm(
        x_streams,
        update,
        write_logit,
        retention_logit,
        read_logit,
        weight,
        max_forget=0.1,
        eps=1e-5,
        out=out1,
        q=q1,
        scale_rows=sr1,
        scale_mma=smma1,
        read_logit2=read_logit2,
        norm_weight2=weight2,
        eps2=1e-5,
        out2=out2,
        q2=q2,
        scale_rows2=sr2,
        scale_mma2=smma2,
    )

    ref_q1, ref_sr1, ref_smma1 = reference.quantize_activations_mxfp8_ref(out1)
    ref_q2, ref_sr2, ref_smma2 = reference.quantize_activations_mxfp8_ref(out2)

    assert torch.equal(sr1, ref_sr1)
    assert torch.equal(smma1, ref_smma1)
    assert torch.equal(q1.view(torch.uint8), ref_q1.view(torch.uint8))
    assert torch.equal(sr2, ref_sr2)
    assert torch.equal(smma2, ref_smma2)
    assert torch.equal(q2.view(torch.uint8), ref_q2.view(torch.uint8))


@pytest.mark.parametrize("hidden_size", [3072, 5632])
@torch.inference_mode()
def test_wide_residual_batch_invariance_frozen_callable_and_cuda_graph(hidden_size: int):
    x_all, u_all, e_all, rl1, rl2, wl, retl, w1, w2 = _make_inputs(128, hidden_size, seed=77)
    caps = wide_residual.Caps(device="cuda", hidden_size=hidden_size, streams=3)

    p_read = wide_residual.plan(
        caps,
        invocation=FrozenMapping({"operation": "read_norm", "dual_read": True}),
    )
    p_wr = wide_residual.plan(
        caps,
        invocation=FrozenMapping(
            {
                "operation": "write_read_norm",
                "dual_read": True,
                "has_extra_update": True,
                "quantize": True,
                "store_scale_rows": True,
                "store_scale_mma": True,
            }
        ),
    )
    noop = lambda _state: PreparedCall(run=lambda: None)
    req_read = p_read.request(name="read", prepare_call=noop)
    req_wr = p_wr.request(name="wr", prepare_call=noop)

    with PreparationSession(device="cuda", autotune=False) as session:
        session.prepare((req_read, req_wr))
        if True:
            # Prove multiple live row counts reuse the exact same compiled callable under frozen resolution
            # and are 100% bitwise identical (m1 == m4 == m16 == m64 == m128).
            with kernel_resolution_guard("frozen"):
                ref_s128 = torch.empty_like(x_all)
                ref_o1_128 = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
                ref_o2_128 = torch.empty((128, hidden_size), dtype=torch.bfloat16, device="cuda")
                ref_q1_128 = torch.empty((128, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
                ref_sr1_128 = torch.empty((128, hidden_size // 32), dtype=torch.uint8, device="cuda")
                ref_smma1_128 = torch.empty((128 * (hidden_size // 32),), dtype=torch.uint8, device="cuda")
                wide_residual.write_read_norm(
                    x_all, u_all, wl, retl, rl1, w1,
                    extra_update=e_all, out_streams=ref_s128, out=ref_o1_128,
                    q=ref_q1_128, scale_rows=ref_sr1_128, scale_mma=ref_smma1_128,
                    read_logit2=rl2, norm_weight2=w2, out2=ref_o2_128, plan=p_wr,
                )
                for live_rows in (1, 4, 16, 64, 128):
                    o1, o2 = wide_residual.read_norm(
                        x_all[:live_rows], rl1, w1, read_logit2=rl2, norm_weight2=w2, plan=p_read
                    )
                    if live_rows == 1:
                        base_r1, base_r2 = o1.clone(), o2.clone()
                    assert torch.equal(o1[:1], base_r1)
                    assert torch.equal(o2[:1], base_r2)

                    ns = torch.empty_like(x_all[:live_rows])
                    oo1 = torch.empty((live_rows, hidden_size), dtype=torch.bfloat16, device="cuda")
                    oo2 = torch.empty((live_rows, hidden_size), dtype=torch.bfloat16, device="cuda")
                    qq1 = torch.empty((live_rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
                    ssr1 = torch.empty((live_rows, hidden_size // 32), dtype=torch.uint8, device="cuda")
                    m_tiles = (live_rows + 127) // 128
                    k_tiles = ((hidden_size // 32) + 3) // 4
                    ssmma1 = torch.empty((m_tiles * k_tiles * 512,), dtype=torch.uint8, device="cuda")
                    wide_residual.write_read_norm(
                        x_all[:live_rows], u_all[:live_rows], wl, retl, rl1, w1,
                        extra_update=e_all[:live_rows], out_streams=ns, out=oo1,
                        q=qq1, scale_rows=ssr1, scale_mma=ssmma1,
                        read_logit2=rl2, norm_weight2=w2, out2=oo2, plan=p_wr,
                    )
                    assert torch.equal(ns, ref_s128[:live_rows])
                    assert torch.equal(oo1, ref_o1_128[:live_rows])
                    assert torch.equal(oo2, ref_o2_128[:live_rows])
                    assert torch.equal(qq1.view(torch.uint8), ref_q1_128[:live_rows].view(torch.uint8))
                    assert torch.equal(ssr1, ref_sr1_128[:live_rows])

                # CUDA graph capture and replay with zero replay allocation.
                rows = 16
                g_x = x_all[:rows].clone()
                g_u = u_all[:rows].clone()
                g_e = e_all[:rows].clone()
                g_ns = torch.empty_like(g_x)
                g_o1 = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
                g_o2 = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
                g_q1 = torch.empty((rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda")
                g_sr1 = torch.empty((rows, hidden_size // 32), dtype=torch.uint8, device="cuda")
                g_smma1 = torch.empty((128 * (hidden_size // 32),), dtype=torch.uint8, device="cuda")

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    wide_residual.write_read_norm(
                        g_x, g_u, wl, retl, rl1, w1,
                        extra_update=g_e, out_streams=g_ns, out=g_o1,
                        q=g_q1, scale_rows=g_sr1, scale_mma=g_smma1,
                        read_logit2=rl2, norm_weight2=w2, out2=g_o2, plan=p_wr,
                    )
                torch.cuda.synchronize()
                alloc_before = torch.cuda.memory_allocated()
                g_ns.zero_()
                g_o1.zero_()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == alloc_before
                assert torch.equal(g_ns, ref_s128[:rows])
                assert torch.equal(g_o1, ref_o1_128[:rows])
                assert torch.equal(g_o2, ref_o2_128[:rows])
                del graph
