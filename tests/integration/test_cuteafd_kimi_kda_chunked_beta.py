"""Regression tests for PeerSwarm #529: KDA chunked prefill beta precision.

``KDAGeometry`` (Kimi K3/K3.1, Ling-3.2-flash) specifies FP32 ``sigmoid(b)``
(``kda_layout(g)["round_recurrent_beta"] == False``), while ``GLMFGeometry``
(GLM 5.3 Flash) rounds ``bf16(sigmoid(b))`` (``round_recurrent_beta == True``).

Verifies that ``_KdaChunked`` and all chunked prefill AOT programs honor
``kda_layout(g)["round_recurrent_beta"]`` across ``KDAGeometry`` and
``GLMFGeometry``, preserve ``GLMFGeometry``'s cache key, match token-by-token
recurrent decode and an independent FP32 Torch oracle, and reuse the same
compiled callable across multiple live row counts and CUDA graph replays.
"""
from __future__ import annotations

from dataclasses import replace

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32, Int64
import pytest
import torch

from ..conftest import require_b12x

_PROGRAMS: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _torch_kda_recurrence_oracle(
    qkv: torch.Tensor,
    g_raw: torch.Tensor,
    b_raw: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    init_state: torch.Tensor,
    *,
    lower_bound: float = -5.0,
    round_beta: bool = False,
    eps: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP32 Torch oracle for single-sequence KDA recurrence."""
    rows = qkv.shape[0]
    heads = a_log.shape[0]
    d = heads * 128
    q = qkv[:, :d].view(rows, heads, 128).float()
    k = qkv[:, d:2 * d].view(rows, heads, 128).float()
    v = qkv[:, 2 * d:3 * d].view(rows, heads, 128).float()
    g_in = g_raw.view(rows, heads, 128).float()
    rate = torch.exp(a_log.float()).view(1, heads, 1)
    bias = dt_bias.float().view(1, heads, 128)

    q_norm = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + eps) * (128.0 ** -0.5)
    k_norm = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + eps)
    decay = torch.exp(float(lower_bound) * torch.sigmoid(rate * (g_in + bias)))
    beta = torch.sigmoid(b_raw.float())
    if round_beta:
        beta = beta.bfloat16().float()

    state = init_state[0].float().clone()
    outs = []
    for t in range(rows):
        state = state * decay[t].unsqueeze(1)
        memory = torch.einsum("hvk,hk->hv", state, k_norm[t])
        delta = (v[t] - memory) * beta[t].unsqueeze(-1)
        state = state + delta.unsqueeze(-1) * k_norm[t].unsqueeze(1)
        outs.append(torch.einsum("hvk,hk->hv", state, q_norm[t]).bfloat16())
    return torch.stack(outs, dim=0).reshape(rows, d), state.unsqueeze(0), beta


def _torch_projected_kda_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay_raw: torch.Tensor,
    gate: torch.Tensor,
    b_raw: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    o_norm: torch.Tensor,
    init_conv: torch.Tensor,
    init_state: torch.Tensor,
    *,
    lower_bound: float = -5.0,
    norm_eps: float = 1.0e-5,
    round_beta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP32 Torch oracle for projected KDA (conv + recurrence + gated norm)."""
    rows, d = q.shape
    heads = a_log.shape[0]
    raw_qkv = torch.cat([q, k, v], dim=-1)  # [rows, 3*d] bf16
    padded = torch.cat([init_conv[0], raw_qkv], dim=0).float()  # [rows+3, 3*d]
    conv_acc = torch.zeros((rows, 3 * d), dtype=torch.float32, device=q.device)
    for tap in range(4):
        conv_acc = conv_acc + padded[tap:tap + rows] * conv_w[:, tap].float().unsqueeze(0)
    qkv_conv = torch.nn.functional.silu(conv_acc).bfloat16()
    final_conv = padded[-3:].bfloat16().unsqueeze(0)

    o_rec, final_state, _ = _torch_kda_recurrence_oracle(
        qkv_conv, decay_raw, b_raw, a_log, dt_bias, init_state,
        lower_bound=lower_bound, round_beta=round_beta,
    )
    o_h = o_rec.view(rows, heads, 128).float()
    g_h = gate.view(rows, heads, 128).float()
    inv_rms = torch.rsqrt(o_h.square().mean(dim=-1, keepdim=True) + norm_eps)
    y = (o_norm.float().view(1, 1, 128) * (o_h * inv_rms) * torch.sigmoid(g_h)).bfloat16()
    return y.reshape(rows, d), final_state, final_conv


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-20))


def _compile_chunked_wrapper(g, max_rows: int, tag: str):
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd.glmf import _KdaChunked

    key = ("chunked_wrapper", tag, g, max_rows)
    if key not in _PROGRAMS:
        core = _KdaChunked(g, max_rows)
        h, d = g.kda_heads, g.kda_width

        class Chunked:
            @cute.jit
            def __call__(self, qkv: cute.Pointer, gate: cute.Pointer, beta: cute.Pointer,
                         a_log: cute.Pointer, bias: cute.Pointer, state: cute.Pointer,
                         slots: cute.Pointer, out: cute.Pointer, scratch: cute.Pointer,
                         live: Int32, stream: cuda.CUstream):
                core(qkv, gate, beta, a_log, bias, state, slots, out, Int64(scratch.toint()),
                     3 * d, d, h, live, stream)

        prog = compile_program(
            Chunked(), name=f"test_kimi_kda_chunked_{tag}",
            operands=(Operand("qkv", torch.bfloat16, f"[rows,{3 * d}]"),
                      Operand("gate", torch.bfloat16, f"[rows,{d}]"),
                      Operand("beta", torch.bfloat16, f"[rows,{h}]"),
                      Operand("a_log", torch.float32, f"[{h}]"),
                      Operand("bias", torch.float32, f"[{d}]"),
                      Operand("state", torch.float32, f"[1,{h},128,128]", "inout"),
                      Operand("slots", torch.int32, "[rows]"),
                      Operand("out", torch.bfloat16, f"[rows,{d}]", "out"),
                      Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch")),
            scalars=(Scalar("live"),),
            key=(tag, g, max_rows, core.key()),
        )
        _PROGRAMS[key] = (core, prog)
    return _PROGRAMS[key]


def _compile_recurrent_wrapper(g, tag: str):
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._glmf_kernels import GlmfKdaRecurrent, kda_replay_layout
    from b12x.integration.cuteafd._kda_contract import kda_layout

    key = ("recurrent_wrapper", tag, g)
    if key not in _PROGRAMS:
        h, d = g.kda_heads, g.kda_width
        round_beta = kda_layout(g)["round_recurrent_beta"]
        kernel = GlmfKdaRecurrent(
            heads=h, lower_bound=g.gate_lower_bound, qkv_width=3 * d, g_stride=d, b_stride=h,
            round_beta=round_beta,
        )
        prog = compile_program(
            kernel, name=f"test_kimi_kda_recurrent_{tag}",
            operands=(Operand("qkv", torch.bfloat16, f"[rows,{3 * d}]"),
                      Operand("g_raw", torch.bfloat16, f"[rows,{d}]"),
                      Operand("b_raw", torch.bfloat16, f"[rows,{h}]"),
                      Operand("a_log", torch.float32, f"[{h}]", align=4),
                      Operand("dt_bias", torch.float32, f"[{d}]", align=4),
                      Operand("state", torch.float32, f"[slots,{h},128,128]", "inout"),
                      Operand("slots", torch.int32, "[rows]", align=4),
                      Operand("out", torch.bfloat16, f"[rows,{d}]", "out"),
                      Operand("replay", torch.float32, f"[{kda_replay_layout(h, 3 * d)[2] // 4}]", "inout")),
            scalars=(Scalar("spec"), Scalar("rows")),
            key=(tag, g, round_beta),
        )
        _PROGRAMS[key] = prog
    return _PROGRAMS[key]


@pytest.mark.parametrize("geometry_kind", ["kda", "glmf"])
@pytest.mark.parametrize("rows", [64, 65, 128, 256])
def test_chunked_beta_precision_and_oracle(geometry_kind, rows):
    """Verify workspace ``REC.BETA`` precision, recurrent parity, and Torch oracle alignment.

    ``KDAGeometry`` keeps full FP32 ``sigmoid(b)`` in ``_PrepareKernel`` (matching
    ``GlmfKdaRecurrent(round_beta=False)`` and the FP32 Torch oracle), while
    ``GLMFGeometry`` keeps ``bf16(sigmoid(b))`` (matching ``GlmfKdaRecurrent(round_beta=True)``
    and the BF16-beta Torch oracle) and retains its original 6-tuple cache key.
    """
    from b12x.integration.cuteafd import GLM53_FLASH, KDAGeometry
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.sequence._shared.delta_prefill.workspace import WorkspaceRecord as REC

    g = (KDAGeometry(hidden=7168, kda_heads=8) if geometry_kind == "kda"
         else replace(GLM53_FLASH, kda_heads=8))
    expect_round = geometry_kind == "glmf"
    core, prog_chunked = _compile_chunked_wrapper(g, 256, geometry_kind)
    prog_rec = _compile_recurrent_wrapper(g, geometry_kind)
    assert core.round_beta is expect_round
    assert core.prepare.round_beta is expect_round
    if expect_round:
        assert len(core.key()) == 6
    else:
        assert core.key()[-1] == ("round_beta", False)

    h, d = g.kda_heads, g.kda_width
    gen = torch.Generator(device="cuda").manual_seed(5290 + rows)
    qkv = (torch.randn((rows, 3 * d), generator=gen, device="cuda") * 0.5).bfloat16()
    g_raw = (torch.randn((rows, d), generator=gen, device="cuda") * 1.5 - 3.0).bfloat16()
    b_raw = torch.linspace(-3.0, 3.0, rows * h, device="cuda").reshape(rows, h).bfloat16()
    a_log = torch.log(torch.rand((h,), generator=gen, device="cuda") * 4.0 + 0.5).float()
    dt_bias = (torch.randn((d,), generator=gen, device="cuda") * 0.1).float()
    init_state = (torch.randn((1, h, 128, 128), generator=gen, device="cuda") * 0.05).float()

    slots = torch.zeros(rows, dtype=torch.int32, device="cuda")
    out_chunked = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
    state_chunked = init_state.clone()
    scratch = torch.empty(core.nbytes, dtype=torch.uint8, device="cuda")
    prog_chunked.launch(qkv, g_raw, b_raw, a_log, dt_bias, state_chunked, slots, out_chunked,
                        scratch, scalars=(rows,))

    # Token-by-token recurrent decode (rows=1 looped)
    state_rec = init_state.clone()
    replay = torch.zeros(kda_replay_layout(h, 3 * d)[2] // 4, device="cuda")
    slot1 = torch.zeros(1, dtype=torch.int32, device="cuda")
    rec_outs = []
    for t in range(rows):
        o1 = torch.empty((1, d), dtype=torch.bfloat16, device="cuda")
        prog_rec.launch(qkv[t:t + 1], g_raw[t:t + 1], b_raw[t:t + 1], a_log, dt_bias,
                        state_rec, slot1, o1, replay, scalars=(0, 1))
        rec_outs.append(o1)
    torch.cuda.synchronize()
    out_rec = torch.cat(rec_outs, dim=0)

    out_f32, state_f32, beta_f32 = _torch_kda_recurrence_oracle(
        qkv, g_raw, b_raw, a_log, dt_bias, init_state,
        lower_bound=g.gate_lower_bound, round_beta=False,
    )
    out_bf16, state_bf16, beta_bf16 = _torch_kda_recurrence_oracle(
        qkv, g_raw, b_raw, a_log, dt_bias, init_state,
        lower_bound=g.gate_lower_bound, round_beta=True,
    )

    # Check REC.BETA in workspace directly.
    tiles = (rows + 15) // 16
    n_check = min(tiles, core.layout.window_tiles)
    ws = scratch[core.layout.offsets["ws"]:]
    records = ws[:n_check * h * REC.BYTES].view(n_check, h, REC.BYTES)
    ws_beta = records[..., REC.BETA:REC.BETA + 64].contiguous().view(torch.float32)
    ws_beta = ws_beta.permute(0, 2, 1).reshape(-1, h)[:min(rows, n_check * 16)]
    b_slice = slice(0, ws_beta.shape[0])

    err_state_f32 = _rel_l2(state_chunked, state_f32)
    err_state_bf16 = _rel_l2(state_chunked, state_bf16)
    err_out_f32 = _rel_l2(out_chunked, out_f32)
    err_out_bf16 = _rel_l2(out_chunked, out_bf16)

    assert torch.isfinite(out_chunked).all() and torch.count_nonzero(out_chunked) > 0
    assert torch.isfinite(state_chunked).all() and torch.count_nonzero(state_chunked) > 0
    assert _rel_l2(state_chunked, state_rec) < 4e-3
    assert _rel_l2(out_chunked, out_rec) < 5.5e-3

    if expect_round:
        assert torch.equal(ws_beta, beta_bf16[b_slice])
        assert err_state_bf16 < 4e-3 and err_out_bf16 < 5.5e-3
        assert err_state_bf16 < err_state_f32, (
            f"GLMFGeometry should match BF16-beta oracle ({err_state_bf16:.3e}) closer than FP32 ({err_state_f32:.3e})"
        )
    else:
        assert float((ws_beta - beta_f32[b_slice]).abs().max()) < 1e-6
        assert float((ws_beta - beta_bf16[b_slice]).abs().max()) > 1e-3
        assert err_state_f32 < 4e-3 and err_out_f32 < 5.5e-3
        assert err_state_f32 < err_state_bf16, (
            f"KDAGeometry should match FP32-beta oracle ({err_state_f32:.3e}) closer than BF16 ({err_state_bf16:.3e})"
        )


@pytest.mark.parametrize("geometry_kind", ["kimi_h48", "glmf_h64"])
def test_projected_kda_aot_prefill_matches_recurrent_and_oracle(geometry_kind):
    """Full AOT projected KDA prefill (decode=False) vs looped decode=True & Torch oracle.

    Also verifies multi-live-row reuse (rows=65, 128, 256) under frozen kernel
    resolution and CUDA graph capture/replay.
    """
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import GLM53_FLASH, KDAGeometry
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd._kda_contract import kda_layout
    from b12x.integration.cuteafd.kimi_split import compile_projected_kda_core_aot

    g = KDAGeometry(hidden=7168, kda_heads=48) if geometry_kind == "kimi_h48" else GLM53_FLASH
    layout = kda_layout(g)
    expect_round = layout["round_recurrent_beta"]
    h, d = g.kda_heads, g.kda_width

    prefill_prog = compile_projected_kda_core_aot(g, max_rows=256, decode=False)
    decode_prog = compile_projected_kda_core_aot(g, max_rows=64, decode=True)
    scratch_pre = torch.empty(prefill_prog.scratch_bytes(256)["scratch"], dtype=torch.uint8, device="cuda")
    scratch_dec = torch.empty(decode_prog.scratch_bytes(1)["scratch"], dtype=torch.uint8, device="cuda")
    replay_pre = torch.zeros(kda_replay_layout(h, 3 * d, 64)[2] // 4, device="cuda")
    replay_dec = torch.zeros_like(replay_pre)

    with kernel_resolution_guard("test_projected_kda_aot_prefill_matches_recurrent_and_oracle"):
        for rows in (65, 128, 256):
            gen = torch.Generator(device="cuda").manual_seed(52900 + rows)
            q = (torch.randn((rows, d), generator=gen, device="cuda") * 0.5).bfloat16()
            k = (torch.randn((rows, d), generator=gen, device="cuda") * 0.5).bfloat16()
            v = (torch.randn((rows, d), generator=gen, device="cuda") * 0.5).bfloat16()
            decay = (torch.randn((rows, d), generator=gen, device="cuda") * 1.5 - 3.0).bfloat16()
            gate = (torch.randn((rows, d), generator=gen, device="cuda") * 0.5).bfloat16()
            b_raw = torch.linspace(-2.5, 2.5, rows * h, device="cuda").reshape(rows, h).bfloat16()
            conv_w = (torch.randn((3 * d, 4), generator=gen, device="cuda") * 0.3).float()
            a_log = torch.log(torch.rand((h,), generator=gen, device="cuda") * 4.0 + 0.5).float()
            dt_bias = (torch.randn((d,), generator=gen, device="cuda") * 0.1).float()
            o_norm_dtype = getattr(torch, layout["o_norm_dtype"])
            o_norm = (1.0 + torch.randn((128,), generator=gen, device="cuda") * 0.1).to(o_norm_dtype)
            init_conv = (torch.randn((1, 3, 3 * d), generator=gen, device="cuda") * 0.1).bfloat16()
            init_state = (torch.randn((1, h, 128, 128), generator=gen, device="cuda") * 0.05).float()

            slots = torch.zeros(rows, dtype=torch.int32, device="cuda")
            first = torch.zeros(rows, dtype=torch.int32, device="cuda")
            out_pre = torch.empty((rows, d), dtype=torch.bfloat16, device="cuda")
            conv_pre = init_conv.clone()
            state_pre = init_state.clone()
            prefill_prog.launch(q, k, v, decay, gate, b_raw, conv_w, a_log, dt_bias, o_norm,
                                conv_pre, state_pre, slots, first, out_pre, replay_pre, scratch_pre,
                                scalars=(rows, 0))

            # Token-by-token recurrent decode (rows=1 looped)
            conv_dec = init_conv.clone()
            state_dec = init_state.clone()
            slot1 = torch.zeros(1, dtype=torch.int32, device="cuda")
            first1 = torch.zeros(1, dtype=torch.int32, device="cuda")
            dec_outs = []
            for t in range(rows):
                o1 = torch.empty((1, d), dtype=torch.bfloat16, device="cuda")
                decode_prog.launch(q[t:t + 1], k[t:t + 1], v[t:t + 1], decay[t:t + 1], gate[t:t + 1],
                                   b_raw[t:t + 1], conv_w, a_log, dt_bias, o_norm,
                                   conv_dec, state_dec, slot1, first1, o1, replay_dec, scratch_dec,
                                   scalars=(1, 0))
                dec_outs.append(o1)
            torch.cuda.synchronize()
            out_dec = torch.cat(dec_outs, dim=0)

            out_ref, state_ref, conv_ref = _torch_projected_kda_oracle(
                q, k, v, decay, gate, b_raw, conv_w, a_log, dt_bias, o_norm, init_conv, init_state,
                lower_bound=g.gate_lower_bound, norm_eps=g.norm_eps, round_beta=expect_round,
            )
            _, state_alt, _ = _torch_projected_kda_oracle(
                q, k, v, decay, gate, b_raw, conv_w, a_log, dt_bias, o_norm, init_conv, init_state,
                lower_bound=g.gate_lower_bound, norm_eps=g.norm_eps, round_beta=not expect_round,
            )

            assert torch.equal(conv_pre, conv_dec)
            assert torch.equal(conv_pre, conv_ref)
            assert torch.isfinite(out_pre).all() and torch.count_nonzero(out_pre) > 0
            assert torch.isfinite(state_pre).all() and torch.count_nonzero(state_pre) > 0
            # Recurrent decode matches the matching Torch oracle to FP32/BF16 precision.
            assert _rel_l2(state_dec, state_ref) < 2e-4
            assert _rel_l2(out_dec, out_ref) < 2e-3
            # Chunked prefill matches both recurrent decode and the matching Torch oracle,
            # and tracks the geometry's beta precision strictly closer than the opposite policy.
            err_ref = _rel_l2(state_pre, state_ref)
            err_alt = _rel_l2(state_pre, state_alt)
            assert _rel_l2(state_pre, state_dec) < 4e-3
            assert err_ref < 4e-3
            assert err_ref < err_alt, (
                f"{geometry_kind} rows={rows}: state_rel vs expected oracle ({err_ref:.3e}) "
                f"should be lower than opposite beta policy ({err_alt:.3e})"
            )
            assert _rel_l2(out_pre, out_dec) < 6e-3
            assert _rel_l2(out_pre, out_ref) < 6e-3

            if rows == 128:
                # CUDA graph capture and replay produces bit-identical output & state.
                conv_g = init_conv.clone()
                state_g = init_state.clone()
                out_g = torch.empty_like(out_pre)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    prefill_prog.launch(q, k, v, decay, gate, b_raw, conv_w, a_log, dt_bias, o_norm,
                                        conv_g, state_g, slots, first, out_g, replay_pre, scratch_pre,
                                        scalars=(rows, 0))
                conv_g.copy_(init_conv)
                state_g.copy_(init_state)
                out_g.zero_()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_g, out_pre)
                assert torch.equal(state_g, state_pre)
                assert torch.equal(conv_g, conv_pre)
