"""GPU oracle, edge-shape, warm-prefix, 64-bit state-slot, and frozen-callable tests for
Qwen4 MoE chunked tensor-core GDN prefill (``qwen4moe_gdn_m4096`` and
``qwen4moe_gdn_projected_m4096``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ..conftest import require_b12x

SNAPSHOT = Path(os.environ.get(
    "CUTEAFD_QWEN4_MOE_SNAPSHOT",
    "/mnt/sparknest/hf-home/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/"
    "96ea0a8503cae69ab63ba4710bce595e50d2998e",
))


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().flatten(), b.double().flatten()
    return float((af @ bf) / (af.norm() * bf.norm()).clamp_min(1e-30))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(_bits(a), _bits(b))


class _MoeGdnWeights:
    def __init__(self, gen: torch.Generator):
        from b12x.integration.cuteafd._common import QWEN4_MOE as g

        self.g = g
        h, c, v, p, heads = g.hidden, g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width, g.gdn_value_heads
        n = lambda *s, std=1.0: (torch.randn(*s, generator=gen) * std).cuda()  # noqa: E731
        self.w_in = n(p, h, std=h ** -0.5).bfloat16()
        self.w_out = n(h, v, std=v ** -0.5).bfloat16()
        self.conv_w = n(c, 4, std=0.5).float()
        self.a_log = n(heads, std=0.5).float()
        self.dt_bias = n(heads, std=0.5).float()
        self.norm_w = (1.0 + n(128, std=0.1)).bfloat16()
        self.w_ba = self.w_in[c + v:].contiguous()


def _load_real_layer_weights(layer_id: int = 0) -> _MoeGdnWeights | None:
    index_path = SNAPSHOT / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    from safetensors import safe_open
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    wmap = json.loads(index_path.read_text())["weight_map"]
    p = f"model.language_model.layers.{layer_id}.linear_attn."
    if p + "in_proj_qkv.weight" not in wmap:
        return None

    def load(name: str) -> torch.Tensor:
        full = p + name
        with safe_open(str(SNAPSHOT / wmap[full]), framework="pt", device="cpu") as h:
            return h.get_tensor(full).cuda()

    w = object.__new__(_MoeGdnWeights)
    w.g = g
    w.w_in = torch.cat([
        load("in_proj_qkv.weight"), load("in_proj_z.weight"),
        load("in_proj_b.weight"), load("in_proj_a.weight"),
    ], dim=0).bfloat16().contiguous()
    w.w_out = load("out_proj.weight").bfloat16().contiguous()
    w.conv_w = load("conv1d.weight").float().reshape(-1, 4).contiguous()
    w.a_log = load("A_log").float().contiguous()
    w.dt_bias = load("dt_bias").float().contiguous()
    w.norm_w = load("norm.weight").bfloat16().contiguous()
    w.w_ba = w.w_in[g.gdn_conv_width + g.gdn_value_width:].contiguous()
    return w


def _oracle_gdn_step(
    w: _MoeGdnWeights,
    x: torch.Tensor,
    conv_state: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP32/sequential PyTorch oracle for one sequence through Qwen4 MoE GDN.

    Returns ``(out_bf16 [T, H], y_bf16 [T, V], new_conv_state [3, C], new_state [heads, 128, 128])``.
    """
    from b12x.sequence.gdn_prefill.reference import recurrent_gdn

    g = w.g
    rows = x.shape[0]
    c, v, kh, vh = g.gdn_conv_width, g.gdn_value_width, g.gdn_key_heads, g.gdn_value_heads
    proj = (x.float() @ w.w_in.float().T).to(torch.bfloat16)
    qkv_raw = proj[:, :c]
    z = proj[:, c:c + v]
    b_raw = proj[:, c + v:c + v + vh]
    a_raw = proj[:, c + v + vh:]

    # Causal 4-tap conv1d + SiLU with BF16 conv rounding (matching Qwen4GdnConv).
    padded = torch.cat([conv_state, qkv_raw], dim=0).float()  # [3 + T, C]
    conv_acc = torch.zeros((rows, c), dtype=torch.float32, device=x.device)
    for tap in range(4):
        conv_acc = conv_acc + padded[tap:tap + rows] * w.conv_w[:, tap].unsqueeze(0)
    conv_bf16 = conv_acc.to(torch.bfloat16).float()
    qkv = (conv_bf16 * torch.sigmoid(conv_bf16)).to(torch.bfloat16)
    new_conv = padded[-3:].to(torch.bfloat16).contiguous()

    k_width = kh * 128
    q = qkv[:, :k_width].reshape(rows, kh, 128)
    k = qkv[:, k_width:2 * k_width].reshape(rows, kh, 128)
    vv = qkv[:, 2 * k_width:].reshape(rows, vh, 128)
    o, new_state, _ = recurrent_gdn(
        q, k, vv, a_raw, b_raw, w.a_log, w.dt_bias,
        initial_state=state, eps=g.norm_eps, qk_l2norm=True,
    )
    # Gated RMSNorm with sigmoid gate (matching Qwen4GdnGatedNorm).
    of = o.float()
    inv = torch.rsqrt(of.square().mean(dim=-1, keepdim=True) + g.norm_eps)
    normed = (of * inv).to(torch.bfloat16).float()
    weighted = (normed * w.norm_w.float().view(1, 1, 128)).to(torch.bfloat16).float()
    zf = z.reshape(rows, vh, 128).float()
    y = (weighted * torch.sigmoid(zf)).to(torch.bfloat16).reshape(rows, v)
    out = (y.float() @ w.w_out.float().T).to(torch.bfloat16)
    return out, y, new_conv, new_state


def _launch_fused(prog, w: _MoeGdnWeights, x: torch.Tensor, conv: torch.Tensor, state: torch.Tensor,
                  slot: int, scratch: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    g = w.g
    out = torch.full((rows, g.hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
    if scratch is None:
        scratch = torch.full((prog.scratch_bytes(rows)["scratch"],), 0xFF, dtype=torch.uint8, device="cuda")
    slots = torch.full((rows,), slot, dtype=torch.int32, device="cuda")
    first = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    has_replay = [op.name for op in prog.operands].count("replay")
    replay = torch.empty((prog.geometry["replay_bytes"] // 4,), dtype=torch.float32, device="cuda") if has_replay else None
    prog.launch(x, w.w_in, w.conv_w, w.a_log, w.dt_bias, w.norm_w, w.w_out, conv, state, slots, first, out,
                *([replay] * has_replay), scratch, scalars=[rows] + [0] * has_replay)
    return out, scratch


def _launch_projected(prog, w: _MoeGdnWeights, x: torch.Tensor, qkv: torch.Tensor, z: torch.Tensor,
                      conv: torch.Tensor, state: torch.Tensor, slot: int,
                      scratch: torch.Tensor | None = None) -> torch.Tensor:
    rows = x.shape[0]
    g = w.g
    out = torch.full((rows, g.gdn_value_width), float("nan"), dtype=torch.bfloat16, device="cuda")
    if scratch is None:
        scratch = torch.full((prog.scratch_bytes(rows)["scratch"],), 0xFF, dtype=torch.uint8, device="cuda")
    slots = torch.full((rows,), slot, dtype=torch.int32, device="cuda")
    first = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    has_replay = [op.name for op in prog.operands].count("replay")
    replay = torch.empty((prog.geometry["replay_bytes"] // 4,), dtype=torch.float32, device="cuda") if has_replay else None
    prog.launch(x, qkv, z, w.w_ba, w.conv_w, w.a_log, w.dt_bias, w.norm_w, conv, state, slots, first, out,
                *([replay] * has_replay), scratch, scalars=[rows] + [0] * has_replay)
    return out


def _fused_proj_and_y(g, scratch: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    align = lambda n: (n + 1023) // 1024 * 1024  # noqa: E731
    p_bytes = align(rows * g.gdn_in_width * 2)
    c_bytes = align(rows * g.gdn_conv_width * 2)
    v_bytes = align(rows * g.gdn_value_width * 2)
    proj = scratch[:rows * g.gdn_in_width * 2].view(torch.bfloat16).view(rows, g.gdn_in_width)
    y = scratch[p_bytes + c_bytes + v_bytes:][:rows * g.gdn_value_width * 2].view(torch.bfloat16).view(
        rows, g.gdn_value_width)
    return proj, y


@pytest.mark.parametrize("rows", [1, 17, 63, 64, 65, 104, 127, 128, 129, 300, 1024, 1328, 1329, 4095, 4096])
def test_qwen4moe_gdn_chunked_edge_shapes_oracle(rows):
    """Fused and projected Qwen4 MoE GDN m4096 match the sequential FP32 oracle across edge shapes."""
    require_b12x()
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    fused = compile_qwen4moe_core("qwen4moe_gdn_m4096")
    projected = compile_qwen4moe_core("qwen4moe_gdn_projected_m4096")
    assert fused.geometry["chunked_min_rows"] == 64
    assert projected.geometry["chunked_min_rows"] == 64
    assert fused.scratch_bytes(4096) == projected.scratch_bytes(4096)

    gen = torch.Generator().manual_seed(71500 + rows)
    w = _MoeGdnWeights(gen)
    g = w.g
    x = (torch.randn(rows, g.hidden, generator=gen) * 0.5).bfloat16().cuda()
    conv0 = (torch.randn(2, 3, g.gdn_conv_width, generator=gen) * 0.25).bfloat16().cuda()
    state0 = (torch.randn(2, g.gdn_value_heads, 128, 128, generator=gen) * 0.05).float().cuda()

    ref_out, ref_y, ref_conv, ref_state = _oracle_gdn_step(w, x, conv0[1], state0[1])

    conv_f, state_f = conv0.clone(), state0.clone()
    out_f, scratch_f = _launch_fused(fused, w, x, conv_f, state_f, slot=1)
    proj_f, y_f = _fused_proj_and_y(g, scratch_f, rows)

    conv_p, state_p = conv0.clone(), state0.clone()
    c, v = g.gdn_conv_width, g.gdn_value_width
    y_p = _launch_projected(projected, w, x, proj_f[:, :c].contiguous(), proj_f[:, c:c + v].contiguous(),
                            conv_p, state_p, slot=1)
    torch.cuda.synchronize()

    assert torch.isfinite(out_f.float()).all() and out_f.float().abs().max() > 0
    assert torch.isfinite(state_f).all()
    assert _same(y_p, y_f), f"rows={rows}: projected y differs from fused y"
    assert _same(conv_p, conv_f) and _same(state_p, state_f), f"rows={rows}: projected state differs from fused"
    assert _same(conv_f[0], conv0[0]) and _same(state_f[0], state0[0]), "untouched slot mutated"
    expected_conv_shift = torch.cat([conv0[1], proj_f[:, :c]], dim=0)[-3:].contiguous()
    assert _same(conv_f[1], expected_conv_shift), f"rows={rows}: conv_state shift mismatch"
    assert _cosine(conv_f[1], ref_conv) >= 0.99999 and _rel(conv_f[1], ref_conv) <= 2e-3
    assert _cosine(out_f, ref_out) >= 0.9998, f"rows={rows}: out cos={_cosine(out_f, ref_out):.6f}"
    assert _rel(out_f, ref_out) <= 0.02, f"rows={rows}: out rel={_rel(out_f, ref_out):.4e}"
    assert _cosine(state_f[1], ref_state) >= 0.9998, f"rows={rows}: state cos={_cosine(state_f[1], ref_state):.6f}"
    assert _rel(state_f[1], ref_state) <= 0.02, f"rows={rows}: state rel={_rel(state_f[1], ref_state):.4e}"


def _conv_state_program(row_block: int):
    """The Qwen4 MoE conv-state update alone, with one CTA per ``row_block`` rows (0: per row)."""
    from b12x.integration.cuteafd._common import QWEN4_MOE as g, Operand, Scalar, compile_program
    from b12x.integration.cuteafd._glmf_kernels import GlmfKdaConvState

    c, p = g.gdn_conv_width, g.gdn_in_width
    return compile_program(
        GlmfKdaConvState(channels=c, proj_width=p, row_block=row_block), name=f"test_qwen4moe_conv_state_{row_block}",
        operands=(Operand("proj", torch.bfloat16, f"[rows,{p}]"),
                  Operand("conv_state", torch.bfloat16, f"[slots,3,{c}]", "inout", align=2),
                  Operand("slots", torch.int32, "[rows]", align=4), Operand("seq_first", torch.int32, "[rows]", align=4),
                  Operand("replay", torch.bfloat16, f"[rows,{c}]", "out")),
        scalars=(Scalar("spec"), Scalar("rows")), key=(c, p, row_block))


def test_qwen4moe_gdn_conv_state_row_block_by_capacity():
    """Prefill capacities scan 64 rows per CTA; decode capacities (which may record every row) keep one row."""
    require_b12x()
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd.qwen4_gdn import _Gdn, _GdnSpec

    assert _Gdn(g, 4096).conv_state.row_block == 64
    assert _GdnSpec(g, 64).conv_state.row_block == 0
    assert _GdnSpec(g, 128, decode=True).conv_state.row_block == 0


@pytest.mark.parametrize("rows", [1, 3, 64, 65, 4096])
def test_qwen4moe_gdn_conv_state_row_block_exact(rows):
    """Scanning 64 rows per CTA stores the same conv state as one CTA per row: one sequence, and
    sequences that end on, before and after a block edge (one without a slot)."""
    require_b12x()
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    c, p, guard = g.gdn_conv_width, g.gdn_in_width, 4096
    gen = torch.Generator(device="cuda").manual_seed(1120 + rows)
    proj = torch.randn(rows, p, generator=gen, device="cuda").bfloat16()
    state0 = torch.randn(8, 3, c, generator=gen, device="cuda").bfloat16()
    replay = torch.zeros(rows, c, dtype=torch.bfloat16, device="cuda")
    for starts in ([0], sorted({s for s in (0, 1, 3, 63, 64, 66) if s < rows})):
        ends = [*starts[1:], rows]
        sizes = torch.tensor([e - s for s, e in zip(starts, ends)], device="cuda")
        ids = [1 + i for i in range(len(starts))]
        if len(ids) > 2:
            ids[1] = -1
        first = torch.tensor(starts, dtype=torch.int32, device="cuda").repeat_interleave(sizes)
        slots = torch.tensor(ids, dtype=torch.int32, device="cuda").repeat_interleave(sizes)
        expected = state0.clone()
        for slot, s, e in zip(ids, starts, ends):
            if slot >= 0:
                expected[slot] = torch.cat([state0[slot], proj[s:e, :c]])[-3:]
        for row_block in (0, 64):
            store = torch.full((state0.numel() + guard,), 7.0, dtype=torch.bfloat16, device="cuda")
            store[:state0.numel()] = state0.flatten()
            state = store[:state0.numel()].view_as(state0)
            _conv_state_program(row_block).launch(proj, state, slots, first, replay, scalars=(0, rows))
            torch.cuda.synchronize()
            assert _same(state, expected), f"rows={rows} starts={starts} row_block={row_block}"
            assert bool((store[state0.numel():] == 7.0).all()), "write past the conv state"


@pytest.mark.parametrize("units", [(4096, 4096, 104), (4096, 4096, 8), (500, 64, 65, 17)])
def test_qwen4moe_gdn_multi_unit_and_warm_prefix_exact(units):
    """Multi-unit prefills (incl. 8296 = 4096+4096+104 and 8200 = 4096+4096+8) match the oracle,
    and restoring a prefix snapshot into another slot produces byte-identical continuations."""
    require_b12x()
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    fused = compile_qwen4moe_core("qwen4moe_gdn_m4096")
    decode = compile_qwen4moe_core("qwen4moe_gdn_m64")
    gen = torch.Generator().manual_seed(71599 + sum(units))
    w = _MoeGdnWeights(gen)
    g = w.g
    total = sum(units)
    decode_steps = 8
    xs = (torch.randn(total + decode_steps, g.hidden, generator=gen) * 0.5).bfloat16().cuda()

    # Full oracle over total + decode_steps from zero state.
    ref_out, _, ref_conv, ref_state = _oracle_gdn_step(
        w, xs,
        torch.zeros(3, g.gdn_conv_width, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(g.gdn_value_heads, 128, 128, dtype=torch.float32, device="cuda"),
    )

    conv = torch.zeros(2, 3, g.gdn_conv_width, dtype=torch.bfloat16, device="cuda")
    state = torch.zeros(2, g.gdn_value_heads, 128, 128, dtype=torch.float32, device="cuda")
    scratch = torch.empty(fused.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device="cuda")

    outs_a = []
    pos = 0
    for idx, n in enumerate(units):
        o, _ = _launch_fused(fused, w, xs[pos:pos + n].contiguous(), conv, state, slot=0, scratch=scratch)
        outs_a.append(o)
        pos += n
        if idx == 0:
            # Snapshot slot 0 -> slot 1 after the first unit to test exact warm-prefix restore.
            conv[1].copy_(conv[0])
            state[1].copy_(state[0])

    # Replay remaining units into slot 1 from the warm snapshot: must match slot 0 bit-for-bit.
    outs_b = []
    pos = units[0]
    for n in units[1:]:
        o, _ = _launch_fused(fused, w, xs[pos:pos + n].contiguous(), conv, state, slot=1, scratch=scratch)
        outs_b.append(o)
        pos += n

    # Follow both with single-row decode steps through m64.
    dec_a, dec_b = [], []
    for step in range(decode_steps):
        row = xs[total + step:total + step + 1].contiguous()
        oa, _ = _launch_fused(decode, w, row, conv, state, slot=0)
        ob, _ = _launch_fused(decode, w, row, conv, state, slot=1)
        dec_a.append(oa)
        dec_b.append(ob)
    torch.cuda.synchronize()

    for a, b in zip(outs_a[1:], outs_b, strict=True):
        assert _same(a, b), "warm-prefix prefill continuation diverged from original slot"
    assert _same(torch.cat(dec_a), torch.cat(dec_b)), "warm-prefix decode continuation diverged"
    assert _same(conv[0], conv[1]) and _same(state[0], state[1])

    all_out = torch.cat(outs_a + dec_a)
    assert _cosine(all_out, ref_out) >= 0.9998
    assert _cosine(state[0], ref_state) >= 0.9998
    assert _cosine(conv[0], ref_conv) >= 0.99999 and _rel(conv[0], ref_conv) <= 2e-3


def test_qwen4moe_gdn_chunked_frozen_callable_reuse():
    """Multiple live row counts reuse the exact same compiled callables with zero recompiles."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    fused = compile_qwen4moe_core("qwen4moe_gdn_m4096")
    projected = compile_qwen4moe_core("qwen4moe_gdn_projected_m4096")
    gen = torch.Generator().manual_seed(71577)
    w = _MoeGdnWeights(gen)
    g = w.g
    c, v = g.gdn_conv_width, g.gdn_value_width
    scratch = torch.empty(fused.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device="cuda")
    conv = torch.zeros(1, 3, c, dtype=torch.bfloat16, device="cuda")
    state = torch.zeros(1, g.gdn_value_heads, 128, 128, dtype=torch.float32, device="cuda")

    with kernel_resolution_guard("qwen4moe_gdn_chunked_reuse"):
        for rows in (1, 64, 65, 104, 1500, 4096):
            conv.zero_()
            state.zero_()
            x = (torch.randn(rows, g.hidden, generator=gen) * 0.25).bfloat16().cuda()
            out_f, _ = _launch_fused(fused, w, x, conv, state, slot=0, scratch=scratch)
            proj_f, y_f = _fused_proj_and_y(g, scratch, rows)
            y_f = y_f.clone()
            conv_f, state_f = conv.clone(), state.clone()
            conv.zero_()
            state.zero_()
            y_p = _launch_projected(projected, w, x, proj_f[:, :c].contiguous(), proj_f[:, c:c + v].contiguous(),
                                    conv, state, slot=0, scratch=scratch)
            torch.cuda.synchronize()
            assert torch.isfinite(out_f.float()).all()
            assert _same(y_p, y_f) and _same(conv, conv_f) and _same(state, state_f)


def test_qwen4moe_gdn_chunked_high_slot_64bit_addressing():
    """Active state slot past 2^31 bytes (slot >= 1024 at 2 MiB/slot) proves Int64 state offsets."""
    require_b12x()
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    fused = compile_qwen4moe_core("qwen4moe_gdn_m4096")
    gen = torch.Generator().manual_seed(71564)
    w = _MoeGdnWeights(gen)
    g = w.g
    rows = 1500  # multi-window (window_tiles=83 -> 1328 tokens) so both window load and store run
    x = (torch.randn(rows, g.hidden, generator=gen) * 0.5).bfloat16().cuda()

    # Each state slot is 32 * 128 * 128 * 4 = 2 MiB; slot 1050 starts at 2.15 GiB > 2^31 bytes.
    high_slot = 1050
    big_state = torch.empty((high_slot + 1, g.gdn_value_heads, 128, 128), dtype=torch.float32, device="cuda")
    big_conv = torch.empty((high_slot + 1, 3, g.gdn_conv_width), dtype=torch.bfloat16, device="cuda")
    init_state = (torch.randn(g.gdn_value_heads, 128, 128, generator=gen) * 0.05).float().cuda()
    init_conv = (torch.randn(3, g.gdn_conv_width, generator=gen) * 0.25).bfloat16().cuda()
    big_state[high_slot].copy_(init_state)
    big_conv[high_slot].copy_(init_conv)

    small_state = init_state.unsqueeze(0).clone()
    small_conv = init_conv.unsqueeze(0).clone()
    out_small, _ = _launch_fused(fused, w, x, small_conv, small_state, slot=0)
    out_high, _ = _launch_fused(fused, w, x, big_conv, big_state, slot=high_slot)
    torch.cuda.synchronize()

    assert _same(out_high, out_small)
    assert _same(big_state[high_slot], small_state[0])
    assert _same(big_conv[high_slot], small_conv[0])


@pytest.mark.parametrize("layer_id", [0, 36])
def test_qwen4moe_gdn_chunked_real_checkpoint_layer(layer_id):
    """Real Qwen4-35B-A3B checkpoint layer weights (when mounted): 4096-row chunked matches oracle."""
    require_b12x()
    w = _load_real_layer_weights(layer_id)
    if w is None:
        pytest.skip(f"Qwen4-35B-A3B snapshot not mounted at {SNAPSHOT}")
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    fused = compile_qwen4moe_core("qwen4moe_gdn_m4096")
    gen = torch.Generator().manual_seed(7150 + layer_id)
    g = w.g
    rows = 4096
    x = (torch.randn(rows, g.hidden, generator=gen) * 0.5).bfloat16().cuda()
    conv0 = torch.zeros(1, 3, g.gdn_conv_width, dtype=torch.bfloat16, device="cuda")
    state0 = torch.zeros(1, g.gdn_value_heads, 128, 128, dtype=torch.float32, device="cuda")
    ref_out, _, ref_conv, ref_state = _oracle_gdn_step(w, x, conv0[0], state0[0])
    out, _ = _launch_fused(fused, w, x, conv0, state0, slot=0)
    torch.cuda.synchronize()
    assert _cosine(conv0[0], ref_conv) >= 0.99999 and _rel(conv0[0], ref_conv) <= 2e-3
    assert _cosine(out, ref_out) >= 0.9999, f"layer {layer_id}: out cos={_cosine(out, ref_out):.6f}"
    assert _cosine(state0[0], ref_state) >= 0.9999, f"layer {layer_id}: state cos={_cosine(state0[0], ref_state):.6f}"
