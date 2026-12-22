"""Qwen4 MoE compact-core (MC K8/K6 trellis) projection seams (#610).

CPU: the opt-in inventory and the exported ABI on SM120 and SM121.
GPU: every seam against the fused BF16 program it splits. With the projected rows equal to the
fused in-projection's columns, the GDN layer's output rows, conv and recurrent state and replay
record, the attention pack and the gated o_proj input equal the fused programs' bit for bit.
The shared-expert seams (whose fused program folds a split-K gate/up/gate projection) are
checked against an FP64 reference instead.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
COMPACT = ("qwen4moe_gdn_projected_m64", "qwen4moe_gdn_projected_m128", "qwen4moe_gdn_projected_m4096",
           "qwen4moe_attn_pack", "qwen4moe_attn_gate", "qwen4moe_shared_act", "qwen4moe_shared_gate",
           "qwen4moe_mtp_norm")


def test_compact_inventory_is_opt_in():
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core, program_inventory

    base = program_inventory(include_bms=True, include_rht128=True)
    full = program_inventory(include_bms=True, include_rht128=True, include_compact=True)
    assert not set(COMPACT) & set(base)
    assert set(full) - set(base) == set(COMPACT)
    assert {name: full[name][0] for name in COMPACT} == {
        "qwen4moe_gdn_projected_m64": 64, "qwen4moe_gdn_projected_m128": 128,
        "qwen4moe_gdn_projected_m4096": 4096, "qwen4moe_attn_pack": 4096, "qwen4moe_attn_gate": 4096,
        "qwen4moe_shared_act": 4096, "qwen4moe_shared_gate": 4096, "qwen4moe_mtp_norm": 4096}
    with pytest.raises(ValueError, match="live_rows"):
        compile_qwen4moe_core("qwen4moe_gdn_projected_m4096", live_rows=True)


@pytest.mark.parametrize("arch", (120, 121))
def test_compact_abi(tmp_path, arch):
    ops = COMPACT + ("qwen4moe_gdn_m64", "qwen4moe_gdn_m4096")
    subprocess.run([sys.executable, str(ROOT / "scripts/export_qwen4moe_core.py"),
                    "--arch", str(arch), "--output", str(tmp_path),
                    *(arg for name in ops for arg in ("--program", name))], check=True,
                   env={**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT / 'scripts'}", "CUDA_VISIBLE_DEVICES": ""})
    r = {name: json.loads((tmp_path / f"{name}.json").read_text()) for name in ops}
    names = lambda name: [p[0] for p in r[name]["abi"]["pointers"]]  # noqa: E731
    gdn = ["x", "qkv", "z", "w_ba", "conv_w", "a_log", "dt_bias", "norm_w", "conv_state", "state", "slots",
           "seq_first", "out"]
    for cap in (64, 128):
        name = f"qwen4moe_gdn_projected_m{cap}"
        assert names(name) == gdn + ["replay", "scratch"]
        assert r[name]["abi"]["scalars"] == [["rows", "int32"], ["spec", "int32"]]
        assert r[name]["abi"]["pointers"][3] == ["w_ba", "bfloat16", "[64,2048]", "in"]
        assert r[name]["abi"]["pointers"][12] == ["out", "bfloat16", "[rows,4096]", "out"]
        assert r[name]["geometry"]["chunked_min_rows"] is None
    assert names("qwen4moe_gdn_projected_m4096") == gdn + ["scratch"]
    assert r["qwen4moe_gdn_projected_m4096"]["abi"]["scalars"] == [["rows", "int32"]]
    assert r["qwen4moe_gdn_m64"]["geometry"]["chunked_min_rows"] is None
    assert r["qwen4moe_gdn_m4096"]["geometry"]["chunked_min_rows"] == 64
    assert r["qwen4moe_gdn_projected_m4096"]["geometry"]["chunked_min_rows"] == 64
    # The same replay record and scratch as the fused layer it replaces.
    assert r["qwen4moe_gdn_projected_m64"]["geometry"]["replay_bytes"] == r["qwen4moe_gdn_m64"]["geometry"]["replay_bytes"]
    for cap in (64, 4096):
        assert r[f"qwen4moe_gdn_projected_m{cap}"]["scratch_bytes"] == r[f"qwen4moe_gdn_m{cap}"]["scratch_bytes"]
    assert names("qwen4moe_attn_pack") == ["q", "k", "v", "index_qk", "proj"]
    assert r["qwen4moe_attn_pack"]["abi"]["pointers"][4] == ["proj", "bfloat16", "[rows,9856]", "out"]
    assert r["qwen4moe_attn_pack"]["geometry"]["widths"] == [8192, 512, 512, 640]
    assert names("qwen4moe_attn_gate") == ["attn", "gate", "out"]
    assert names("qwen4moe_shared_act") == ["x", "gate", "up", "w_gate", "hidden", "logit", "scratch"]
    assert r["qwen4moe_shared_act"]["scratch_bytes"] == {"scratch": 4096 * 2 * 512 * 2}
    assert names("qwen4moe_shared_gate") == ["logit", "down", "out"]
    assert names("qwen4moe_mtp_norm") == ["hidden", "hidden_rows", "embed", "norm_hidden", "norm_embed",
                                          "normed_hidden", "normed_embed", "inject"]
    assert r["qwen4moe_mtp_norm"]["abi"]["pointers"][5:] == [
        ["normed_hidden", "bfloat16", "[rows,4,2048]", "out"],
        ["normed_embed", "bfloat16", "[rows,2048]", "out"],
        ["inject", "bfloat16", "[rows,4]", "out"],
    ]
    assert not r["qwen4moe_mtp_norm"]["scratch_bytes"]
    for name in COMPACT:
        record = r[name]
        assert record["arch"] == arch and record["name"] == name
        if not name.startswith("qwen4moe_gdn_projected_m4"):
            assert record["abi"]["scalars"][0] == ["rows", "int32"]
        assert record["header"]["argument_count"] == len(record["abi"]["pointers"]) + len(record["abi"]["scalars"]) + 1


# ---------------------------------------------------------------------------
# GPU: bitwise against the fused programs
# ---------------------------------------------------------------------------


def _gpu():
    from ..conftest import require_b12x

    require_b12x()


def _programs(*names, live_rows=False):
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    return [compile_qwen4moe_core(name, live_rows=live_rows) for name in names]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(_bits(a), _bits(b))


class _GdnWeights:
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


def _gdn_fused(prog, w, x, conv, state, slots, first, spec, replay):
    rows = x.shape[0]
    g = w.g
    out = torch.empty(rows, g.hidden, dtype=torch.bfloat16, device="cuda")
    scratch = torch.full((prog.scratch_bytes(rows)["scratch"],), 0xFF, dtype=torch.uint8, device="cuda")
    has_replay = [op.name for op in prog.operands].count("replay")
    prog.launch(x, w.w_in, w.conv_w, w.a_log, w.dt_bias, w.norm_w, w.w_out, conv, state, slots, first, out,
                *([replay] * has_replay), scratch, scalars=[rows] + [spec] * has_replay)
    return scratch


def _gdn_layout(g, rows):
    a = lambda n: (n + 1023) // 1024 * 1024  # noqa: E731
    p_bytes = a(rows * g.gdn_in_width * 2)
    o_off = p_bytes + a(rows * g.gdn_conv_width * 2)
    y_off = o_off + a(rows * g.gdn_value_width * 2)
    return y_off


def _gdn_projected(prog, w, x, qkv, z, conv, state, slots, first, spec, replay, live=None):
    rows = x.shape[0]
    g = w.g
    out = torch.full((rows, g.gdn_value_width), float("nan"), dtype=torch.bfloat16, device="cuda")
    scratch = torch.full((prog.scratch_bytes(rows)["scratch"],), 0xFF, dtype=torch.uint8, device="cuda")
    has_replay = [op.name for op in prog.operands].count("replay")
    prog.launch(x, qkv, z, w.w_ba, w.conv_w, w.a_log, w.dt_bias, w.norm_w, conv, state, slots, first, out,
                *([replay] * has_replay), scratch, *([live] if live is not None else []),
                scalars=[rows] + [spec] * has_replay)
    return out


@pytest.mark.parametrize("cap,spec", [(64, 0), (64, 1), (128, 0), (4096, 0)])
def test_gdn_projected_matches_fused_bitwise(cap, spec):
    _gpu()
    fused, projected = _programs(f"qwen4moe_gdn_m{cap}", f"qwen4moe_gdn_projected_m{cap}")
    gen = torch.Generator().manual_seed(610 + cap)
    w = _GdnWeights(gen)
    g = w.g
    c, v, p = g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width
    # Three sequences in one step (slot 2 starts from zero state, slot -1 neither reads nor keeps).
    rows = {64: 37, 128: 101, 4096: 1500}[cap]
    split = [rows // 3, rows // 3, rows - 2 * (rows // 3)]
    slot_ids = [0, 2, -1] if cap <= 128 else [1, 1, 1]
    slots, first, at = [], [], 0
    for n, s in zip(split, slot_ids):
        slots += [s] * n
        first += [at] * n
        at += n
    if cap > 128:  # a prefill step is one sequence
        slots, first = [1] * rows, [0] * rows
    slots = torch.tensor(slots, dtype=torch.int32, device="cuda")
    first = torch.tensor(first, dtype=torch.int32, device="cuda")
    x = (torch.randn(rows, g.hidden, generator=gen) * 0.5).bfloat16().cuda()
    conv0 = (torch.randn(3, 3, c, generator=gen) * 0.5).bfloat16().cuda()
    state0 = (torch.randn(3, g.gdn_value_heads, 128, 128, generator=gen) * 0.05).float().cuda()
    conv0[2].zero_()
    state0[2].zero_()
    record = fused.geometry.get("replay_bytes") or 4
    conv_a, state_a = conv0.clone(), state0.clone()
    replay_a = torch.full((record // 4,), float("nan"), device="cuda")
    scratch = _gdn_fused(fused, w, x, conv_a, state_a, slots, first, spec, replay_a)
    proj = scratch[:rows * p * 2].view(torch.bfloat16).view(rows, p)
    y = scratch[_gdn_layout(g, rows):][:rows * v * 2].view(torch.bfloat16).view(rows, v)
    conv_b, state_b = conv0.clone(), state0.clone()
    replay_b = torch.full((record // 4,), float("nan"), device="cuda")
    out = _gdn_projected(projected, w, x, proj[:, :c].contiguous(), proj[:, c:c + v].contiguous(),
                         conv_b, state_b, slots, first, spec, replay_b)
    torch.cuda.synchronize()
    assert _same(out, y)
    assert _same(conv_b, conv_a) and _same(state_b, state_a)
    if cap <= 128:
        assert _same(replay_b, replay_a)


def test_gdn_projected_live_rows():
    _gpu()
    (live,) = _programs("qwen4moe_gdn_projected_m64", live_rows=True)
    (exact,) = _programs("qwen4moe_gdn_projected_m64")
    gen = torch.Generator().manual_seed(6101)
    w = _GdnWeights(gen)
    g = w.g
    c, v = g.gdn_conv_width, g.gdn_value_width
    rows, live_n = 16, 9
    x = (torch.randn(rows, g.hidden, generator=gen) * 0.5).bfloat16().cuda()
    qkv = (torch.randn(rows, c, generator=gen) * 0.5).bfloat16().cuda()
    z = (torch.randn(rows, v, generator=gen) * 0.5).bfloat16().cuda()
    slots = torch.arange(rows, dtype=torch.int32, device="cuda")
    first = torch.arange(rows, dtype=torch.int32, device="cuda")
    record = exact.geometry["replay_bytes"]
    pools = lambda: (torch.zeros(rows, 3, c, dtype=torch.bfloat16, device="cuda"),  # noqa: E731
                     torch.zeros(rows, g.gdn_value_heads, 128, 128, device="cuda"))
    conv_a, state_a = pools()
    want = _gdn_projected(exact, w, x[:live_n].contiguous(), qkv[:live_n].contiguous(), z[:live_n].contiguous(),
                          conv_a, state_a, slots[:live_n].contiguous(), first[:live_n].contiguous(), 0,
                          torch.empty(record // 4, device="cuda"))
    conv_b, state_b = pools()
    got = _gdn_projected(live, w, x, qkv, z, conv_b, state_b, slots, first, 0,
                         torch.empty(record // 4, device="cuda"),
                         live=torch.tensor([live_n], dtype=torch.int32, device="cuda"))
    torch.cuda.synchronize()
    assert _same(got[:live_n], want)
    assert torch.isnan(got[live_n:].float()).all()
    assert _same(conv_b, conv_a) and _same(state_b, state_a)


@pytest.mark.parametrize("rows", [1, 7, 64, 300])
def test_attn_pack_and_gate_match_fused_bitwise(rows):
    _gpu()
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    cap = 64 if rows <= 64 else 4096
    projection, attn_o, pack, gate = _programs(f"qwen4moe_attn_projection_m{cap}", f"qwen4moe_attn_o_m{cap}",
                                               "qwen4moe_attn_pack", "qwen4moe_attn_gate")
    gen = torch.Generator().manual_seed(620 + rows)
    h, width = g.hidden, g.attn_in_width
    x = (torch.randn(rows, h, generator=gen) * 0.5).bfloat16().cuda()
    w_in = (torch.randn(width, h, generator=gen) * h ** -0.5).bfloat16().cuda()
    scratch = torch.full((projection.scratch_bytes(rows)["scratch"],), 0xFF, dtype=torch.uint8, device="cuda")
    projection.launch(x, w_in, scratch, scalars=[rows])
    proj = scratch[:rows * width * 2].view(torch.bfloat16).view(rows, width)
    cuts = [0, 8192, 8704, 9216, 9856]
    parts = [proj[:, a:b].contiguous() for a, b in zip(cuts, cuts[1:])]
    packed = torch.full((rows, width), float("nan"), dtype=torch.bfloat16, device="cuda")
    pack.launch(*parts, packed, scalars=[rows])
    q = g.heads * g.head_dim
    attn = (torch.randn(rows, q, generator=gen)).bfloat16().cuda()
    gate_rows = (torch.randn(rows, q, generator=gen) * 2).bfloat16().cuda()
    w_o = (torch.randn(h, q, generator=gen) * q ** -0.5).bfloat16().cuda()
    out = torch.empty(rows, h, dtype=torch.bfloat16, device="cuda")
    o_scratch = torch.full((attn_o.scratch_bytes(rows)["scratch"],), 0xFF, dtype=torch.uint8, device="cuda")
    attn_o.launch(attn, gate_rows, w_o, out, o_scratch, scalars=[rows])
    gated = torch.full((rows, q), float("nan"), dtype=torch.bfloat16, device="cuda")
    gate.launch(attn, gate_rows, gated, scalars=[rows])
    torch.cuda.synchronize()
    assert _same(packed, proj)
    assert _same(gated, o_scratch[:rows * q * 2].view(torch.bfloat16).view(rows, q))


def _ulps(a: torch.Tensor, b: torch.Tensor) -> int:
    ia, ib = _bits(a).int(), _bits(b).int()
    ia = torch.where(ia < 0, -32768 - ia, ia)
    ib = torch.where(ib < 0, -32768 - ib, ib)
    return int((ia - ib).abs().max())


@pytest.mark.parametrize("rows", [1, 5, 64, 1000])
def test_shared_seams_against_reference(rows):
    _gpu()
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    act, scale = _programs("qwen4moe_shared_act", "qwen4moe_shared_gate")
    gen = torch.Generator().manual_seed(630 + rows)
    h, i = g.hidden, g.shared_inter
    x = (torch.randn(rows, h, generator=gen) * 0.5).bfloat16().cuda()
    gate = (torch.randn(rows, i, generator=gen) * 2).bfloat16().cuda()
    up = (torch.randn(rows, i, generator=gen)).bfloat16().cuda()
    w_gate = (torch.randn(1, h, generator=gen) * h ** -0.5).bfloat16().cuda()
    hidden = torch.full((rows, i), float("nan"), dtype=torch.bfloat16, device="cuda")
    logit = torch.full((rows,), float("nan"), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty(act.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    act.launch(x, gate, up, w_gate, hidden, logit, scratch, scalars=[rows])
    down = (torch.randn(rows, h, generator=gen)).bfloat16().cuda()
    out = torch.full((rows, h), float("nan"), dtype=torch.bfloat16, device="cuda")
    scale.launch(logit, down, out, scalars=[rows])
    torch.cuda.synchronize()
    silu = torch.nn.functional.silu(gate.double()).bfloat16()
    want_hidden = (silu.double() * up.double()).bfloat16()
    want_logit = (x.double() @ w_gate.double().T)[:, 0]
    want_out = (torch.sigmoid(logit.double()).bfloat16().double()[:, None] * down.double()).bfloat16()
    assert _ulps(hidden, want_hidden) <= 1
    assert (logit.double() - want_logit).abs().max() <= want_logit.abs().max() * 2 ** -8 + 1e-6
    assert _ulps(out, want_out) <= 1
    # Row-count invariance: a row's results do not depend on how many rows ride along.
    if rows > 1:
        one_h = torch.empty(1, i, dtype=torch.bfloat16, device="cuda")
        one_l = torch.empty(1, dtype=torch.bfloat16, device="cuda")
        act.launch(x[-1:].contiguous(), gate[-1:].contiguous(), up[-1:].contiguous(), w_gate, one_h, one_l,
                   scratch, scalars=[1])
        torch.cuda.synchronize()
        assert _same(one_h, hidden[-1:]) and _same(one_l, logit[-1:])


@pytest.mark.parametrize("rows", [1, 5, 16, 64])
def test_joined_shared_act_matches_the_packing_one(rows):
    _gpu()
    from b12x.integration.cuteafd import qwen4moe_split as split
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    act, joined = split.compile_qwen4moe_shared_act_aot(), split.compile_qwen4moe_shared_act_joined_aot()
    gen = torch.Generator(device="cuda").manual_seed(1119 + rows)
    h, i = g.hidden, g.shared_inter
    rand = lambda *shape: torch.randn(shape, device="cuda", generator=gen).bfloat16()
    x, gate_up, w_gate = rand(rows, h), rand(rows, 2 * i), rand(1, h)
    outs = [(torch.zeros((rows, i), dtype=torch.bfloat16, device="cuda"),
             torch.zeros(rows, dtype=torch.bfloat16, device="cuda")) for _ in range(2)]
    scratch = torch.empty(act.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    act.launch(x, gate_up[:, :i].contiguous(), gate_up[:, i:].contiguous(), w_gate, *outs[0], scratch, scalars=[rows])
    joined.launch(x, gate_up, w_gate, *outs[1], scalars=[rows])
    torch.cuda.synchronize()
    assert _same(outs[0][0], outs[1][0]) and _same(outs[0][1], outs[1][1])


def test_live_twins_replay_in_a_captured_graph():
    """One captured graph of the live twins replays at any live row count, bitwise the exact-row
    launches, padding rows untouched (frozen graph, row count in device memory)."""
    _gpu()
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    names = ("qwen4moe_attn_pack", "qwen4moe_attn_gate", "qwen4moe_shared_act", "qwen4moe_shared_gate")
    exact = _programs(*names)
    live = _programs(*names, live_rows=True)
    gen = torch.Generator().manual_seed(640)
    cap, h, i, q = 64, g.hidden, g.shared_inter, g.heads * g.head_dim
    r = lambda *s: (torch.randn(*s, generator=gen) * 0.5).bfloat16().cuda()  # noqa: E731
    parts = [r(cap, w) for w in (8192, 512, 512, 640)]
    attn, gate_rows, x, gate, up, w_gate, down = r(cap, q), r(cap, q), r(cap, h), r(cap, i), r(cap, i), r(1, h), r(cap, h)
    scratch = torch.empty(exact[2].scratch_bytes(cap)["scratch"], dtype=torch.uint8, device="cuda")

    def outputs():
        return [torch.full(s, float("nan"), dtype=torch.bfloat16, device="cuda")
                for s in ((cap, g.attn_in_width), (cap, q), (cap, i), (cap,), (cap, h))]

    def launch(programs, outs, rows, tail=()):
        proj, gated, hidden, logit, out = outs
        programs[0].launch(*parts, proj, *tail, scalars=[rows])
        programs[1].launch(attn, gate_rows, gated, *tail, scalars=[rows])
        programs[2].launch(x, gate, up, w_gate, hidden, logit, scratch, *tail, scalars=[rows])
        programs[3].launch(logit, down, out, *tail, scalars=[rows])

    live_rows = torch.tensor([cap], dtype=torch.int32, device="cuda")
    captured = outputs()
    launch(live, captured, cap, (live_rows,))  # warm (loads modules outside the capture)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(live, captured, cap, (live_rows,))
    for n in (1, 5, 33, 64):
        want = outputs()
        launch(exact, want, n)
        for t in captured:
            t.fill_(float("nan"))
        live_rows.fill_(n)
        graph.replay()
        torch.cuda.synchronize()
        for got, ref in zip(captured, want):
            assert _same(got[:n], ref[:n])
            assert torch.isnan(got[n:].float()).all()


def test_mtp_norm_matches_feedback_inputs_and_masks_tail():
    _gpu()
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    fused, split = _programs("qwen4moe_mtp_feedback", "qwen4moe_mtp_norm")
    masked, = _programs("qwen4moe_mtp_norm", live_rows=True)
    gen = torch.Generator().manual_seed(1080)

    def rand(*shape):
        return (torch.randn(*shape, generator=gen) * 0.1).bfloat16().cuda()

    n, h, cap = g.hc_count, g.hidden, 16
    source, embed = rand(cap + 2, n, h), rand(cap, h)
    wh, we, fc_h, fc_e = rand(n * h), rand(h), rand(h, h), rand(h, h)
    indices = torch.arange(cap + 1, 1, -1, device="cuda", dtype=torch.int32)
    for live in (1, 5, cap):
        scratch = torch.empty(fused.scratch_bytes(live)["scratch"], dtype=torch.uint8, device="cuda")
        inj = torch.empty((live, n), dtype=torch.bfloat16, device="cuda")
        fused.launch(source, indices[:live], embed[:live], wh, we, fc_h, fc_e,
                     torch.empty_like(source[:live]), torch.empty_like(embed[:live]), inj, scratch, scalars=(live,))
        # Qwen4MtpNorm writes these two aligned BF16 planes into the fused program's scratch.
        hidden_plane, embed_plane = scratch.view(torch.bfloat16).split([live * n * h, live * h])
        for program, rows in ((split, live), (masked, cap)):
            pick = indices[:rows].clone()
            pick[live:].fill_(999_999)
            outputs = [torch.full((rows, *shape), float("nan"), dtype=torch.bfloat16, device="cuda")
                       for shape in ((n, h), (h,), (n,))]
            extra = [torch.tensor([live], dtype=torch.int32, device="cuda")] if program is masked else []
            program.launch(source, pick, embed[:rows], wh, we, *outputs, *extra, scalars=(rows,))
            for out, expected in zip(outputs, (hidden_plane, embed_plane, inj)):
                assert _same(out[:live].flatten(), expected.flatten())
                assert torch.isnan(out[live:]).all()
