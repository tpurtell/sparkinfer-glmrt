"""GLM-5.4 MXFP8 routed experts (``glm_mxfp8``: unclamped SwiGLU, route weight after ``down_proj``).

The oracle is Torch code written from the reference's order of operations (transformers ``glm_loop`` MLP on MXFP8
weights, activations quantised per row and 32 values)::

    gate, up = bf16(x . w1), bf16(x . w3);  act = mxfp8(bf16(bf16(silu(gate)) * up))
    out = bf16(sum_k weight_k * (act . w2))

Two comparisons. *Exact*: small integers as inputs and weights, so that every sum is exact in FP32 in any order; the
kernel must then give the oracle's bits. *Random*: ordinary data on every rank count, bounded by cosine, because the
order of the FP32 sums shows. The CPU tests hold the oracle against a plain per-route loop and show that the
comparisons reject wrong arithmetic."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

COS, ROW_COS = 0.9999, 0.999
NAMES = ("x", "ids", "weights", "w1", "s1", "w3", "s3", "w2", "s2", "out", "scratch")
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)),
    reason="requires an SM120 or SM121 GPU")


# ------------------------------------------------------------------------------------------------ oracle
def mxfp8(x, group=32):
    """``(E4M3 values, UE8M0 bytes, exact product)``: scale 2^ceil(log2(amax / 448)), zero groups stay zero."""
    blocks = x.double().reshape(-1, group)
    amax = blocks.abs().amax(-1, keepdim=True)
    power = torch.ceil(torch.log2(torch.where(amax == 0, 448.0, amax) / 448)).clamp(-127, 127)
    q = torch.where(amax == 0, 0.0, blocks / torch.exp2(power)).float().to(torch.float8_e4m3fn)
    byte = torch.where(amax == 0, 0, power.int() + 127).to(torch.uint8)
    return (q.reshape(x.shape), byte.reshape(*x.shape[:-1], x.shape[-1] // group),
            (q.double() * torch.exp2(power)).reshape(x.shape))


def dequant(w, s):
    scale = torch.exp2(s[..., :w.shape[-1] // 32].double() - 127)
    return w.float().double() * scale.repeat_interleave(32, -1)


def silu_product(gate, up):
    return ((gate / (1 + torch.exp(-gate))).bfloat16().float() * up).bfloat16()


def situ_product(gate, up):
    return (4 * torch.tanh(gate / 4) * gate.sigmoid() * 25 * torch.tanh(up / 25)).bfloat16()


def reference(x, ids, route_weights, w, *, act=silu_product, early_weight=False, group=32):
    """``(rows, safe)``: BF16 output, and where its FP32 sums are exact in every order. The keywords plant mistakes."""
    w1, s1, w3, s3, w2, s2 = w
    total = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    size, least = torch.zeros_like(total), torch.full_like(total, float("inf"))
    for e in ids.unique().tolist():
        if not 0 <= e < len(w1):
            continue
        rows, slots = torch.where(ids == e)
        gate, up = ((x[rows] @ dequant(m[e], s[e]).T).float().bfloat16().float() for m, s in ((w1, s1), (w3, s3)))
        a, gamma = act(gate, up), route_weights[rows, slots].double()[:, None]
        if early_weight:
            a, gamma = (a.float() * gamma.float()).bfloat16(), torch.ones_like(gamma)
        a, down = mxfp8(a, group)[2], dequant(w2[e], s2[e])
        total.index_add_(0, rows, (a @ down.T) * gamma)
        size.index_add_(0, rows, (a.abs() @ down.abs().T) * gamma.abs())
        smallest = (torch.where(a == 0, float("inf"), a.abs()).amin(1, keepdim=True)
                    * torch.where(down == 0, float("inf"), down.abs()).amin()) * gamma.abs()
        least.index_reduce_(0, rows, smallest.expand(-1, x.shape[1]), "amin")
    # A product of two E4M3 values has eight significant bits, so 16 bits are left between the total and the least term.
    return total.float().bfloat16(), size < least * 65536


def closeness(got, want):
    a, b = got.double(), want.double()
    return (float((a * b).sum() / (a.norm() * b.norm())),
            float(torch.nn.functional.cosine_similarity(a, b, dim=1).min()))


def passes(got, want):
    total, worst = closeness(got, want)
    return bool(torch.isfinite(got).all()) and total >= COS and worst >= ROW_COS


def bits(t):
    return t.contiguous().view(torch.int16)


# ------------------------------------------------------------------------------------------------ inputs
def make_weights(hidden, width, experts, *, exact, real=None, device="cuda", seed=1203):
    """``(w1, s1, w3, s3, w2, s2)``; columns past ``real`` of the intermediate width are zero, as a padded rank has."""
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for slot, (n, k) in enumerate(((width, hidden), (width, hidden), (hidden, width))):
        codes = torch.empty((experts, n, k), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.zeros((experts, n, -(-k // 128) * 4), dtype=torch.uint8, device=device)
        for e in range(experts):
            if not exact:
                q, s, _ = mxfp8(torch.randn((n, k), generator=gen, device=device) * 0.02)
            else:
                q = torch.randint(-8, 9, (n, k), generator=gen, device=device).float()
                s = torch.randint(117, 120, (n, k // 32), generator=gen, device=device).to(torch.uint8)
                if slot == 2:  # three terms per output keep the second sum exact too
                    keep = torch.rand((n, k), generator=gen, device=device).topk(3, 1).indices
                    q = torch.zeros_like(q).scatter_(1, keep, torch.gather(q, 1, keep))
            if real is not None:
                q = q.float()
                q[(slice(real, None),) if slot < 2 else (slice(None), slice(real, None))] = 0
            codes[e], scales[e, :, :k // 32] = q.to(torch.float8_e4m3fn), s
        out += [codes, scales]
    return tuple(out)


def make_inputs(hidden, experts, top_k, rows, *, exact, hot=0, device="cuda", seed=7):
    """``(wire rows, their exact values, ids, route weights)``."""
    gen = torch.Generator(device=device).manual_seed(seed)
    if exact:
        q = torch.randint(-4, 5, (rows, hidden), generator=gen, device=device).float().to(torch.float8_e4m3fn)
        s = torch.randint(125, 128, (rows, hidden // 32), generator=gen, device=device).to(torch.uint8)
        value = dequant(q, s)
    else:
        q, s, value = mxfp8(torch.randn((rows, hidden), generator=gen, device=device))
    scores = torch.rand((rows, experts), generator=gen, device=device)
    scores[:, :hot] += 2
    ids = scores.topk(top_k, -1).indices.int().contiguous()
    if exact:
        weights = torch.exp2(-torch.randint(0, 2, ids.shape, generator=gen, device=device).float())
    else:
        weights = torch.rand(ids.shape, generator=gen, device=device) ** 3 * 2.5
    return torch.cat([q.view(torch.uint8), s], 1).contiguous(), value, ids, weights


# ------------------------------------------------------------------------------------------------ CPU
def _small(exact, rows=48):
    w = make_weights(256, 128, 8, exact=exact, device="cpu")
    return w, make_inputs(256, 8, 4, rows, exact=exact, device="cpu")


@pytest.mark.parametrize("exact", [False, True])
def test_oracle_equals_a_loop_over_routes(exact):
    w, (_, x, ids, gamma) = _small(exact, rows=9)
    want, safe = reference(x, ids, gamma, w)
    for r in range(len(x)):
        total = torch.zeros(256, dtype=torch.float64)
        for e, weight in zip(ids[r].tolist(), gamma[r].tolist()):
            gate = (dequant(w[0][e], w[1][e]) @ x[r]).float().bfloat16()
            up = (dequant(w[2][e], w[3][e]) @ x[r]).float().bfloat16()
            act = torch.nn.functional.silu(gate) * up  # BF16 after each operation
            total += weight * (dequant(w[4][e], w[5][e]) @ mxfp8(act[None])[2][0])
        if exact:
            assert torch.equal(bits(total.float().bfloat16())[safe[r]], bits(want[r])[safe[r]])
        assert passes(total.bfloat16()[None], want[r:r + 1])
    if exact:
        assert float(safe.float().mean()) > 0.9


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("mistake", ["weight-before-down", "situ", "group-128", "gate-and-up-swapped", "scale-off-by-one"])
def test_comparison_rejects_wrong_arithmetic(mistake, exact):
    w, (_, x, ids, gamma) = _small(exact)
    want, safe = reference(x, ids, gamma, w)
    options, wrong = {}, w
    if mistake == "weight-before-down":
        options = dict(early_weight=True)
        gamma = gamma * 1.37  # a power of two would commute with the quantisation
        want, safe = reference(x, ids, gamma, w)
    elif mistake == "situ":
        options = dict(act=situ_product)
    elif mistake == "group-128":
        options = dict(group=128)
    elif mistake == "gate-and-up-swapped":
        wrong = (*w[2:4], *w[:2], *w[4:])
    else:
        scales = w[5].clone()
        scales[:, :, 0] += 1
        wrong = (*w[:5], scales)
    got = reference(x, ids, gamma, wrong, **options)[0]
    if exact:
        assert int((bits(got) != bits(want))[safe].sum()) > 0
    elif mistake not in ("weight-before-down", "group-128"):  # rounding only: that needs the exact comparison
        assert not passes(got, want)


def test_geometry_and_refusals():
    from dataclasses import replace

    from b12x.integration.cuteafd.fp8_moe import (
        GEOMETRIES, _resolve, auto_large_rows, fp8_moe_scratch_bytes, fp8_moe_segment_scratch_bytes)

    g = GEOMETRIES["glm_mxfp8"]
    assert (g.hidden, g.experts, g.top_k, g.intermediate, g.weights) == (6144, 256, 8, 2048, "mxfp8")
    assert g.activation == "silu_bf16_product" and g.swiglu_limit == 0 and not g.gamma_before_fc2
    assert [g.with_tp(n).slice for n in range(1, 9)] == [2048, 1024, 768, 512, 384, 384, 384, 256]
    assert _resolve("auto", 1, True, "mxfp8", "auto") == "stream" and auto_large_rows(True, "mxfp8") == 0
    with pytest.raises(ValueError):
        _resolve("auto", 1, False, "mxfp8", "auto")  # BF16 input rows
    for bad in (dict(swiglu_limit=10.0), dict(activation="silu_fp32_once"), dict(activation="silu_post_clamp_fp32_product")):
        with pytest.raises(ValueError):
            replace(g, **bad)
    inkling = GEOMETRIES["inkling2_mxfp8"]
    assert inkling.gamma_before_fc2
    for shape in (g.with_tp(6), inkling.with_tp(6)):
        for rows in (1, 777, 8192):
            assert (fp8_moe_segment_scratch_bytes(shape, rows, 8192)
                    == fp8_moe_scratch_bytes(shape, "stream", rows, True, max_rows=8192))
    # The route-weight plane is the only difference between the two activations.
    like = replace(inkling, activation="silu_bf16_product")
    assert (fp8_moe_scratch_bytes(inkling, "stream", 1000, True) - fp8_moe_scratch_bytes(like, "stream", 1000, True)
            == -(-1000 * inkling.top_k * 4 // 1024) * 1024)


# ------------------------------------------------------------------------------------------------ GPU
_KEPT: dict = {}


def _geometry(tp):
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES

    return GEOMETRIES["glm_mxfp8"].with_tp(tp)


def _weights(tp, exact):
    """One set of weights stays in memory (10 GB for the whole width)."""
    key = ("weights", tp, exact)
    if key not in _KEPT:
        for old in [k for k in _KEPT if k[0] == "weights"]:
            del _KEPT[old]
        torch.cuda.empty_cache()
        g = _geometry(tp)
        _KEPT[key] = make_weights(g.hidden, g.slice, g.experts, exact=exact, real=min(-(-64 // tp) * 32, g.slice))
    return _KEPT[key]


def _program(tp, cap, **options):
    from b12x.integration.cuteafd.fp8_moe import compile_fp8_moe_aot

    key = ("program", tp, cap, *sorted(options))
    if key not in _KEPT:
        _KEPT[key] = compile_fp8_moe_aot(_geometry(tp), max_rows=cap, **options)
    return _KEPT[key]


def _scratch(tp, rows, cap):
    from b12x.integration.cuteafd.fp8_moe import fp8_moe_scratch_bytes

    return torch.empty(fp8_moe_scratch_bytes(_geometry(tp), "stream", rows, True, max_rows=cap), dtype=torch.uint8,
                       device="cuda")


def _launch(tp, cap, wire, ids, gamma, w, *, fill=0xA5, scratch=None):
    """One run over dirty scratch; the output rows behind the live ones must keep their value."""
    rows = len(wire)
    out = torch.full((rows + 3, wire.shape[1] * 32 // 33), 7.25, dtype=torch.bfloat16, device="cuda")
    scratch = _scratch(tp, rows, cap) if scratch is None else scratch
    scratch.fill_(fill)
    _program(tp, cap).launch(wire, ids, gamma, *w, out, scratch, scalars=(rows,))
    torch.cuda.synchronize()
    assert bool((out[rows:] == 7.25).all()), "wrote behind its rows"
    return out[:rows]


@needs_gpu
@pytest.mark.parametrize("tp,cap,rows,hot", [
    (1, 16, 16, 0), (1, 4096, 300, 8), (2, 80, 77, 0), (3, 256, 256, 0), (4, 1024, 1000, 0), (6, 128, 128, 8),
    (8, 1, 1, 0), (8, 4096, 600, 0)])
def test_bits_of_the_oracle_where_sums_are_exact(tp, cap, rows, hot):
    g = _geometry(tp)
    w = _weights(tp, True)
    wire, x, ids, gamma = make_inputs(g.hidden, g.experts, g.top_k, rows, exact=True, hot=hot, seed=tp)
    want, safe = reference(x, ids, gamma, w)
    got = _launch(tp, cap, wire, ids, gamma, w)
    bad = (bits(got) != bits(want)) & safe
    print(f"tp{tp} cap {cap} rows {rows}: {float(safe.float().mean()):.4f} of the outputs are exact, {int(bad.sum())} differ")
    assert float(safe.float().mean()) > 0.8 and int(bad.sum()) == 0


@needs_gpu
@pytest.mark.parametrize("tp,cap,rows,hot", [
    (1, 1, 1, 0), (1, 80, 80, 0), (1, 4096, 2752, 8), (2, 256, 256, 0), (2, 4096, 4096, 0), (3, 128, 100, 0),
    (4, 4096, 2752, 0), (5, 16, 16, 0), (6, 4096, 4096, 8), (7, 80, 41, 0), (8, 1024, 1024, 0)])
def test_random_data_against_the_oracle(tp, cap, rows, hot):
    g = _geometry(tp)
    w = _weights(tp, False)
    wire, x, ids, gamma = make_inputs(g.hidden, g.experts, g.top_k, rows, exact=False, hot=hot, seed=tp)
    got, want = _launch(tp, cap, wire, ids, gamma, w), reference(x, ids, gamma, w)[0]
    print(f"tp{tp} cap {cap} rows {rows}: cosine {closeness(got, want)}")
    assert passes(got, want)


@needs_gpu
@pytest.mark.parametrize("tp", [1, 6])
def test_a_row_has_the_same_bits_in_every_batch(tp):
    """Every row count from 1 to 128, counts around the 128-row chunks, every capacity, rows alone and in another
    order, with other scratch contents, and from a captured graph."""
    g = _geometry(tp)
    w = _weights(tp, False)
    wire, _, ids, gamma = make_inputs(g.hidden, g.experts, g.top_k, 4096, exact=False)
    want = _launch(tp, 4096, wire, ids, gamma, w).clone()

    def same(cap, index, fill=0xA5):
        got = _launch(tp, cap, wire[index], ids[index], gamma[index], w, fill=fill)
        assert torch.equal(bits(got), bits(want[index])), (cap, len(got))

    for rows in range(1, 129):
        same(128, slice(0, rows), fill=rows)
    for cap in (1, 16, 80, 256, 1024, 4096):
        for rows in {1, min(cap, 15), cap - 1 or 1, cap}:
            same(cap, slice(0, rows))
    for rows in (129, 255, 257, 2048, 2752):
        same(4096, slice(0, rows))
    for r in (3, 127, 128, 4095):
        same(1, slice(r, r + 1))
    same(4096, torch.randperm(4096, generator=torch.Generator().manual_seed(3)).cuda())
    out, scratch = torch.empty((80, g.hidden), dtype=torch.bfloat16, device="cuda"), _scratch(tp, 80, 80)
    graph = torch.cuda.CUDAGraph()
    program = _program(tp, 80)
    with torch.cuda.graph(graph):
        program.launch(wire[:80], ids[:80], gamma[:80], *w, out, scratch, scalars=(80,))
    for fill in (0, 0xFF):
        out.zero_(), scratch.fill_(fill)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), bits(want[:80]))


@needs_gpu
def test_routes_outside_the_expert_range_are_skipped():
    tp = 8
    g, w = _geometry(tp), _weights(tp, False)
    wire, x, ids, gamma = make_inputs(g.hidden, g.experts, g.top_k, 200, exact=False)
    ids[::3, 2], ids[1::5, 7] = -1, g.experts
    got = _launch(tp, 256, wire, ids, gamma, w)
    assert passes(got, reference(x, ids, gamma, w)[0])
    ids[:4] = -1
    assert not _launch(tp, 256, wire, ids, gamma, w)[:4].any()


@needs_gpu
def test_row_addresses_give_the_bits_of_consecutive_rows():
    """The merged-wave form: two units with their rows in separate, shuffled places."""
    tp, rows = 6, 5000
    g, w = _geometry(tp), _weights(tp, False)
    wire, _, ids, gamma = make_inputs(g.hidden, g.experts, g.top_k, rows, exact=False)
    want = torch.cat([_launch(tp, 4096, *(t[a:b] for t in (wire, ids, gamma)), w) for a, b in ((0, 4096), (4096, rows))])
    place = torch.randperm(rows, generator=torch.Generator().manual_seed(5)).cuda()
    held, out = torch.empty_like(wire), torch.full((rows + 1, g.hidden), 7.25, dtype=torch.bfloat16, device="cuda")
    held[place] = wire
    x_at = held.data_ptr() + place * wire.shape[1]
    out_at = out.data_ptr() + place * g.hidden * 2
    program = _program(tp, 8192, route="stream", row_addresses=True)
    program.launch(x_at, ids, gamma, *w, out_at, _scratch(tp, rows, 8192).fill_(0xA5), scalars=(rows,))
    torch.cuda.synchronize()
    assert torch.equal(bits(out[place]), bits(want)) and bool((out[rows] == 7.25).all())


# ------------------------------------------------------------------------------------------------ guard pages
def _guarded_case(cap, short):
    """Every buffer ends at an unmapped page. ``short`` names one that lacks its last 16 bytes."""
    from tests.moe.test_fitq2_slots_fq5p5 import _guarded

    tp = 8
    g, w = _geometry(tp), _weights(tp, False)
    wire, _, ids, gamma = make_inputs(g.hidden, g.experts, g.top_k, cap, exact=False)
    want = _launch(tp, cap, wire, ids, gamma, w).clone()
    held = [_guarded(t, 16 if name == short else 0) for name, t in zip(NAMES[3:9], w)]
    print("guarded launch", flush=True)
    for rows in ((cap,) if short else (cap, cap - 1, 129, 17, 1)):
        ends = {name: _guarded(t, 16 if name == short else 0) for name, t in dict(
            x=wire[:rows], ids=ids[:rows], weights=gamma[:rows], out=torch.empty_like(want[:rows]),
            scratch=_scratch(tp, rows, cap)).items()}
        _program(tp, cap).launch(ends["x"], ends["ids"], ends["weights"], *held, ends["out"], ends["scratch"],
                                 scalars=(rows,))
        torch.cuda.synchronize()
        assert torch.equal(bits(ends["out"]), bits(want[:rows])), rows


def _run_guarded(cap, short=""):
    return subprocess.run([sys.executable, "-m", __name__, str(cap), short], capture_output=True, text=True,
                          timeout=1800, cwd=Path(__file__).resolve().parents[2])


@needs_gpu
@pytest.mark.parametrize("cap", [256, 4096])
def test_nothing_behind_any_buffer_is_touched(cap):
    done = _run_guarded(cap)
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@needs_gpu
@pytest.mark.parametrize("short", NAMES)
def test_the_guard_page_catches_16_missing_bytes_of(short):
    """Positive control: each buffer in turn is 16 bytes too short, and the same run faults."""
    done = _run_guarded(256, short)
    assert done.returncode != 0 and "guarded launch" in done.stdout and "guarded ok" not in done.stdout, done.stdout
    assert re.search("CUDA error|CUDA_ERROR", done.stderr) and "ValueError" not in done.stderr, done.stderr[-2500:]


if __name__ == "__main__":
    _guarded_case(int(sys.argv[1]), sys.argv[2])
    print("guarded ok", flush=True)
