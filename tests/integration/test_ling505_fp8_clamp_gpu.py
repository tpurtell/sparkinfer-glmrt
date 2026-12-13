"""Ling (#505) native FP8 routed-expert clamp classes on real weights and authentic rows.

``ling3_fp8_geometry(limit=0.0)`` (once0, layers 4-63: FP32 SiLU*up rounded once)
and ``ling3_fp8_geometry(limit=10.0)`` (post10, layers 64-71: SiLU clamped at 10
after the activation, up clamped to +-10, FP32 product rounded once) at TP1 width
1280, decode m64 (the physical brick) and the canonical m1 witness, BF16 input rows
as the RTX owner feeds them.

Operands are the real routed experts of layers 63, 64 and 71 of
inclusionAI/Ling-3.2-flash@e3042e5f03 (E4M3 with FP32 128x128 block scales) and
the routed-MLP hidden states, routes and route weights captured from the pinned
upstream backend (L1b #514). See ``_ling505_oracle`` for the bound stop bars.

The kernel's own intermediates are read from the decode scratch after each
launch (gate/up BF16, activation BF16, per-pair FC2 output BF16), so each stage
is compared against its oracle on identical operands:

* bar 1: activation vs analytic F64 SiLU on the kernel's BF16 gate/up, rounded once;
* bar 2: gate/up (x . blockwise(w*s) in F64), FC2 on the kernel's activation, the
  per-pair routed partial and combined output of a full F64 chain oracle;
* bar 3: every row's output bytes across live batches 1..=128 in host-guarded
  64-row stripes, reversed positions, maximal co-routing, CUDA graph replay and
  the m1 witness.

Authentic rows must meet bar 1 on every element. In the scaled saturation sweep,
gates below -88.72 overflow F32 exp(-g); there the kernel (like torch's F32 silu)
returns zero where the true activation is below 1e-30. Those elements are counted
and bounded separately; every other element keeps the 1 ULP bar.

Opt-in inputs: B12X_LING505_FP8_SNAPSHOT (snapshot directory) and
B12X_LING505_INPUTS (the L1b capture extract). B12X_LING505_REPORT collects JSON.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from . import _ling505_oracle as oracle

HIDDEN, INTER, EXPERTS, TOP_K = 4096, 1280, 512, 8
SATURATION_SCALES = (8.0, 32.0)
# exp(-g) overflows IEEE F32 below this gate value: the kernel's F32 SiLU (as
# torch's F32 silu) is then g / inf = -0, while the true |SiLU| < 3e-37.
F32_EXP_OVERFLOW_GATE = -88.72283935546875
TINY_REFERENCE = 1e-30


def _sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


pytestmark = pytest.mark.skipif(not _sm120(), reason="Ling FP8 RTX classes target SM120")


@pytest.fixture(scope="module")
def inputs_path() -> Path:
    from ..conftest import require_env

    return Path(require_env("B12X_LING505_INPUTS"))


@pytest.fixture(scope="module")
def snapshot() -> Path:
    from ..conftest import require_env

    return Path(require_env("B12X_LING505_FP8_SNAPSHOT"))


class _Shards:
    """Bounded per-tensor reads from the checkpoint's own safetensors shards."""

    def __init__(self, root: Path):
        self.root = root
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers: dict[str, tuple[int, dict]] = {}

    def read_into(self, name: str, target: torch.Tensor) -> None:
        import struct

        shard = self.index[name]
        path = self.root / shard
        with path.open("rb") as stream:
            if shard not in self.headers:
                size = struct.unpack("<Q", stream.read(8))[0]
                self.headers[shard] = (8 + size, json.loads(stream.read(size)))
            base, header = self.headers[shard]
            meta = header[name]
            dtype = {"F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}[meta["dtype"]]
            if dtype != target.dtype or list(meta["shape"]) != list(target.shape):
                raise ValueError(f"{name}: {meta['dtype']} {meta['shape']} does not match "
                                 f"{target.dtype} {tuple(target.shape)}")
            start, stop = meta["data_offsets"]
            stream.seek(base + start)
            raw = bytearray(stream.read(stop - start))
        if len(raw) != stop - start:
            raise ValueError(f"short read for {name}")
        target.copy_(torch.frombuffer(raw, dtype=dtype).view(target.shape))


_LAYER: dict = {}


def _layer_weights(snapshot: Path, layer: int):
    """All 512 routed experts of one layer on the GPU in the program's operand layout."""
    if layer in _LAYER:
        return _LAYER[layer]
    _LAYER.clear()
    torch.cuda.empty_cache()
    shards = _Shards(snapshot)
    dev = torch.device("cuda")
    h, i, e = HIDDEN, INTER, EXPERTS
    w1 = torch.empty((e, i, h), dtype=torch.float8_e4m3fn, device=dev)
    w3 = torch.empty_like(w1)
    w2 = torch.empty((e, h, i), dtype=torch.float8_e4m3fn, device=dev)
    s1 = torch.empty((e, i // 128, h // 128), dtype=torch.float32, device=dev)
    s3 = torch.empty_like(s1)
    s2 = torch.empty((e, h // 128, i // 128), dtype=torch.float32, device=dev)
    for expert in range(e):
        stem = f"model.layers.{layer}.mlp.experts.{expert}"
        for proj, w, s in (("gate_proj", w1, s1), ("up_proj", w3, s3), ("down_proj", w2, s2)):
            shards.read_into(f"{stem}.{proj}.weight", w[expert])
            shards.read_into(f"{stem}.{proj}.weight_scale_inv", s[expert])
    torch.cuda.synchronize()
    _LAYER[layer] = (w1, s1, w3, s3, w2, s2)
    return _LAYER[layer]


def _dequant(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """F64 effective weight of one expert: E4M3 value times its 128x128 block scale (exact)."""
    return w.double() * s.double().repeat_interleave(128, 0).repeat_interleave(128, 1)


_PROGRAMS: dict = {}


def _program(limit: float, capacity: int):
    from b12x.integration.cuteafd.fp8_moe import (compile_fp8_moe_aot, fp8_moe_scratch_bytes,
                                                  ling3_fp8_geometry)

    key = (limit, capacity)
    if key not in _PROGRAMS:
        g = ling3_fp8_geometry(limit=limit).with_tp(1)
        assert g.ling_fixed64 and g.slice == INTER
        program = compile_fp8_moe_aot(g, route="decode", max_rows=capacity, wire=False, prefill="auto",
                                      row_addresses=False, core_only=False)
        assert program.geometry["arithmetic_routes"] == [{"end_rows": capacity, "route_id": 1}]
        scratch = torch.empty(fp8_moe_scratch_bytes(g, "decode", capacity, False, "auto"),
                              dtype=torch.uint8, device="cuda")
        _PROGRAMS[key] = (g, program, scratch)
    return _PROGRAMS[key]


def _launch(limit, capacity, weights, x, ids, rw, out):
    """Host-guarded stripes of at most ``capacity`` rows, in order, on the current stream."""
    _, program, scratch = _program(limit, capacity)
    for start, stop in oracle.stripes(int(x.shape[0]), min(capacity, oracle.STRIPE)):
        program.launch(x[start:stop], ids[start:stop], rw[start:stop], *weights, out[start:stop], scratch,
                       scalars=(stop - start,))


def _al(value: int) -> int:
    from b12x.integration.cuteafd.fp8_moe import _ALIGN

    return -(-int(value) // _ALIGN) * _ALIGN


def _scratch_views(scratch: torch.Tensor, rows: int):
    """The decode route's scratch regions for ``rows`` live rows (``_Route.__call__`` layout)."""
    from b12x.integration.cuteafd._fp8_moe_kernels import meta_words

    pairs = rows * TOP_K
    grouped = pairs
    pair_row_at = _al(4 * meta_words(EXPERTS, 1))
    pair_pos_at = pair_row_at + _al(grouped * 4)
    xb_at = pair_pos_at + _al(pairs * 4)
    gu_at = xb_at + _al(max(rows, grouped) * HIDDEN * 2)
    act_at = gu_at + _al(grouped * 4 * INTER)

    def view(at, count, dtype, shape):
        size = count * torch.empty((), dtype=dtype).element_size()
        return scratch[at:at + size].view(dtype).view(shape)

    return dict(pair_row=view(pair_row_at, grouped, torch.int32, (grouped,)),
                pair_pos=view(pair_pos_at, pairs, torch.int32, (rows, TOP_K)),
                y=view(xb_at, grouped * HIDDEN, torch.bfloat16, (grouped, HIDDEN)),
                gu=view(gu_at, grouped * 2 * INTER, torch.bfloat16, (grouped, 2 * INTER)),
                act=view(act_at, grouped * INTER, torch.bfloat16, (grouped, INTER)))


def _stage_capture(limit, weights, x, ids, rw):
    """One m64 stripe at a time; returns the kernel's per-pair intermediates in (row, slot) order."""
    _, _, scratch = _program(limit, 64)
    rows = int(x.shape[0])
    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    gate, up, act, y = [], [], [], []
    for start, stop in oracle.stripes(rows):
        _launch(limit, 64, weights, x[start:stop], ids[start:stop], rw[start:stop], out[start:stop])
        torch.cuda.synchronize()
        views = _scratch_views(scratch, stop - start)
        pos = views["pair_pos"].long()
        n = stop - start
        # Self-check of the scratch reading: positions are a permutation and map back to their rows.
        assert sorted(pos.flatten().tolist()) == list(range(n * TOP_K))
        assert torch.equal(views["pair_row"][pos.flatten()].long().cpu(),
                           torch.arange(n).repeat_interleave(TOP_K))
        flat = pos.flatten()
        gate.append(views["gu"][flat, :INTER].clone())
        up.append(views["gu"][flat, INTER:].clone())
        act.append(views["act"][flat].clone())
        y.append(views["y"][flat].clone())
    return out, torch.cat(gate), torch.cat(up), torch.cat(act), torch.cat(y)


def _chain_oracle(limit, weights, x, ids, rw):
    """Same-format F64 chain with the kernel's storage roundings (BF16 gate/up, act, FC2; F32 combine)."""
    w1, s1, w3, s3, w2, s2 = weights
    rows = int(x.shape[0])
    pairs_expert = ids.flatten().long()
    pair_rows = torch.arange(rows, device=x.device).repeat_interleave(TOP_K)
    gate = torch.empty(rows * TOP_K, INTER, dtype=torch.float64, device=x.device)
    up = torch.empty_like(gate)
    for expert in pairs_expert.unique().tolist():
        sel = (pairs_expert == expert).nonzero().flatten()
        xe = x[pair_rows[sel]].double()
        gate[sel] = xe @ _dequant(w1[expert], s1[expert]).T
        up[sel] = xe @ _dequant(w3[expert], s3[expert]).T
    return gate, up, pair_rows, pairs_expert


def _fc2(act_bf16, pairs_expert, weights):
    _, _, _, _, w2, s2 = weights
    y = torch.empty(act_bf16.shape[0], HIDDEN, dtype=torch.float64, device=act_bf16.device)
    for expert in pairs_expert.unique().tolist():
        sel = (pairs_expert == expert).nonzero().flatten()
        y[sel] = act_bf16[sel].double() @ _dequant(w2[expert], s2[expert]).T
    return y


def _combine(y_bf16, rw, *, fused: bool = True):
    """Slot-order FP32 weighted sum of BF16 partials, rounded once to BF16 (the combine contract).

    ``fused`` rounds each ``acc + w * y`` once (FMA: the F32 product is exact in F64);
    otherwise the product and the sum round separately."""
    rows = rw.shape[0]
    parts = y_bf16.float().view(rows, TOP_K, HIDDEN)
    acc = torch.zeros(rows, HIDDEN, dtype=torch.float32, device=y_bf16.device)
    for slot in range(TOP_K):
        w = rw[:, slot, None]
        if fused:
            acc = (acc.double() + parts[:, slot].double() * w.double()).float()
        else:
            acc = acc + parts[:, slot] * w
    return acc.to(torch.bfloat16)


def _limit_of(layer: int) -> float:
    return 0.0 if oracle.LAYERS[layer] == "once0" else 10.0


def _numerics(name, limit, weights, x, ids, rw):
    """Stop bars 1 and 2 on one row set; returns the record and the clamp-active counts."""
    out, gate_k, up_k, act_k, y_k = _stage_capture(limit, weights, x, ids, rw)
    act_limit = None if limit == 0.0 else limit
    # Bar 1: analytic activation on the kernel's own BF16 gate/up, rounded once to BF16.
    act_ref = oracle.round_f64(oracle.silu_reference(gate_k, up_k, act_limit), torch.bfloat16)
    bar1 = oracle.ulp_report(act_k, act_ref)
    # Elements whose F32 exp(-g) overflows are reported separately, never folded into the bar.
    overflow = gate_k.float() < F32_EXP_OVERFLOW_GATE
    in_range = oracle.ulp_report(act_k[~overflow], act_ref[~overflow])
    domain = dict(count=int(overflow.sum()),
                  kernel_zero=int((act_k[overflow].float() == 0).sum()),
                  max_abs_reference=float(act_ref[overflow].float().abs().max()) if bool(overflow.any()) else 0.0)
    # Bar 2, stage-local: same-format oracles on identical operands.
    gate_o, up_o, _, pairs_expert = _chain_oracle(limit, weights, x, ids, rw)
    gate_r = oracle.round_f64(gate_o, torch.bfloat16)
    up_r = oracle.round_f64(up_o, torch.bfloat16)
    fc2_local = oracle.round_f64(_fc2(act_k, pairs_expert, weights), torch.bfloat16)
    combine_local = _combine(y_k, rw)
    # Bar 2, chain: the full F64 oracle from x with storage roundings only.
    act_chain = oracle.round_f64(oracle.silu_reference(gate_r, up_r, act_limit), torch.bfloat16)
    y_chain = oracle.round_f64(_fc2(act_chain, pairs_expert, weights), torch.bfloat16)
    out_chain = _combine(y_chain, rw)
    tensors = {
        "gate": oracle.tensor_metrics(gate_k, gate_r),
        "up": oracle.tensor_metrics(up_k, up_r),
        "down_local": oracle.tensor_metrics(y_k, fc2_local),
        "routed_partial_chain": oracle.tensor_metrics(y_k, y_chain),
        "combined_local": oracle.tensor_metrics(out, combine_local),
        "combined_chain": oracle.tensor_metrics(out, out_chain),
    }
    counts = oracle.clamp_counts(gate_k, up_k, 10.0)
    record = dict(name=name, limit=limit, rows=int(x.shape[0]), bar1_activation=bar1,
                  bar1_f32_exp_range=in_range, f32_exp_overflow_domain=domain,
                  gate_up_ulp=oracle.ulp_report(torch.cat([gate_k, up_k], 1), torch.cat([gate_r, up_r], 1)),
                  combine_local_byte_mismatch=dict(fma=oracle.byte_mismatch(out, combine_local),
                                                   mul_add=oracle.byte_mismatch(out, _combine(y_k, rw, fused=False))),
                  bar2=tensors, clamp_counts_at_10=counts)
    return record, out


def _byte_invariance(limit, weights, x, ids, rw):
    """Bar 3: each row's bytes from a one-row launch, then every other execution of it."""
    rows = int(x.shape[0])
    reference = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    for r in range(rows):
        _launch(limit, 64, weights, x[r:r + 1], ids[r:r + 1], rw[r:r + 1], reference[r:r + 1])
    torch.cuda.synchronize()
    checks = dict(batches=0, rows_compared=0, mismatched_bytes=0, first_mismatch=None)

    def compare(label, batch, out, source_rows):
        checks["batches"] += 1
        checks["rows_compared"] += len(source_rows)
        expected = reference[source_rows]
        bad = oracle.byte_mismatch(out, expected)
        if bad and checks["first_mismatch"] is None:
            row = int(((out.view(torch.uint8) != expected.view(torch.uint8)).any(1)).nonzero()[0])
            checks["first_mismatch"] = dict(label=label, batch=batch, position=row, source_row=int(source_rows[row]))
        checks["mismatched_bytes"] += bad

    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    orders = {"forward": torch.arange(rows), "reversed": torch.arange(rows).flip(0)}
    for label, order in orders.items():
        xo, io, wo = x[order.cuda()].contiguous(), ids[order.cuda()].contiguous(), rw[order.cuda()].contiguous()
        for batch in range(1, rows + 1):
            out.fill_(float("nan"))
            _launch(limit, 64, weights, xo[:batch], io[:batch], wo[:batch], out[:batch])
            torch.cuda.synchronize()
            compare(label, batch, out[:batch], order[:batch].cuda())
    # Maximal co-routing: one authentic row repeated to fill the batch (128 rows on 8 experts).
    for source in (0, 63, 64, 127):
        rep = torch.full((rows,), source, dtype=torch.long, device="cuda")
        for batch in (1, 63, 64, 65, 127, 128):
            out.fill_(float("nan"))
            _launch(limit, 64, weights, x[rep[:batch]].contiguous(), ids[rep[:batch]].contiguous(),
                    rw[rep[:batch]].contiguous(), out[:batch])
            torch.cuda.synchronize()
            compare(f"repeat{source}", batch, out[:batch], rep[:batch])
    # CUDA graph replay of the striped launches for every live batch, static buffers.
    graphs = 0
    for batch in range(1, rows + 1):
        out.fill_(float("nan"))
        _launch(limit, 64, weights, x[:batch], ids[:batch], rw[:batch], out[:batch])  # warm, not captured
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _launch(limit, 64, weights, x[:batch], ids[:batch], rw[:batch], out[:batch])
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        compare("graph", batch, out[:batch], torch.arange(batch, device="cuda"))
        graphs += 1
        del graph
    # The canonical m1 witness: same groups and reduction as the m64 brick.
    m1 = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    for r in range(rows):
        _launch(limit, 1, weights, x[r:r + 1], ids[r:r + 1], rw[r:r + 1], m1[r:r + 1])
    torch.cuda.synchronize()
    compare("m1-witness", 1, m1, torch.arange(rows, device="cuda"))
    checks["graphs"] = graphs
    return checks


@pytest.mark.parametrize("layer", sorted(oracle.LAYERS))
def test_ling505_fp8_clamp_real_layer(snapshot, inputs_path, layer):
    limit = _limit_of(layer)
    weights = _layer_weights(snapshot, layer)
    x, ids, rw, provenance = oracle.authentic_rows(inputs_path, layer)
    x, ids, rw = x.cuda(), ids.cuda(), rw.cuda()
    cls = oracle.LAYERS[layer]

    record, _ = _numerics(f"L{layer}-{cls}-authentic", limit, weights, x, ids, rw)
    record.update(layer=layer, cls=cls, format="fp8", tp=1, width=INTER, provenance=provenance)
    oracle.report("fp8", record)
    print(json.dumps(record, sort_keys=True))
    assert record["f32_exp_overflow_domain"]["count"] == 0, record["f32_exp_overflow_domain"]
    assert record["bar1_activation"]["finite"] and record["bar1_activation"]["max_ulp"] <= 1, record["bar1_activation"]
    failed = {k: v for k, v in record["bar2"].items() if not oracle.passes_bar2(v)}
    assert not failed, failed

    checks = _byte_invariance(limit, weights, x, ids, rw)
    checks.update(layer=layer, cls=cls, format="fp8", kind="bar3")
    oracle.report("fp8", checks)
    print(json.dumps(checks, sort_keys=True))
    assert checks["mismatched_bytes"] == 0, checks["first_mismatch"]

    # Saturation sweep on the same authentic rows scaled by exact powers of two.
    for scale in SATURATION_SCALES:
        xs = (x.float() * scale).bfloat16()
        sat, out = _numerics(f"L{layer}-{cls}-x{scale:g}", limit, weights, xs, ids, rw)
        sat.update(layer=layer, cls=cls, format="fp8", scale=scale, kind="saturation")
        if limit > 0:
            # The same rows through the unclamped class: the clamp must change the result.
            unclamped = torch.empty_like(out)
            _launch(0.0, 64, weights, xs, ids, rw, unclamped)
            torch.cuda.synchronize()
            sat["post10_vs_once0_byte_mismatch"] = oracle.byte_mismatch(out, unclamped)
        oracle.report("fp8", sat)
        print(json.dumps(sat, sort_keys=True))
        # Strict 1 ULP wherever F32 exp(-g) is finite; in the overflow domain the kernel must
        # return exact zero for a true value below TINY_REFERENCE (open finding, reported).
        domain = sat["f32_exp_overflow_domain"]
        if domain["count"] == 0:
            assert sat["bar1_activation"]["finite"] and sat["bar1_activation"]["max_ulp"] <= 1, sat["bar1_activation"]
        bar1 = sat["bar1_f32_exp_range"]
        assert bar1["finite"] and bar1["max_ulp"] <= 1, bar1
        assert domain["kernel_zero"] == domain["count"] and domain["max_abs_reference"] <= TINY_REFERENCE, domain
        bad = {k: v for k, v in sat["bar2"].items() if not oracle.passes_bar2(v)}
        assert not bad, bad
        if limit > 0 and scale == SATURATION_SCALES[-1]:
            counts = sat["clamp_counts_at_10"]
            assert counts["silu_over"] + counts["up_over"] + counts["up_under"] > 0
            assert sat["post10_vs_once0_byte_mismatch"] > 0
