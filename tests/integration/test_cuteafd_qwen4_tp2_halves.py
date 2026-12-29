"""One GPU of Flash Next's two-GPU head split (``qwen4_tp2_half``): GDN, attention and shared expert at half width.

CPU: the half geometry, its ABI and what it refuses.
GPU, on one card with random weights:
* both halves against the whole programs (``bench_cuteafd_qwen_tp2_halves``'s check);
* one 64-row step gives the same bits as the same rows in any other step widths, launched exactly or from one
  captured graph of the live twins: every split of the 64 rows in two, and one row at a time. Outputs, KV records,
  index keys, GDN and conv state;
* a speculative GDN step plus the commit of its accepted rows leaves the state of plain one-row steps.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from benchmarks import bench_cuteafd_qwen_tp2_halves as halves

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
ROWS, SEQUENCES = 64, 16  # a full decode step: 16 sequences of four rows each


def test_half_geometry():
    from b12x.integration.cuteafd._common import QWEN4_MOE, QWEN38_FLASH_NEXT as g, qwen4_tp2_half
    from b12x.integration.cuteafd.qwen4 import SHARED_ROWS, _shared_rows

    h = qwen4_tp2_half()
    assert (h.heads, h.kv_heads, h.gdn_key_heads, h.gdn_value_heads, h.shared_inter) == (12, 1, 8, 24, 320)
    assert (h.gdn_in_width, h.attn_in_width, h.gdn_value_width) == (8240, 7296, 3072)
    assert (_shared_rows(g), _shared_rows(h)) == (SHARED_ROWS, 656)
    for field in ("hidden", "head_dim", "index_heads", "index_blocks", "sparse_topk", "hc_count", "hc_lowrank"):
        assert getattr(h, field) == getattr(g, field)
    # A KV record is moved 16 bytes at a time; the whole record keeps its size.
    assert (g.kv_record_bytes("fp8"), h.kv_record_bytes("fp8")) == (1040, 528)
    assert 2 * h.kv_record_bytes("bf16") == g.kv_record_bytes("bf16")
    # The FP32 shared partial is gated in its output: no BF16 down plane in its scratch.
    from b12x.integration.cuteafd.qwen4 import _align, shared_scratch_bytes
    for rows in (1, 64, 4096):
        assert shared_scratch_bytes(h, rows, True) == shared_scratch_bytes(h, rows) - _align(rows * h.hidden * 2)
    hm = qwen4_tp2_half(QWEN4_MOE)
    assert (hm.heads, hm.kv_heads, hm.gdn_key_heads, hm.gdn_value_heads, hm.shared_inter) == (8, 1, 8, 16, 256)
    assert (hm.gdn_in_width, hm.attn_in_width, hm.gdn_value_width) == (6176, 5248, 2048)
    assert (_shared_rows(QWEN4_MOE), _shared_rows(hm)) == (1025, 513)
    assert (QWEN4_MOE.kv_record_bytes("fp8"), hm.kv_record_bytes("fp8")) == (1040, 528)
    assert 2 * hm.kv_record_bytes("bf16") == QWEN4_MOE.kv_record_bytes("bf16")
    for rows in (1, 64, 4096):
        assert shared_scratch_bytes(hm, rows, True) == shared_scratch_bytes(hm, rows) - _align(rows * hm.hidden * 2)
    with pytest.raises(ValueError, match="two KV heads"):
        qwen4_tp2_half(h)
    with pytest.raises(ValueError, match="two KV heads"):
        qwen4_tp2_half(hm)


def test_fp32_partial_abi():
    """Each half's output is the FP32 partial and every other operand keeps its type. FP8 projections and
    non-Qwen4 geometries refuse it."""
    code = """
import json, torch
from b12x._lib.aot_target import describe_target
describe_target(120)
from b12x.integration.cuteafd._common import QWEN35_9B, QWEN4_MOE, qwen4_tp2_half
from b12x.integration.cuteafd.qwen4 import compile_qwen4_shared_aot
from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_o_aot
from b12x.integration.cuteafd.qwen4_gdn import compile_qwen4_gdn_aot
def refuses(compile_fn, g, **options):
    try:
        compile_fn(g, **options)
    except ValueError as error:
        return "FP32 partials" in str(error) or "output_dtype" in str(error)
    return False
out = []
for half in (qwen4_tp2_half(), qwen4_tp2_half(QWEN4_MOE)):
    fam = []
    for compile_fn, rows in ((compile_qwen4_gdn_aot, {"max_rows": 64}), (compile_qwen4_attn_o_aot, {"max_rows": 64}),
                             (compile_qwen4_shared_aot, {})):
        bf16, fp32 = ([(o.name, str(o.dtype), o.shape) for o in compile_fn(half, live_rows=True, output_dtype=d, **rows).operands]
                      for d in ("bfloat16", "float32"))
        refused = [refuses(compile_fn, half, output_dtype="float16", **rows)]
        if compile_fn is compile_qwen4_gdn_aot:
            refused.append(refuses(compile_fn, QWEN35_9B, output_dtype="float32", **rows))
        if rows:
            refused += [refuses(compile_fn, half, output_dtype="float32", **rows, **o) for o in ({"fp8": True}, {"fp8_only": "decode"})]
        fam.append([[(a, b) for a, b in zip(bf16, fp32, strict=True) if a != b], all(refused)])
    out.append(fam)
print(json.dumps(out))
"""
    run = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    assert run.returncode == 0, run.stderr[-4000:]
    want_fn = [["out", "torch.bfloat16", "[rows,2560]"], ["out", "torch.float32", "[rows,2560]"]]
    want_moe = [["out", "torch.bfloat16", "[rows,2048]"], ["out", "torch.float32", "[rows,2048]"]]
    assert json.loads(run.stdout.splitlines()[-1]) == [[[[want_fn], True]] * 3, [[[want_moe], True]] * 3]


@pytest.mark.parametrize("label", ["cells", "drafted"])
def test_halves_match_the_whole(label, record_property):
    require_b12x()
    report = halves.Report()
    for _, build in halves.cells((1, 8, 16, 64, 4096)) if label == "cells" else halves.drafted(((4, 1), (32, 8), (64, 16))):
        build().check(report)
        torch.cuda.empty_cache()
    for line in report.lines:  # kept in the JUnit report next to the verdict
        if "rms_ratio" in line:
            record_property(f"rms_ratio: {line['site']}", line["rms_ratio"])
    assert report.ok, "\n".join(map(str, report.lines))


class Step:
    """One half program chain behind fixed 64-row buffers, launched exactly or as one captured graph."""

    def __init__(self, rows, state, outs):
        self.rows, self.state, self.outs = rows, state, outs
        self.buf = {name: t.clone() for name, t in rows.items()}
        self.live = torch.full((1,), ROWS, dtype=torch.int32, device="cuda")
        self.graphs = {}

    def save(self):
        return [t.clone() for t in self.state]

    def restore(self, saved):
        for t, s in zip(self.state, saved):
            t.copy_(s)

    def run(self, index, graphed=False, spec=0):
        """Rows ``index`` as one step; the outputs, in that order. Rows past them keep their stale inputs."""
        n, at = len(index), torch.tensor(index, device="cuda")
        if graphed and spec not in self.graphs:
            saved = self.save()
            self.launch(ROWS, spec, (self.live,))  # loads the modules before the capture
            torch.cuda.synchronize()
            self.graphs[spec] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graphs[spec]):
                self.launch(ROWS, spec, (self.live,))
            self.restore(saved)
        for name, t in self.rows.items():
            self.buf[name][:n] = t[at]
        if "first" in self.buf:  # a row's sequence starts at that sequence's first row of this step
            slots = self.rows["slots"][at]
            self.buf["first"][:n] = (slots[None] == slots[:, None]).int().argmax(dim=1).int()
        for t in self.outs:
            t.fill_(float("nan"))
        if graphed:
            self.live.fill_(n)
            self.graphs[spec].replay()
        else:
            self.launch(n, spec)
        torch.cuda.synchronize()
        assert all(torch.isnan(t[n:].float()).all() for t in self.outs), "a step wrote past its rows"
        return [t[:n].clone() for t in self.outs]


class GdnStep(Step):
    def __init__(self):
        case = halves.Gdn(ROWS, sequences=SEQUENCES)
        h, *self.weights, conv, state = case.arms["half0"]
        self.norm, self.scratch, self.replay = case.norm_w, case.scratch["half0"], case.replay["half0"]
        super().__init__({"x": case.x, "slots": case.slots, "first": case.first}, [conv, state], [case.out["half0"]])

    def launch(self, rows, spec, live=()):
        w_in, conv_w, a_log, dt, w_out = self.weights
        halves.program("gdn", True, ROWS, live=bool(live)).launch(
            self.buf["x"], w_in, conv_w, a_log, dt, self.norm, w_out, *self.state, self.buf["slots"], self.buf["first"],
            self.outs[0], self.replay, self.scratch, *live, scalars=[rows, spec])


class AttentionStep(Step):
    def __init__(self, kv, plan):
        case = halves.Attention(ROWS, sequences=SEQUENCES, kv=kv)
        self.s, self.norms, self.pages, self.kv, self.plan = case.arms["half0"], case.norms, case.pages, kv, plan
        rope, block_rope = case.rope
        super().__init__(
            {"x": case.x, "positions": case.positions, "rope": rope, "block_rope": block_rope, "kv_slots": case.kv_slots,
             "pool_slots": case.pool_slots, "table": case.table, "indices": case.indices},
            [self.s[name] for name in ("kv", "keys", "index")],
            [self.s[name] for name in ("query", "gate", "index_q", "attn", "out")])

    def launch(self, rows, spec, live=()):
        s, b = self.s, self.buf
        query, gate, index_q, attn, out = self.outs
        program = lambda kind: halves.program(kind, True, ROWS, live=bool(live), kv=self.kv)  # noqa: E731
        program("attn_in").launch(b["x"], s["w_in"], s["s_attn_in"], *live, scalars=[rows])
        program("attn_post").launch(s["s_attn_in"], *self.norms, b["rope"], b["block_rope"], b["kv_slots"], b["pool_slots"],
                                    *self.state, query, gate, index_q, *live, scalars=[rows])
        program("gqa").launch(query, s["kv"], b["positions"], b["table"], b["indices"], attn, s["s_gqa"], *live,
                              scalars=[rows, self.pages, self.pages, self.plan])
        program("attn_o").launch(attn, gate, s["w_o"], out, s["s_attn_o"], *live, scalars=[rows])


class SharedStep(Step):
    def __init__(self):
        case = halves.Shared(ROWS)
        self.weights, self.scratch = case.arms["half0"], case.scratch["half0"]
        super().__init__({"x": case.x}, [], [case.out["half0"]])

    def launch(self, rows, spec, live=()):
        halves.program("shared", True, halves.PREFILL, live=bool(live)).launch(
            self.buf["x"], *self.weights, self.outs[0], self.scratch, *live, scalars=[rows])


STEPS = {
    "gdn": GdnStep,
    # The engine fixes plan_rows at startup: 1 without drafts, drafts + 1 with.
    **{f"attention-{kv}-plan{plan}": lambda kv=kv, plan=plan: AttentionStep(kv, plan)
       for kv in ("fp8", "bf16") for plan in (1, 4)},
    "shared": SharedStep,
}


def _same(got, want, what):
    for i, (a, b) in enumerate(zip(got, want, strict=True)):
        assert a.dtype == b.dtype and a.shape == b.shape, what
        wrong = int((halves.bits(a) != halves.bits(b)).sum())
        assert wrong == 0, f"{what}, tensor {i}: {wrong} of {b.numel()} elements differ"


@pytest.mark.parametrize("graphed", [False, True], ids=["exact", "graph"])
@pytest.mark.parametrize("name", STEPS)
def test_same_bits_at_every_row_count(name, graphed):
    require_b12x()
    step = STEPS[name]()
    start, everything = step.save(), list(range(ROWS))
    want = step.run(everything)
    end = step.save()
    assert all(torch.isfinite(t).all() and (t != 0).any() for t in want)
    assert all((halves.bits(a) != halves.bits(b)).any() for a, b in zip(start, end))
    widths = [[n, ROWS - n] for n in range(1, ROWS)] + [[ROWS], [1] * ROWS]
    for split in widths:
        step.restore(start)
        parts, at = [], 0
        for n in split:
            parts.append(step.run(everything[at:at + n], graphed))
            at += n
        what = f"{name} as {split[0]} + {split[1]} rows" if len(split) == 2 else f"{name} in {len(split)} steps"
        _same([torch.cat(t) for t in zip(*parts)], want, what)
        _same(step.save(), end, what + ", state")


@pytest.mark.parametrize("graphed", [False, True], ids=["exact", "graph"])
def test_gdn_verify_and_commit_equals_plain_steps(graphed):
    require_b12x()
    step, commit = GdnStep(), halves.program("gdn_commit", True, ROWS)
    start, each = step.save(), ROWS // SEQUENCES
    plain = [step.run([i])[0] for i in range(ROWS)]
    slots = step.state[0].shape[0]
    for sequences in (1, 2, 5, 11, SEQUENCES):
        for drop in range(each):
            # Sequence s keeps 1 to 4 of its rows; with several sequences, one is skipped (slot -1).
            kept = [(s + drop) % each + 1 for s in range(sequences)]
            skipped = sequences - 1 if sequences > 1 else -1
            step.restore(start)
            out, = step.run(list(range(sequences * each)), graphed, spec=1)
            what = f"{sequences} sequences, {kept} kept"
            _same([out], [torch.cat(plain[:sequences * each])], what + ", speculative output")
            _same(step.save(), start, what + ", state before the commit")
            tables = torch.tensor([[-1 if s == skipped else s for s in range(sequences)],
                                   [s * each for s in range(sequences)], kept], dtype=torch.int32, device="cuda")
            conv, state = step.state
            commit.launch(state, conv, step.replay, tables, scalars=[sequences, 1, slots])
            torch.cuda.synchronize()
            got = step.save()
            step.restore(start)
            for s in range(sequences):
                for i in range(kept[s] if s != skipped else 0):
                    step.run([s * each + i])
            _same(got, step.save(), what + ", committed state")
