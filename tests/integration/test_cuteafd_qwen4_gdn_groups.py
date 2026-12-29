"""SM12x GPU checks: the GDN recurrence spread over the sequences in groups of 8 rows (CuteAFD #1632).

Every step runs in one launch and is compared bit for bit (outputs, replay record, whole state pool) with a
reference. The reference is one launch per sequence, which always is a single group. With
``B12X_GDN_BASELINE=<file>`` (a ``_qwen4_gdn_kernels.py`` from before the groups) it is that kernel over the
whole step instead."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cutlass")

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass import Int32  # noqa: E402

from ..conftest import require_b12x  # noqa: E402

KEY_HEADS, SLOTS, RECORD_ROWS = 16, 66, 512
BUCKETS = (1, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512)
SENTINEL = -1032.0


def baseline_module(path):
    """The kernel module of another revision, its relative imports resolved in this tree."""
    name = "b12x.integration.cuteafd._qwen4_gdn_kernels_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recurrence_program(heads, *, live=False, baseline=None, group_rows=None, record_rows=RECORD_ROWS,
                       use_pdl=True):
    """The recurrence alone as a program; every form takes ``seq_first`` and the live form the header last."""
    from b12x.integration.cuteafd import _qwen4_gdn_kernels as kernels
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows

    module = baseline_module(baseline) if baseline else kernels
    kernel = module.Qwen4GdnRecurrent(heads=heads, key_heads=KEY_HEADS, ab_stride=2 * heads, replay_rows=record_rows,
                                      use_pdl=use_pdl)
    if group_rows:  # a benchmark arm: these groups at every row count
        kernel.group_rows, kernel.whole_rows = int(group_rows), 0

    class Exact:
        @cute.jit
        def __call__(self, qkv: cute.Pointer, a: cute.Pointer, b: cute.Pointer, a_log: cute.Pointer,
                     dt: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, first: cute.Pointer,
                     out: cute.Pointer, replay: cute.Pointer, spec: Int32, rows: Int32, stream: cuda.CUstream):
            if cutlass.const_expr(baseline is not None):
                kernel._launch(qkv, a, b, a_log, dt, state, slots, out, replay, spec, rows, stream)
            else:
                kernel._launch(qkv, a, b, a_log, dt, state, slots, first, out, replay, spec, rows, stream)

    class Live:
        @cute.jit
        def __call__(self, qkv: cute.Pointer, a: cute.Pointer, b: cute.Pointer, a_log: cute.Pointer,
                     dt: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, first: cute.Pointer,
                     out: cute.Pointer, replay: cute.Pointer, header: cute.Pointer, spec: Int32, rows: Int32,
                     stream: cuda.CUstream):
            if cutlass.const_expr(baseline is not None):
                kernel._launch(qkv, a, b, a_log, dt, state, slots, out, replay, spec, rows, stream,
                               live_rows_ptr=header)
            else:
                kernel._launch(qkv, a, b, a_log, dt, state, slots, first, out, replay, spec, rows, stream,
                               live_rows_ptr=header)

    f32, i32, bf16 = torch.float32, torch.int32, torch.bfloat16
    operands = (Operand("qkv", bf16, ""), Operand("a", bf16, "", align=2), Operand("b", bf16, "", align=2),
                Operand("a_log", f32, "", align=4), Operand("dt", f32, "", align=4), Operand("state", f32, "", "inout"),
                Operand("slots", i32, "", align=4), Operand("seq_first", i32, "", align=4),
                Operand("out", bf16, "", "out"), Operand("replay", f32, "", "out"))
    digest = hashlib.sha256(open(baseline, "rb").read()).hexdigest() if baseline else None
    return compile_program(Live() if live else Exact(), name="qwen4_gdn_recurrence_check",
                           operands=with_live_rows(operands, live), scalars=(Scalar("spec"), Scalar("rows")),
                           key=("gdn_groups", heads, record_rows, group_rows, use_pdl, live, digest))


def commit_program(heads, record_rows=RECORD_ROWS):
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._qwen4_gdn_kernels import Qwen4GdnCommit

    kernel = Qwen4GdnCommit(heads=heads, key_heads=KEY_HEADS, channels=(2 * KEY_HEADS + heads) * 128,
                            replay_rows=record_rows)

    class Commit:
        @cute.jit
        def __call__(self, state: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer, sequences: Int32,
                     layers: Int32, slots: Int32, stream: cuda.CUstream):
            kernel(state, replay, tables, sequences, layers, slots, stream)

    return compile_program(Commit(), name="qwen4_gdn_commit_check",
                           operands=(Operand("state", torch.float32, "", "inout"), Operand("replay", torch.float32, ""),
                                     Operand("tables", torch.int32, "", align=4)),
                           scalars=(Scalar("sequences"), Scalar("layers"), Scalar("slots")),
                           key=("gdn_groups", heads, record_rows))


def _same(a, b):
    return torch.equal(a.view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32),
                       b.view(torch.int16 if b.dtype == torch.bfloat16 else torch.int32))


class Bench:
    """Inputs, state pools and programs of one value-head count."""

    def __init__(self, heads):
        from b12x.integration.cuteafd._qwen4_gdn_kernels import gdn_replay_layout

        self.heads, self.width = heads, (2 * KEY_HEADS + heads) * 128
        self.baseline = os.environ.get("B12X_GDN_BASELINE")
        self.exact, self.live = recurrence_program(heads), recurrence_program(heads, live=True)
        self.reference = recurrence_program(heads, baseline=self.baseline) if self.baseline else self.exact
        self.commit = commit_program(heads)
        gen = torch.Generator(device="cuda").manual_seed(1632)
        rand = lambda *shape: torch.randn(shape, generator=gen, device="cuda")  # noqa: E731
        self.qkv, self.ba = rand(RECORD_ROWS, self.width).bfloat16(), rand(RECORD_ROWS, 2 * heads).bfloat16()
        self.a_log = torch.log(1 + 15 * torch.rand(heads, generator=gen, device="cuda"))
        self.dt = -5 + rand(heads)
        self.state0 = rand(SLOTS, heads, 128, 128) * 0.05
        self.record_words = gdn_replay_layout(KEY_HEADS, heads, self.width, RECORD_ROWS)["bytes"] // 4
        self.slots = torch.zeros(RECORD_ROWS, dtype=torch.int32, device="cuda")
        self.first = torch.zeros_like(self.slots)
        self.header = torch.zeros(4, dtype=torch.int32, device="cuda")

    def fresh(self):
        return (self.state0.clone(), torch.full((RECORD_ROWS, self.heads * 128), SENTINEL, dtype=torch.bfloat16,
                                                device="cuda"),
                torch.full((self.record_words,), SENTINEL, device="cuda"))

    def tables(self, sequences, bucket=None):
        """Host tables of ``(slot, rows)`` sequences; rows past the live ones up to ``bucket`` hold values that would
        corrupt slot 0 or extend the last sequence if a kernel read them."""
        slots = [s for s, n in sequences for _ in range(n)]
        first, at = [], 0
        for _, n in sequences:
            first += [at] * n
            at += n
        pad = (bucket or at) - at
        self.slots[:at + pad] = torch.tensor(slots + [0] * pad, dtype=torch.int32)
        self.first[:at + pad] = torch.tensor(first + [first[-1]] * pad, dtype=torch.int32)
        return at

    def operands(self, state, out, record, at=0):
        return (self.qkv[at:], self.ba[at:, self.heads:], self.ba[at:], self.a_log, self.dt, state, self.slots[at:],
                self.first[at:], out[at:], record)

    def expected(self, sequences, spec, singly=False):
        state, out, record = self.fresh()
        rows = self.tables(sequences)
        if self.baseline and not singly:
            self.reference.launch(*self.operands(state, out, record), scalars=(spec, rows))
            return state, out, record
        from b12x.integration.cuteafd._qwen4_gdn_kernels import gdn_replay_layout
        layout = gdn_replay_layout(KEY_HEADS, self.heads, self.width, RECORD_ROWS)
        self.first[:rows] = 0
        at = 0
        for _, n in sequences:
            single = torch.full_like(record, SENTINEL)
            self.exact.launch(*self.operands(state, out, single, at), scalars=(spec, n))
            for part, words in (("k", KEY_HEADS * 128), ("v", self.heads * 128), ("gates", self.heads * 2)):
                base = layout[part] // 4
                record[base + at * words:base + (at + n) * words] = single[base:base + n * words]
            at += n
        return state, out, record

    def apply(self, state, record, sequences, keep):
        """Commit ``keep`` rows of each sequence's record."""
        at, columns = 0, []
        for (slot, n), k in zip(sequences, keep):
            columns.append((slot, at, k))
            at += n
        table = torch.tensor(columns, dtype=torch.int32, device="cuda").T.contiguous()
        self.commit.launch(state, record, table, scalars=(len(columns), 1, SLOTS))


@pytest.fixture(scope="module", params=[32, 48])
def bench(request):
    require_b12x()
    return Bench(request.param)


def _check(bench, sequences, label, rng, singly=False):
    rows = sum(n for _, n in sequences)
    keeps = [[0] * len(sequences), [n for _, n in sequences], [rng.randint(0, n) for _, n in sequences]]
    for spec in (0, 1):
        want = bench.expected(sequences, spec, singly)
        for form in ("exact", "live"):
            bucket = rows if form == "exact" else next((b for b in BUCKETS if b > rows), rows)
            got = bench.fresh()
            bench.tables(sequences, bucket)
            if form == "exact":
                bench.exact.launch(*bench.operands(*got), scalars=(spec, rows))
            else:
                bench.header[0] = rows
                bench.live.launch(*bench.operands(*got), bench.header, scalars=(spec, bucket))
            for what, g, w in zip(("state", "out", "record"), got, want):
                assert _same(g, w), (label, form, "spec", spec, what)
            assert spec == 0 or _same(got[0], bench.state0), (label, form, "a speculative step wrote the state")
        for keep in keeps if spec else ():
            before = want[0].clone()
            bench.apply(got[0], got[2], sequences, keep)
            bench.apply(want[0], want[2], sequences, keep)
            assert _same(got[0], want[0]), (label, "commit", keep)
            assert any(keep) or _same(got[0], before), (label, "zero accepted rows moved the state")


@pytest.mark.parametrize("each", range(1, 9))
def test_every_request_count(bench, each):
    rng = random.Random(each)
    for n in range(1, 65):
        slots = rng.sample(range(SLOTS), n)
        _check(bench, [(s, each) for s in slots], f"{n}x{each}", rng)


def test_uneven_rows(bench):
    rng = random.Random(1632)
    for case in range(60):
        sequences, left = [], RECORD_ROWS
        for slot in rng.sample(range(SLOTS), rng.randint(1, 64)):
            n = min(rng.choice([1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 31]), left)
            if n:
                sequences.append((-1 if not sequences and case % 3 == 0 else slot, n))
                left -= n
        _check(bench, sequences, f"uneven {case} {sequences}", rng)
    for n in (8, 9, 16, 17, 63, 64):  # one sequence over several groups, and one that starts on a group's last row
        _check(bench, [(5, n)], f"1x{n}", rng)
        _check(bench, [(3, 7), (5, n), (4, 1)], f"7,{n},1", rng)


@pytest.mark.parametrize("sequences", [
    [(-1, 2), (-1, 3)], [(-1, 4), (-1, 4), (5, 4), (-1, 1), (-1, 3)],  # the whole step in one CTA
    [(-1, 1)] * 24, [(5, 3), (-1, 2), (-1, 3), (7, 9), (-1, 2), (-1, 6)],  # inside a group
    [(-1, 8), (-1, 8), (-1, 8)], [(5, 6), (-1, 2), (-1, 6), (-1, 10), (-1, 1), (9, 3)],  # over a group's end
], ids=str)
def test_neighbours_without_a_slot_each_start_from_zero(bench, sequences):
    """Against one launch per sequence: before CuteAFD #1632 the second one inherited the first one's state."""
    _check(bench, sequences, f"{sequences}", random.Random(1), singly=True)
    if bench.baseline:
        want, got = bench.expected(sequences, 0, singly=True), bench.expected(sequences, 0)
        assert not _same(got[1], want[1]), "the comparison would not notice an inherited state"


def test_graph_replays_every_live_count(bench):
    for bucket in (8, 16, 64, 128):
        state, out, record = bench.fresh()
        operands = bench.operands(state, out, record)
        bench.header[0] = bucket
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            bench.live.launch(*operands, bench.header, scalars=(0, bucket))
        rng = random.Random(bucket)
        for live in sorted({1, 3, 4, 7, 8, 9, 12, 16, 17, 33, 63, 64, 65, 100, 127, 128} & set(range(1, bucket + 1))):
            sequences, left = [], live
            for slot in rng.sample(range(SLOTS), SLOTS):
                n = min(rng.randint(3, 8), left)
                if n:
                    sequences.append((slot, n))
                    left -= n
            want = bench.expected(sequences, 0)
            state.copy_(bench.state0)
            out.fill_(SENTINEL)
            bench.tables(sequences, bucket)
            bench.header[0] = live
            graph.replay()
            assert _same(out, want[1]), (bucket, live, "out")
            assert _same(state, want[0]), (bucket, live, "state")


def test_a_wrong_state_row_is_noticed(bench):
    """Each sequence writes its own slot and no other; the comparison sees a single state written to a neighbour."""
    sequences = [(s, 4) for s in (9, 2, 40, 7, 21)]
    want = bench.expected(sequences, 0)[0]
    used = [s for s, _ in sequences]
    idle = [s for s in range(SLOTS) if s not in used]
    state, out, record = bench.fresh()
    rows = bench.tables(sequences)
    bench.exact.launch(*bench.operands(state, out, record), scalars=(0, rows))
    assert _same(state, want) and _same(state[idle], bench.state0[idle])
    assert all(not _same(state[s], bench.state0[s]) for s in used)
    wrong, out, record = bench.fresh()
    bench.tables([*sequences[:3], (8, 4), sequences[4]])  # the fourth sequence reads and writes slot 8 instead of 7
    bench.exact.launch(*bench.operands(wrong, out, record), scalars=(0, rows))
    assert not _same(wrong, want) and not _same(wrong[idle], bench.state0[idle])
