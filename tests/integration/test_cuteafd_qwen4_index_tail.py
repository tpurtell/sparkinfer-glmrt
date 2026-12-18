"""Qwen4's compact index cache (``qwen4_attn_post_c``, ``qwen4_index_commit``) against the per-token
raw keys of ``qwen4_attn_post``: every output and cache byte, over prefill chunks, decode steps of
several sequences, speculative steps kept in part, padded rows and the drafter's copied tails. Also for one
GPU of Flash Next's two-GPU head split (``qwen4_tp2_half``: one KV head, the whole indexer).
"""
from __future__ import annotations

import inspect
import random
from functools import lru_cache
from types import SimpleNamespace

import pytest

from b12x.integration.cuteafd import qwen4_attention, qwen4_index_tail, qwen4_rht128, qwen4moe_core
from b12x.integration.cuteafd._common import QWEN4_MOE, QWEN38_FLASH_NEXT, qwen4_tp2_half

from ..conftest import require_b12x

KPOOL, PAGE, TAIL_BYTES = 4, 64, 784
BMS = ("i8:i4m", "i4m", "i4mr")
HALF = qwen4_tp2_half()
# The head split serves BF16 and FP8 K/V only.
FORMATS = [(g, fmt) for g in (QWEN38_FLASH_NEXT, QWEN4_MOE) for fmt in ("bf16", "fp8", "i8", "i8:i4", "i4", *BMS)] + [
    (HALF, fmt) for fmt in ("bf16", "fp8")]


def _old(g, fmt, **kw):
    build = qwen4_rht128.compile_qwen4_rht128_post_aot if fmt == "i4mr" else qwen4_attention.compile_qwen4_attn_post_aot
    return build(g, kv_format=fmt, **kw)


@pytest.mark.parametrize("live_rows", [False, True])
@pytest.mark.parametrize("g,fmt", FORMATS)
def test_abi_is_the_per_token_writers_plus_the_tail_operands(monkeypatch, g, fmt, live_rows):
    capture = lambda launch, **kw: SimpleNamespace(launch=launch, **kw)  # noqa: E731
    for module in (qwen4_attention, qwen4_rht128, qwen4_index_tail):
        monkeypatch.setattr(module, "compile_program", capture)
    if live_rows and fmt in BMS:
        with pytest.raises(ValueError, match="live_rows"):
            qwen4_index_tail.compile_qwen4_attn_post_c_aot(g, max_rows=4096, kv_format=fmt, live_rows=True)
        return
    old = _old(g, fmt, max_rows=4096, live_rows=live_rows)
    new = qwen4_index_tail.compile_qwen4_attn_post_c_aot(g, max_rows=4096, kv_format=fmt, live_rows=live_rows)
    names = [o.name for o in new.operands]
    added = ["positions", "state_slots", "seq_first", "tails", "replay"]
    assert [n for n in names if n not in added] == [o.name for o in old.operands if o.name != "token_keys"]
    assert all(names.count(n) == 1 for n in added)
    assert [s.name for s in new.scalars] == ["rows", "spec", *[s.name for s in old.scalars[1:]]]
    shape = {o.name: (o.dtype, o.shape, o.role, o.align) for o in old.operands}
    assert all((o.dtype, o.shape, o.role, o.align) == shape[o.name] for o in new.operands if o.name in shape)
    assert list(inspect.signature(new.launch.__call__).parameters)[:len(names) + len(new.scalars) + 1] == [
        *names, *[s.name for s in new.scalars], "stream"]
    assert new.geometry == {**old.geometry, "tail_bytes": TAIL_BYTES}
    assert new.name == old.name + "_c"


def test_commit_abi_and_tail_size(monkeypatch):
    monkeypatch.setattr(qwen4_index_tail, "compile_program", lambda launch, **kw: SimpleNamespace(launch=launch, **kw))
    for g in (QWEN38_FLASH_NEXT, QWEN4_MOE):
        assert qwen4_index_tail.index_tail_bytes(g) == TAIL_BYTES
        for rows in (64, 128):
            p = qwen4_index_tail.compile_qwen4_index_commit_aot(g, replay_rows=rows)
            assert [o.name for o in p.operands] == ["tails", "replay", "tables"]
            assert p.geometry == {"tail_bytes": TAIL_BYTES, "replay_rows": rows}
            assert p.launch.tail.tail_bytes == TAIL_BYTES


def test_the_head_split_commits_its_tails_with_the_whole_program(monkeypatch):
    """A half keeps the whole indexer, so its tails are the whole model's: each GPU runs ``qwen4_index_commit``."""
    monkeypatch.setattr(qwen4_index_tail, "compile_program", lambda launch, **kw: SimpleNamespace(launch=launch, **kw))
    assert qwen4_index_tail.index_tail_bytes(HALF) == TAIL_BYTES
    for rows in (64, 128):
        whole, half = (qwen4_index_tail.compile_qwen4_index_commit_aot(g, replay_rows=rows) for g in (QWEN38_FLASH_NEXT, HALF))
        assert (half.key, half.geometry, half.operands, half.scalars) == (whole.key, whole.geometry, whole.operands, whole.scalars)
    # The writer keeps one KV head's records and the whole indexer's outputs.
    post = qwen4_index_tail.compile_qwen4_attn_post_c_aot(HALF, max_rows=4096, kv_format="fp8")
    shapes = {o.name: o.shape for o in post.operands}
    assert (post.geometry["kv_heads"], post.geometry["heads"], shapes["query"], shapes["index_q"]) == (
        1, 12, "[rows,12,256]", "[rows,4,128]")
    # One head's FP8 record is 520 bytes padded to 528; the writer zeroes the 8 pad bytes. Two heads have no pad.
    whole = qwen4_index_tail.compile_qwen4_attn_post_c_aot(QWEN38_FLASH_NEXT, max_rows=4096, kv_format="fp8")
    assert (post.geometry["record_bytes"], post.launch.post.fp8_pad_words) == (528, 2)
    assert (whole.geometry["record_bytes"], whole.launch.post.fp8_pad_words) == (1040, 0)


def test_inventory_swaps_every_exported_writer():
    options = dict(include_bms=True, include_rht128=True, include_compact=True)
    old, new = (qwen4moe_core.program_inventory(**options, index_tail=tail) for tail in (False, True))
    writers = {n for n in old if "attn_post" in n}
    assert set(old) - set(new) == writers
    assert set(new) - set(old) == {n.replace("attn_post", "attn_post_c") for n in writers if "_i8_i4mr" not in n} | {
        "qwen4moe_index_commit", "qwen4moe_index_commit_m128"}
    with pytest.raises(ValueError, match="eager"):
        qwen4moe_core.compile_qwen4moe_core("qwen4moe_index_commit", live_rows=True)


def test_the_core_compiler_finds_the_new_names(monkeypatch):
    from dataclasses import dataclass

    @dataclass
    class Program:
        name: str
        geometry: dict

    monkeypatch.setattr(qwen4_index_tail, "compile_program", lambda launch, name, geometry, **kw: Program(name, geometry))
    live = qwen4moe_core.compile_qwen4moe_core("qwen4moe_attn_post_c_kv_i8", live_rows=True)
    assert (live.name, live.geometry["kv_format"], live.geometry["live_rows"]) == ("qwen4moe_attn_post_c_kv_i8", "i8", True)
    assert qwen4moe_core.compile_qwen4moe_core("qwen4moe_index_commit_m128").geometry["replay_rows"] == 128


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def P(kind, g, fmt="bf16", **kw):
    if kind == "old":
        return _old(g, fmt, max_rows=4096, **kw)
    if kind == "new":
        return qwen4_index_tail.compile_qwen4_attn_post_c_aot(g, max_rows=4096, kv_format=fmt, **kw)
    return qwen4_index_tail.compile_qwen4_index_commit_aot(g, **kw)


class World:
    """Sequences over shared paged caches, run through both writers. ``layers`` tails lie back to back
    as the engine's do; the writer under test owns layer 1."""

    LAYERS, LAYER = 3, 1

    def __init__(self, g, fmt="bf16", *, slots=16, units=48, seed=0, replay_rows=64, live=False):
        require_b12x()
        import torch

        self.torch, self.g, self.fmt, self.slots, self.live = torch, g, fmt, slots, live
        self.replay_rows = replay_rows
        self.gen = torch.Generator(device="cuda").manual_seed(945 + seed)
        bf = dict(dtype=torch.bfloat16, device="cuda")
        pages = units
        # Dirty caches: what neither writer stores has to stay equal, too.
        self.kv = [torch.full((pages, g.kv_page_stride_bytes(self.base)), 0xA5, dtype=torch.uint8, device="cuda")
                   for _ in range(2)]
        self.index = [torch.full((units * 16, 128), 3.0, **bf) for _ in range(2)]
        self.token_keys = torch.zeros((units * PAGE, 128), **bf)
        self.tails = torch.zeros((self.LAYERS, slots, TAIL_BYTES), dtype=torch.uint8, device="cuda")
        self.replay = torch.zeros((self.LAYERS, replay_rows, 128), **bf)
        self.norms = [(torch.randn(d, generator=self.gen, device="cuda") * 0.1).bfloat16() for d in (256, 256, 128, 128)]
        self.extra, self.channels = {}, 0
        if fmt in BMS:
            self.channels = P("new", g, fmt).geometry["staging_channels"]
            self.staging = [torch.full((slots, PAGE, self.channels), 5.0, **bf) for _ in range(2)]
            self.launch_rows = [torch.full((4096, self.channels), 7.0, **bf) for _ in range(2)]
        if fmt == "i4mr":
            from b12x.attention._shared.rht128 import rht128_sign_words, rht128_signs
            self.extra = {f"{k}_signs": rht128_sign_words(rht128_signs(256, i)).to("cuda", torch.int32)
                          for i, k in enumerate("kv")}
        rng = random.Random(seed)
        self.free = list(range(units))
        rng.shuffle(self.free)
        self.free_slots = list(range(slots))
        rng.shuffle(self.free_slots)

    @property
    def base(self):
        return "i4m" if self.fmt == "i4mr" else self.fmt

    def admit(self, capacity, length=0):
        seq = {"pages": [self.free.pop() for _ in range(-(-capacity // PAGE))], "slot": self.free_slots.pop(), "len": 0}
        if length:
            self.step([(seq, length)])
        return seq

    @staticmethod
    def record(seq, p):
        return seq["pages"][p // PAGE] * PAGE + p % PAGE

    def step(self, parts, spec=False, pad=0, slots=None, check=True):
        """One step over ``parts`` [(sequence, rows)]; ``pad`` masked rows follow. ``slots`` names other
        tail slots than the sequences' own. Sequences advance unless ``spec``."""
        torch, g = self.torch, self.g
        if self.fmt in BMS:  # A launch holds at most one page per staging slot.
            assert all(s["len"] % PAGE + n <= PAGE for s, n in parts)
        rows = []
        for i, (seq, n) in enumerate(parts):
            first, slot = len(rows), seq["slot"] if slots is None else slots[i]
            rows += [(p, self.record(seq, p), self.record(seq, p) // KPOOL if p % KPOOL == KPOOL - 1 else -1, slot, first)
                     for p in range(seq["len"], seq["len"] + n)]
        live = len(rows)
        rows += [(0, -1, -1, -1, live + i) for i in range(pad)]
        t = lambda v, dtype: torch.tensor(v, dtype=dtype, device="cuda")  # noqa: E731
        positions, records, pools, kda, first = (list(c) for c in zip(*rows))
        n = len(rows)
        rope = t([[p, p // 2, p // 3] for p in positions], torch.int32)
        block = t([[b, b // 2, b // 3] for b in (p - p % KPOOL for p in positions)], torch.int32)
        proj = (torch.randn((n, g.attn_in_width), generator=self.gen, device="cuda") * 2).bfloat16()
        self.replay.view(torch.int16).random_(-32768, 32767, generator=self.gen)
        before, others = self.tails.clone(), self.replay.clone()
        outs = []
        for i in range(2):
            out = dict(query=torch.full((n, g.heads, 256), 9.0, dtype=torch.bfloat16, device="cuda"),
                       gate=torch.full((n, g.heads * 256), 9.0, dtype=torch.bfloat16, device="cuda"),
                       index_q=torch.full((n, g.index_heads, 128), 9.0, dtype=torch.bfloat16, device="cuda"))
            outs.append(out)
            values = dict(zip(("q_norm", "k_norm", "iq_norm", "ik_norm"), self.norms), proj=proj, rope_positions=rope,
                          block_rope_positions=block, positions=t(positions, torch.int64), kv_slots=t(records, torch.int64),
                          pool_slots=t(pools, torch.int64), state_slots=t(kda, torch.int32), seq_first=t(first, torch.int32),
                          kv_cache=self.kv[i], index_cache=self.index[i], token_keys=self.token_keys,
                          tails=self.tails[self.LAYER], replay=self.replay[self.LAYER],
                          live_rows_ptr=t([live], torch.int32), **out, **self.extra)
            scalars = dict(rows=n, spec=int(spec))
            if self.channels:
                values |= dict(staging=self.staging[i], staging_slots=t(kda, torch.int32), launch_rows=self.launch_rows[i])
                scalars |= dict(staging_slot_stride=PAGE * self.channels, launch_rows_stride=0 if n <= 64 else self.channels)
            program = P(("old", "new")[i], g, self.fmt, **({"live_rows": True} if self.live else {}))
            program.launch(*[values[o.name] for o in program.operands], scalars=[scalars[s.name] for s in program.scalars])
        torch.cuda.synchronize()
        same = lambda a, b: torch.equal(a.view(torch.uint8), b.view(torch.uint8))  # noqa: E731
        for name in outs[0]:
            assert same(*(o[name] for o in outs)), name
        assert same(*self.kv), "K/V records"
        written = sorted({r for _, r, _, _, _ in rows[:live] if r >= 0})
        size = g.kv_record_bytes(self.base)
        if self.fmt == "fp8" and written and size > 2 * g.kv_heads * (g.head_dim + 4):
            # One KV head's padded FP8 record: the writer zeroes the pad over the dirty cache.
            pad = self.kv[1].view(-1)[: len(self.kv[1].view(-1)) // size * size].view(-1, size)
            pad = pad[torch.tensor(written, device="cuda"), 2 * g.kv_heads * (g.head_dim + 4):]
            assert not pad.any(), "FP8 record pad"
        assert same(*self.index), "block keys"
        if self.channels:
            assert same(*self.staging) and same(*self.launch_rows), "BMS staging"
        raw = proj[:live, -128:]
        changed = {s for _, _, _, s, _ in rows[:live]}
        for layer in range(self.LAYERS):
            for slot in range(self.slots):
                if spec or layer != self.LAYER or slot not in changed:
                    assert torch.equal(self.tails[layer, slot], before[layer, slot]), (layer, slot)
            if layer != self.LAYER or not spec:
                assert same(self.replay[layer], others[layer]), "a plain step touched the record"
        if spec:
            assert same(self.replay[self.LAYER, :live], raw) and same(self.replay[self.LAYER, live:],
                                                                      others[self.LAYER, live:])
        else:
            for i, (seq, rows_) in enumerate(parts):
                seq["len"] += rows_
                if check:
                    self.check(seq, seq["slot"] if slots is None else slots[i])
        return outs

    def check(self, seq, slot=None):
        torch = self.torch
        n = seq["len"] % KPOOL
        tail = self.tails[self.LAYER, seq["slot"] if slot is None else slot]
        assert tail[:16].view(torch.int32).tolist() == [n, 0, 0, 0], seq["len"]
        rows = tail[16:].view(torch.int16).view(3, 128)
        for e in range(3):
            if e < n:
                at = self.record(seq, seq["len"] - n + e)
                assert torch.equal(rows[e], self.token_keys[at].view(torch.int16)), (seq["len"], e)
            else:
                assert not rows[e].any(), (seq["len"], e)

    def commit(self, parts, keeps, skip=()):
        torch = self.torch
        slots, firsts, f = [], [], 0
        for i, (seq, n) in enumerate(parts):
            slots.append(-1 if i in skip else seq["slot"])
            firsts.append(f)
            f += n
        tables = torch.tensor([slots, firsts, list(keeps)], dtype=torch.int32, device="cuda")
        before = self.tails.clone()
        P("commit", self.g, replay_rows=self.replay_rows).launch(
            self.tails, self.replay, tables, scalars=(len(parts), self.LAYERS, self.slots))
        torch.cuda.synchronize()
        for i, ((seq, _), keep) in enumerate(zip(parts, keeps)):
            if i in skip:
                assert torch.equal(self.tails[:, seq["slot"]], before[:, seq["slot"]])
                continue
            seq["len"] += keep
            self.check(seq)


@pytest.mark.parametrize("g,fmt", FORMATS)
def test_prefill_chunks_end_at_every_position_mod_4(g, fmt):
    world = World(g, fmt, seed=1)
    seq = world.admit(900)
    chunks = [1, 2, 3, 4, 5, 6, 7, 36, 64, 61, 3, 1, 1, 1, 2, 3, 56] if fmt in BMS else \
        [1, 2, 3, 70, 129, 257, 255, 3, 2, 1, 1, 64, 63]
    for n in chunks:
        world.step([(seq, n)])
    assert seq["len"] == sum(chunks)


@pytest.mark.parametrize("g,fmt", FORMATS)
def test_speculative_steps_keep_every_count_at_every_remainder(g, fmt):
    for rows in (1, 3, 6):
        for keep in range(rows + 1):
            world = World(g, fmt, seed=10 + keep)
            seqs = [world.admit(300, 12 + r) for r in range(4)]
            parts = [(seq, rows) for seq in seqs]
            world.step(parts, spec=True)
            world.commit(parts, [keep] * 4)
            # The next steps read the committed tails.
            world.step([(seq, 1 + i % 3) for i, seq in enumerate(seqs)])
            world.step([(seq, 4) for seq in seqs])


@pytest.mark.parametrize("live", [False, True])
def test_rounds_of_several_sequences_with_padded_rows(live):
    g = QWEN38_FLASH_NEXT
    world = World(g, "fp8", seed=5, live=live)
    seqs = [world.admit(500, 200 + r) for r in range(6)]
    rng = random.Random(6)
    for _ in range(25):
        parts = [(seq, rng.randint(1, 8)) for seq in seqs if rng.random() < 0.8] or [(seqs[0], 1)]
        pad = rng.randint(0, 64 - sum(n for _, n in parts))
        world.step(parts, spec=True, pad=pad)
        skip = {i for i in range(len(parts)) if rng.random() < 0.2}
        world.commit(parts, [rng.randint(0, n) for _, n in parts], skip)
        world.step([(seq, rng.randint(1, 3)) for seq in seqs], pad=rng.randint(0, 20))


def test_wide_verify_records_128_rows():
    world = World(QWEN4_MOE, seed=7, units=128, replay_rows=128)
    seqs = [world.admit(400, 30 + r) for r in range(16)]
    parts = [(seq, 8) for seq in seqs]
    world.step(parts, spec=True)
    world.commit(parts, [i % 9 for i in range(16)])
    world.step([(seq, 5) for seq in seqs])


@pytest.mark.parametrize("pending", [1, 2, 3, 4, 5])
def test_discarded_drafts_advance_only_the_copied_tails(pending):
    """The drafter: a plain step over canonical rows, a copy of the tails to the upper half of the
    slots, then draft rows over the copies. The canonical tails stay; the next canonical step over the
    same positions pools the same keys as if no draft had run."""
    world = World(QWEN38_FLASH_NEXT, seed=20 + pending, slots=8)
    world.free_slots = [0, 1, 2, 3]
    seqs = [world.admit(300, 20 + r) for r in range(4)]
    for _ in range(4):
        world.step([(seq, pending) for seq in seqs])
        world.tails[world.LAYER, 4:] = world.tails[world.LAYER, :4]
        canonical = world.tails[world.LAYER, :4].clone()
        lengths = [seq["len"] for seq in seqs]
        for _ in range(6):
            world.step([(seq, 1) for seq in seqs], slots=[seq["slot"] + 4 for seq in seqs])
        assert world.torch.equal(world.tails[world.LAYER, :4], canonical)
        for seq, length in zip(seqs, lengths):
            seq["len"] = length


def test_a_copied_tail_resumes_in_the_middle_of_a_block():
    """What a prefix mark or a host snapshot does: the tail travels with the slot's other state."""
    world = World(QWEN38_FLASH_NEXT, seed=30)
    for r in range(8):
        seq = world.admit(200, 120 + r)
        mark = world.tails[world.LAYER, seq["slot"]].clone()
        world.step([(seq, 7)])
        world.tails[world.LAYER, seq["slot"]] = mark
        seq["len"] = 120 + r
        world.step([(seq, 5)])
