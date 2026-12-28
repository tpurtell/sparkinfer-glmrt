"""#1537: the ragged map of the slot ABI on the CPU (no GPU, no compile).

``ragged_map_words`` against an independent recount, the refusals, and the TP share rule of FORMAT-3b."""
from __future__ import annotations

import random

import pytest

from b12x.moe._shared.kernels.w4a16 import fitq2_slots as fs
from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import (
    A8R_RAGGED_MASK,
    A8R_RAGGED_MAX_OFFSET,
    A8R_RAGGED_SHIFT,
)

BITS = 9


def _rows(k, fc1, fc2, gated):
    rows = []
    for name, slots in (("gate", fc1), ("up", fc1), ("down", fc2)):
        if name == "gate" and not gated:
            rows.append([-1] * len(fc1))
            continue
        seen, row = [0] * k, []
        for s in slots:
            row.append((s << BITS) | seen[s])
            seen[s] += 1
        rows.append(row)
    return rows


def _counts(k, fc1, fc2, gated):
    return [((fc1.count(s) if gated else 0), fc1.count(s), fc2.count(s)) for s in range(k)]


def _recount(fc1, fc2, n, gated):
    """Independent of the code under test: walk the experts in id order (= slot-local order here)."""
    E, k = len(n), max(fc1 + fc2) + 1
    gate_total = [sum(n[e] for e in range(E) if fc1[e] == s) for s in range(k)]
    out = [[None] * E for _ in range(3)]
    for e in range(E):
        before1 = sum(n[j] for j in range(e) if fc1[j] == fc1[e])
        before2 = sum(n[j] for j in range(e) if fc2[j] == fc2[e])
        out[0][e] = (before1, n[e]) if gated else (0, 0)
        out[1][e] = (before1 + (gate_total[fc1[e]] if gated else 0), n[e])
        out[2][e] = (before2, n[e])
    return out


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_words_match_an_independent_recount(gated, seed):
    rng = random.Random(1537 + seed)
    E, k, mb = 64, rng.randint(1, 4), 56
    fc1 = [rng.randrange(k) for _ in range(E)]
    fc2 = [rng.randrange(k) for _ in range(E)]
    fc1[:k], fc2[:k] = range(k), range(k)
    n = [rng.choice([0, 1, mb, rng.randint(0, mb)]) for _ in range(E)]
    words, regions = fs.ragged_map_words(_rows(k, fc1, fc2, gated), _counts(k, fc1, fc2, gated), n, gated=gated,
                                         descriptor_bits=BITS, max_blocks=mb)
    assert len(words) == 3 * E and all(0 <= w < 2 ** 31 for w in words)
    want = _recount(fc1, fc2, n, gated)
    for row in range(3):
        for e in range(E):
            w = words[row * E + e]
            assert (w >> A8R_RAGGED_SHIFT, w & A8R_RAGGED_MASK) == want[row][e], (row, e)
    for s in range(k):
        fc1_blocks = sum(n[e] for e in range(E) if fc1[e] == s)
        assert regions[s] == ((2 if gated else 1) * fc1_blocks, sum(n[e] for e in range(E) if fc2[e] == s))


def test_expert_without_a_block_shares_its_offset_with_the_next():
    fc = [0] * 4
    words, regions = fs.ragged_map_words(_rows(1, fc, fc, False), _counts(1, fc, fc, False), [3, 0, 2, 0],
                                         gated=False, descriptor_bits=BITS, max_blocks=8)
    up = [(w >> A8R_RAGGED_SHIFT, w & A8R_RAGGED_MASK) for w in words[4:8]]
    assert up == [(0, 3), (3, 0), (3, 2), (5, 0)] and words[:4] == [0] * 4 and regions == [(5, 5)]


def test_local_order_is_the_descriptors_not_the_expert_ids():
    """Offsets follow the slot-local index, whatever expert id carries it."""
    rows = [[-1] * 3, [2, 0, 1], [1, 2, 0]]
    words, _ = fs.ragged_map_words(rows, [(0, 3, 3)], [4, 5, 6], gated=False, descriptor_bits=BITS, max_blocks=8)
    assert [w >> A8R_RAGGED_SHIFT for w in words[3:6]] == [5 + 6, 0, 5]      # locals 2, 0, 1
    assert [w >> A8R_RAGGED_SHIFT for w in words[6:9]] == [6, 6 + 4, 0]      # locals 1, 2, 0


@pytest.mark.parametrize("bad", [-1, 9, 1.5, True, None])
def test_refuses_a_count_outside_the_layer(bad):
    fc = [0, 0]
    with pytest.raises((ValueError, TypeError)):
        fs.ragged_map_words(_rows(1, fc, fc, True), _counts(1, fc, fc, True), [1, bad], gated=True,
                            descriptor_bits=BITS, max_blocks=8)


def test_refuses_offsets_and_layers_beyond_the_word():
    fc = [0] * 512
    rows, counts = _rows(1, fc, fc, True), _counts(1, fc, fc, True)
    mb = A8R_RAGGED_MASK
    with pytest.raises(ValueError, match="starts"):      # 2 planes x 512 x 4095 blocks > 2^19 - 1
        fs.ragged_map_words(rows, counts, [mb] * 512, gated=True, descriptor_bits=BITS, max_blocks=mb)
    with pytest.raises(ValueError, match="blocks per expert"):
        fs.ragged_map_words(rows, counts, [1] * 512, gated=True, descriptor_bits=BITS, max_blocks=mb + 1)
    assert 2 * 512 * 56 <= A8R_RAGGED_MAX_OFFSET         # NemoChonk-Flash, gated or not, fits


def test_tp_share_rule_sums_and_differs_by_at_most_one():
    """FORMAT-3b section 4 (the tests' own copy of the rule): shares sum to the whole and differ by at most one."""
    for tp in (1, 2, 3, 4, 6, 8):
        for e in range(16):
            for n in range(0, 57):
                local = [n // tp + (1 if (r - e) % tp < n % tp else 0) for r in range(tp)]
                assert sum(local) == n and max(local) - min(local) <= 1
