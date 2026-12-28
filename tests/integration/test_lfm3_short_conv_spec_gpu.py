"""GPU oracle for the speculative LFM3 short-convolution pair against ``lfm3_short_conv``."""
from __future__ import annotations

import pytest
import torch

from b12x.integration.cuteafd import lfm3


def _has_sm12x_gpu() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12


def _call(prog, *args):
    n_ops = len(prog.operands)
    assert len(args) == n_ops + len(prog.scalars)
    prog.launch(*args[:n_ops], scalars=args[n_ops:])


def _same(a, b, what):
    assert torch.equal(a.view(torch.uint16), b.view(torch.uint16)), what


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("channels", (2048, 1024))
def test_spec_step_and_commit_match_the_rows_kept(channels):
    """Three requests verify 16, 16 and 1 rows in one step. For every kept count the outputs are
    the plain program's bits, the history is untouched until the commit, and after it every slot
    holds what the plain program leaves when it runs only the kept rows."""
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(15310 + channels)
    base = lfm3.compile_short_conv(channels=channels, max_rows=64)
    spec = lfm3.compile_short_conv_spec(channels=channels, max_rows=64)
    spec_live = lfm3.compile_short_conv_spec(channels=channels, max_rows=64, live_rows=True)
    commit = lfm3.compile_short_conv_commit(channels=channels)
    stride = 7 * channels
    weight = (torch.randn(channels, 7, generator=gen) * 0.3).bfloat16().to(device)
    hist0 = (torch.randn(12, 7, channels, generator=gen) * 0.4).bfloat16().to(device)
    segments = [(0, 16, 3), (16, 16, 9), (32, 1, 5)]  # first row, rows, slot
    rows = 33
    proj = (torch.randn(rows, 3, channels, generator=gen) * 0.6).bfloat16().to(device)
    first = torch.empty(rows, dtype=torch.int32, device=device)
    slots = torch.empty(rows, dtype=torch.int32, device=device)
    for start, count, slot in segments:
        first[start:start + count], slots[start:start + count] = start, slot

    ref_hist = hist0.clone()
    ref_out = torch.empty(rows, channels, dtype=torch.bfloat16, device=device)
    _call(base, proj, weight, ref_hist, first, slots, ref_out, rows, stride)

    hist = hist0.clone()
    out = torch.empty_like(ref_out)
    replay = torch.zeros(64, channels, dtype=torch.bfloat16, device=device)
    _call(spec, proj, weight, hist, first, slots, out, replay, rows, stride)
    _same(out, ref_out, "speculative outputs")
    _same(hist, hist0, "history before the commit")
    gated = (proj[:, 0].float() * proj[:, 2].float()).bfloat16()
    _same(replay[:rows], gated, "replay record")

    # The live-rows twin stores nothing past the live count.
    live = torch.tensor([17], dtype=torch.int32, device=device)
    hist_l, out_l, replay_l = hist0.clone(), torch.zeros_like(ref_out), torch.zeros_like(replay)
    _call(spec_live, proj, weight, hist_l, first, slots, out_l, replay_l, live, rows, stride)
    _same(out_l[:17], ref_out[:17], "live outputs")
    _same(replay_l[:17], gated[:17], "live replay")
    # CUDA has no `any` for uint16.
    assert not torch.count_nonzero(out_l[17:].view(torch.int16)) and not torch.count_nonzero(replay_l[17:].view(torch.int16))
    _same(hist_l, hist0, "live history")

    # Unequal counts in the two 16-row segments, on both sides of the seven taps: swapped indices would show.
    cases = [[min(keep, count) for _, count, _ in segments] for keep in range(0, 17)] + [[2, 13, 0]]
    for kept in cases:
        keep = tuple(kept)
        tables = torch.tensor([[slot for _, _, slot in segments], [start for start, _, _ in segments], kept],
                              dtype=torch.int32, device=device)
        got = hist0.clone()
        _call(commit, got, replay, tables, len(segments), stride)
        want = hist0.clone()
        picked = [r for (start, _, _), k in zip(segments, kept) for r in range(start, start + k)]
        if picked:
            index = torch.tensor(picked, device=device)
            # `first` stays the segment's own first row among the rows picked.
            new_first = torch.tensor([picked.index(int(first[r])) for r in picked], dtype=torch.int32, device=device)
            scratch = torch.empty(len(picked), channels, dtype=torch.bfloat16, device=device)
            _call(base, proj[index].contiguous(), weight, want, new_first, slots[index].contiguous(), scratch,
                  len(picked), stride)
            _same(scratch, ref_out[index], f"kept outputs keep={keep}")
        _same(got, want, f"history keep={keep}")
    # A skipped sequence (slot -1) and a zero count leave the history alone.
    tables = torch.tensor([[-1, 9], [0, 16], [16, 0]], dtype=torch.int32, device=device)
    got = hist0.clone()
    _call(commit, got, replay, tables, 2, stride)
    _same(got, hist0, "skipped commit")
