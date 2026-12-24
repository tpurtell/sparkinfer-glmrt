"""GLM 5.4 loop programs vs their Torch references.

The attention cases run ``glm54_loop_indices`` and the sparse MLA program at ``GLM54_LOOP`` over
one record pool that holds both banks, against a reference that never sees slots or pages: it
masks two banks addressed by position and takes one softmax over the concatenated logits.
"""
from __future__ import annotations

from functools import lru_cache

import pytest
import torch

from b12x.integration.cuteafd._common import GLM53, GLM54, GLM54_LOOP

from .._lib import glm54_reference as ref
from ..conftest import require_b12x

KV = ["fp8", "bf16", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "i4m:bf16", "i4m:i8"]


# ---------------------------------------------------------------- references and geometry (CPU)

def test_geometry_is_glm53_plus_hadamard_and_window():
    from b12x.integration.cuteafd import glm_attention, glm_sparse_mla

    assert (GLM54.sparse_topk, GLM54_LOOP.sparse_topk) == (2048, 2176)
    for field in GLM53.__dataclass_fields__:
        if field != "name":
            assert getattr(GLM54, field) == getattr(GLM53, field) == getattr(GLM54_LOOP, field), field
    assert glm_attention._index_post(GLM54).hadamard and not glm_attention._index_post(GLM53).hadamard
    assert glm_sparse_mla._topk(GLM54_LOOP) == 2176


def test_loop_indices_refuse_a_geometry_without_a_window():
    from b12x.integration.cuteafd.glm54 import compile_glm54_loop_indices_aot

    with pytest.raises(ValueError, match="loop window"):
        compile_glm54_loop_indices_aot(GLM54)


def test_mrope_axes_order():
    assert ref.mrope_axes().tolist() == [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    assert ref.mrope_axes().bincount().tolist() == [8, 12, 12]


def test_reference_hadamard_is_the_orthonormal_natural_order_matrix():
    matrix = torch.tensor([[(-1.0) ** bin(i & j).count("1") for j in range(128)] for i in range(128)])
    x = torch.randint(-64, 64, (9, 128)).float()
    assert torch.equal(ref.hadamard128(x), ref.bf16(x @ matrix * torch.tensor(128.0 ** -0.5)))


@pytest.mark.parametrize("rows", [1, 8, 64, 128, 2048, 4096])
def test_ring_width_keeps_the_window_of_every_possible_continuation(rows):
    """``rows`` uncommitted entries written at c.. never recycle a page that a continuation at
    any accepted length still reads; one column less would."""
    width = -(-(127 + rows) // 64) + 1

    def survives(width):
        for committed in range(256, 320):
            newest = (committed + rows - 1) // 64
            for accepted in (0, 1, rows):
                oldest = (committed + accepted - 127) // 64
                if newest - oldest >= width:
                    return False
        return True

    assert survives(width)
    assert not survives(width - 1)


# ---------------------------------------------------------------- programs

@lru_cache(maxsize=None)
def _program(kind, **kw):
    from b12x.integration.cuteafd import context_split, glm54, glm_attention, glm_sparse_mla

    return {"mrope": glm54.compile_glm54_mrope_rows_aot,
            "boundary": glm54.compile_glm54_loop_boundary_aot,
            "indices": glm54.compile_glm54_loop_indices_aot,
            "index_post": lambda **k: glm_attention.compile_glm_attention_stage_aot(GLM54, stage="index_post", **k),
            "mla": lambda **k: glm_sparse_mla.compile_glm_sparse_mla_aot(GLM54_LOOP, **k),
            "one_bank": lambda **k: glm_sparse_mla.compile_glm_sparse_mla_aot(GLM54, **k),
            "partial": lambda **k: context_split.compile_sparse_mla_partial_aot(GLM54_LOOP, **k),
            "combine": context_split.compile_lse_combine2_aot}[kind](**kw)


def _live(rows, live):
    return (torch.tensor([rows], dtype=torch.int32, device="cuda"),) if live else ()


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("rows", [1, 7, 8, 9, 64, 129])
def test_mrope_rows(rows, live):
    require_b12x()
    gen, limit = torch.Generator().manual_seed(rows), 4096
    table, axes = ref.cos_sin_table(limit), ref.mrope_axes()
    at = torch.randint(0, limit, (rows, 3), generator=gen, dtype=torch.int32)
    at[0] = torch.tensor([3, 1021, 77])
    capacity = rows + 5
    padded = torch.cat((at, torch.full((5, 3), 1 << 30, dtype=torch.int32))).cuda()
    out = torch.full((capacity, 64), 9.0, device="cuda")
    _program("mrope", live_rows=live).launch(padded, axes.cuda(), table.cuda(), out, *_live(rows, live),
                                             scalars=(capacity if live else rows,))
    torch.cuda.synchronize()
    assert torch.equal(out[:rows].cpu(), ref.mrope_rows(at, axes, table))
    assert (out[rows:] == 9.0).all()


def test_mrope_rows_text_equals_the_1d_table():
    require_b12x()
    table = ref.cos_sin_table(1 << 16)
    at = torch.randint(0, 1 << 16, (512,), dtype=torch.int32)
    out = torch.empty((512, 64), device="cuda")
    _program("mrope").launch(at[:, None].expand(-1, 3).contiguous().cuda(), ref.mrope_axes().cuda(), table.cuda(),
                             out, scalars=(512,))
    torch.cuda.synchronize()
    assert torch.equal(out.cpu().view(torch.int32), table[at.long()].view(torch.int32))


def _boundary_inputs(rows, seed=1):
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape, scale=1.0: (torch.randn(shape, generator=gen) * scale).bfloat16()
    magnitude = torch.logspace(-4, 1.5, rows)[:, None]
    h = GLM54.hidden
    return dict(residual=(rand(rows, h).float() * magnitude).bfloat16(), delta0=rand(rows, h, scale=.3),
                delta1=rand(rows, h, scale=.3), cycle_input=(rand(rows, h).float() * magnitude).bfloat16(),
                beta=torch.rand(rows, generator=gen).bfloat16(), gate_w=rand(h, scale=.02),
                gate_b=torch.tensor([-0.4], dtype=torch.bfloat16))


def _run_boundary(host, deltas, phase, *, head_split=False, live=False, rows=None):
    device = {k: v.clone().cuda() for k, v in host.items()}
    capacity = len(host["beta"])
    rows = capacity if rows is None else rows
    _program("boundary", head_split=head_split, live_rows=live).launch(
        *device.values(), *_live(rows, live), scalars=(capacity if live else rows, deltas, phase))
    torch.cuda.synchronize()
    return {k: v.cpu() for k, v in device.items()}


@pytest.mark.parametrize("head_split", [False, True])
@pytest.mark.parametrize("phase", [0, 1, 2])
@pytest.mark.parametrize("deltas", [0, 1, 2])
def test_loop_boundary(deltas, phase, head_split):
    require_b12x()
    host = _boundary_inputs(65)
    got = _run_boundary(host, deltas, phase, head_split=head_split)
    x = ref.merge_residual(host["residual"], host["delta0"], host["delta1"], deltas, head_split)
    if phase:
        x = ref.blend(x, host["cycle_input"], host["beta"])
    assert torch.equal(got["residual"].float(), x)
    if phase == 2:
        assert torch.equal(got["cycle_input"], host["cycle_input"]) and torch.equal(got["beta"], host["beta"])
    else:
        assert torch.equal(got["cycle_input"].float(), x)
        logit = ref.gate_logit(x, host["gate_w"], host["gate_b"])
        near = ref.beta_candidates(logit)
        assert (near == got["beta"]).any(0).all()
        assert (near[0] == got["beta"]).float().mean() > 0.9
    for name in ("delta0", "delta1", "gate_w", "gate_b"):
        assert torch.equal(got[name], host[name])


def test_loop_boundary_rows_are_independent_of_the_batch():
    require_b12x()
    host = _boundary_inputs(64)
    whole = _run_boundary(host, 2, 1)
    shared = ("gate_w", "gate_b")
    for rows in (1, 3, 17):
        part = {k: v if k in shared else v[:rows] for k, v in host.items()}
        got = _run_boundary(part, 2, 1)
        live = _run_boundary(host, 2, 1, live=True, rows=rows)
        for k in ("residual", "cycle_input", "beta"):
            assert torch.equal(got[k], whole[k][:rows]), (rows, k)
            assert torch.equal(live[k][:rows], whole[k][:rows]) and torch.equal(live[k][rows:], host[k][rows:])


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("width,stride", [(4, 0), (35, 0), (5, 8)])
def test_loop_indices(width, stride, live):
    require_b12x()
    gen = torch.Generator().manual_seed(width)
    positions = torch.tensor([0, 1, 63, 64, 126, 127, 128, 191, 192, 200, 4095, 99_999, (1 << 33) + 77])
    rows = len(positions)
    topk = torch.randint(0, 1 << 20, (rows, 2048), generator=gen, dtype=torch.int32)
    lengths = torch.randint(0, 2049, (rows,), generator=gen, dtype=torch.int32)
    lengths[:6] = torch.tensor([1, 2, 2048, -5, 2049, -(1 << 31)], dtype=torch.int32)  # the kernel limits them to [0, K]
    tables = torch.full((rows if stride else 1, max(stride, width)), -7, dtype=torch.int32)
    tables[:, :width] = torch.randint(0, 1 << 25, (len(tables), width), generator=gen, dtype=torch.int32)
    tables[:, 1] = -1  # held by the other GPU
    capacity = rows + 3
    pad = lambda t, value: torch.cat((t, torch.full((3, *t.shape[1:]), value, dtype=t.dtype))).cuda()
    out = torch.full((capacity, 2176), 5, dtype=torch.int32, device="cuda")
    total = torch.full((capacity,), 5, dtype=torch.int32, device="cuda")
    _program("indices", live_rows=live).launch(
        pad(topk, -9), pad(lengths, 2048), pad(positions, -1), pad(tables, -9) if stride else tables.cuda(), out,
        total, *_live(rows, live), scalars=(capacity if live else rows, width, stride))
    torch.cuda.synchronize()
    want, want_total = ref.loop_indices(topk, lengths, positions, [t[:width] for t in tables])
    assert torch.equal(out[:rows].cpu(), want) and torch.equal(total[:rows].cpu(), want_total)
    assert (out[rows:] == 5).all() and (total[rows:] == 5).all()


@pytest.mark.parametrize("width,stride,reason", [
    (0, 0, "table_width must be positive, not 0"), (-3, 0, "table_width must be positive, not -3"),
    (5, 4, "0 or at least table_width 5, not 4"), (5, -5, "0 or at least table_width 5, not -5")])
def test_loop_indices_refuses_a_table_it_would_read_past(width, stride, reason):
    from b12x.integration.cuteafd.glm54 import _check_window_table

    for good in ((1, 5, 0), (64, 5, 5), (64, 4, 9)):
        _check_window_table(good)
    with pytest.raises(ValueError, match=reason):
        _check_window_table((1, width, stride))


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("width,stride", [(5, 4), (0, 0)])
def test_loop_indices_launch_stops_before_an_invalid_table(width, stride, live):
    """Stride 4 at width 5: position 256 of the last of 3 rows would read entry 12 of the 12 there are."""
    require_b12x()
    rows, out = 3, torch.full((3, 2176), 5, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="table_stride" if width else "table_width"):
        _program("indices", live_rows=live).launch(
            torch.zeros(rows, 2048, dtype=torch.int32, device="cuda"), torch.zeros(rows, dtype=torch.int32, device="cuda"),
            torch.tensor([0, 128, 256], device="cuda"), torch.zeros(12, dtype=torch.int32, device="cuda"), out,
            torch.zeros(rows, dtype=torch.int32, device="cuda"), *_live(rows, live), scalars=(rows, width, stride))
    torch.cuda.synchronize()
    assert (out == 5).all()


@pytest.mark.parametrize("live", [False, True])
def test_index_post_applies_the_hadamard_step(live):
    require_b12x()
    rows, heads, gen = 9, GLM54.index_heads, torch.Generator().manual_seed(14)
    iq = torch.randn(rows, heads, 128, generator=gen).bfloat16()
    kw = torch.randn(rows, 128 + heads, generator=gen).bfloat16()
    k_weight, k_bias = torch.randn(128, generator=gen).bfloat16(), torch.randn(128, generator=gen).bfloat16()
    table = ref.cos_sin_table(4096)
    at = torch.randint(0, 4096, (rows, 3), generator=gen, dtype=torch.int32)
    rope = ref.mrope_rows(at, ref.mrope_axes(), table)
    page_bytes, high = 64 * 132, 2 ** 31 // (64 * 132) + 3
    cache = torch.zeros((high + 1) * page_bytes, dtype=torch.uint8, device="cuda")
    codes = torch.empty(rows, heads, 128, dtype=torch.float8_e4m3fn, device="cuda")
    weights = torch.empty(rows, heads, device="cuda")
    _program("index_post", max_rows=64, live_rows=live).launch(
        iq.cuda(), kw.cuda(), torch.arange(rows).cuda(), (torch.arange(rows) + high * 64).cuda(), rope.cuda(),
        k_weight.cuda(), k_bias.cuda(), codes, weights, cache, *_live(rows, live), scalars=(rows,))
    torch.cuda.synchronize()
    want, scale = ref.e4m3(ref.hadamard128(ref.index_rotate(iq, rope)))
    assert torch.equal(codes.cpu().view(torch.uint8), want.view(torch.uint8))
    assert torch.equal(weights.cpu(), kw[:, 128:].float() * (heads ** -0.5 * 128.0 ** -0.5) * scale[..., 0])
    raw = kw[:, :128].float()
    mean = raw.mean(-1, keepdim=True)
    rstd = torch.rsqrt((raw - mean).pow(2).mean(-1, keepdim=True) + 1e-6)
    key = ref.bf16((raw - mean) * rstd * k_weight.float() + k_bias.float())
    want, scale = ref.e4m3(ref.hadamard128(ref.index_rotate(key, rope)))
    page = cache[high * page_bytes:].cpu()
    stored = page[:rows * 128].view(rows, 128).view(torch.float8_e4m3fn).float()
    # The key's FP32 LayerNorm sums are warp-reduced: allow one code step.
    got = stored * page[64 * 128:64 * 128 + rows * 4].view(torch.float32)[:, None]
    assert (got - want.float() * scale).abs().max() <= 32 * scale.max()
    assert ((got - want.float() * scale).abs() <= 1e-6).float().mean() > 0.95


# ---------------------------------------------------------------- attention over both banks

class Banks:
    """Two banks in one pool with scattered pages: ``count`` positions, or ``count_a`` of them in bank A."""

    def __init__(self, kv, *, count=4096, count_a=None, width=5, high=0, seed=3):
        gen = torch.Generator().manual_seed(seed)
        rand = lambda *shape: torch.randn(shape, generator=gen)
        self.count_a = count_a or count
        self.kv, self.width, pages = kv, width, self.count_a // 64
        # Cycle 1's records differ from cycle 0's at the same positions but point the same way.
        base = rand(max(count, self.count_a), 576) * 0.5
        records = []
        for held in (self.count_a, count):
            x = (base[:held] + rand(held, 576) * 0.25).bfloat16()
            records.append(ref.pack_pages(x[:, :512].contiguous(), x[:, 512:].contiguous(), kv))
        (raw_a, self.a), (raw_b, self.b) = records
        order = torch.randperm(pages + width + 3, generator=gen) + high
        self.page_a, self.window = order[:pages], order[pages:pages + width]
        self.pool = torch.full((int(order.max()) + 1, raw_a.shape[1]), 0xFF, dtype=torch.uint8, device="cuda")
        self.pool[self.page_a.cuda()] = raw_a.cuda()
        self.raw_b = raw_b
        self.gen = gen

    def ring(self, newest, pages=None):
        """The window pages after every position up to ``newest`` was written, or only the last ``pages`` of them."""
        for logical in range(max(0, newest // 64 - (pages or self.width) + 1), newest // 64 + 1):
            self.pool[int(self.window[logical % self.width])] = self.raw_b[logical].cuda()

    def picks(self, position):
        """Top-k stand-in: sorted, and always overlapping the window."""
        if position < 2048:
            return torch.arange(position + 1)
        last = min(position, self.count_a - 1)
        old = torch.randperm(last - 63, generator=self.gen)[:2048 - 64]
        return torch.cat((old, torch.arange(last - 63, last + 1))).sort().values

    def topk(self, positions):
        picks = [self.picks(p) for p in positions]
        slots = torch.full((len(picks), 2048), -1, dtype=torch.int32)
        for r, at in enumerate(picks):
            slots[r, :len(at)] = (self.page_a[at // 64] * 64 + at % 64).int()
        return picks, slots.cuda(), torch.tensor([len(p) for p in picks], dtype=torch.int32, device="cuda")


def _indices(topk, lengths, positions, window):
    out = torch.empty((len(topk), 2176), dtype=torch.int32, device="cuda")
    total = torch.empty(len(topk), dtype=torch.int32, device="cuda")
    _program("indices").launch(topk, lengths, torch.tensor(positions).cuda(), window.int().cuda(), out, total,
                               scalars=(len(topk), len(window), 0))
    return out, total


def _attend(q, pool, indices, lengths, kv, route="decode", kind="mla", **precision):
    program = _program(kind, route=route, max_rows=64, kv_cache=kv, **precision)
    out = torch.full((len(q), 64, 512), float("nan"), dtype=torch.bfloat16, device="cuda")
    scratch = torch.empty(program.scratch_bytes(64)["scratch"], dtype=torch.uint8, device="cuda")
    program.launch(q, pool, indices, lengths, out, scratch, scalars=(len(q), 64) if route == "decode" else (len(q),))
    torch.cuda.synchronize()
    return out


def _limit(kv):
    """Relative error against FP32 on the stored records. FP8 records are attended in 8 bits: GLM 5.3's
    own bar for that, a cosine of 0.9999."""
    return 0.0141 if kv == "fp8" else 0.008


def _error(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


@pytest.mark.parametrize("route", ["decode", "prefill"])
@pytest.mark.parametrize("kv", KV)
def test_loop_attention_is_one_softmax_over_both_banks(kv, route):
    require_b12x()
    banks = Banks(kv)
    # One ring state serves the first five rows; the short windows need the ring at its start.
    for positions in ([4095, 4094, 4065, 4033, 4032], [0, 5, 63, 64, 126, 127, 128, 200]):
        banks.ring(max(positions))
        picks, topk, lengths = banks.topk(positions)
        indices, total = _indices(topk, lengths, positions, banks.window)
        q = (torch.randn(len(positions), 64, 576, generator=banks.gen) * 0.3).bfloat16().cuda()
        got = _attend(q, banks.pool, indices, total, kv, route)
        want = torch.stack([ref.two_bank_attention(q[r], banks.a.cuda(), banks.b.cuda(), picks[r].cuda(), p,
                                                   scale=GLM54.softmax_scale) for r, p in enumerate(positions)])
        error = _error(got, want)
        once = torch.stack([ref.two_bank_attention(q[r], banks.a.cuda(), banks.b.cuda(),
                                                   picks[r][picks[r] <= p - 128].cuda(), p,
                                                   scale=GLM54.softmax_scale) for r, p in enumerate(positions)])
        print(f"loop attention {route} {kv} {positions[0]}..: relative error {error:.6f}, "
              f"counting shared positions once {_error(got, once):.6f}")
        assert error < _limit(kv)
        assert _error(got, once) > 4 * error, "the case must tell double counting apart"


@pytest.mark.parametrize("route", ["decode", "prefill"])
@pytest.mark.parametrize("count_a,count_b", [(2560, 4096), (4096, 3072)])
@pytest.mark.parametrize("kv", KV)
def test_loop_attention_with_banks_of_different_length(kv, count_a, count_b, route):
    """The window as a prefix hit restores it: only the three pages of its last 128 rows, NaN in every other."""
    require_b12x()
    banks, positions = Banks(kv, count=count_b, count_a=count_a), [count_b - 1, count_b - 2, count_b - 40]
    banks.ring(positions[0], pages=3)
    picks, topk, lengths = banks.topk(positions)
    indices, total = _indices(topk, lengths, positions, banks.window)
    q = (torch.randn(len(positions), 64, 576, generator=banks.gen) * 0.3).bfloat16().cuda()
    want = torch.stack([ref.two_bank_attention(q[r], banks.a.cuda(), banks.b.cuda(), picks[r].cuda(), p,
                                               scale=GLM54.softmax_scale) for r, p in enumerate(positions)])
    error = _error(_attend(q, banks.pool, indices, total, kv, route), want)
    print(f"loop attention {route} {kv} banks of {count_a} and {count_b} rows: relative error {error:.6f}")
    assert error < _limit(kv)


@pytest.mark.parametrize("route", ["decode", "prefill"])
def test_fp8_error_is_the_8_bit_arithmetic_and_not_the_second_bank(route):
    """GLM 5.3's width on the same data errs as much, and the same launch in 16 bits as little as the other records."""
    require_b12x()
    banks, positions = Banks("fp8"), [4095, 4094, 4065, 4033, 4032]
    banks.ring(max(positions))
    picks, topk, lengths = banks.topk(positions)
    indices, total = _indices(topk, lengths, positions, banks.window)
    q = (torch.randn(len(positions), 64, 576, generator=banks.gen) * 0.3).bfloat16().cuda()

    def want(window):
        return torch.stack([ref.two_bank_attention(q[r], banks.a.cuda(), banks.b.cuda(), picks[r].cuda(), p,
                                                   scale=GLM54.softmax_scale, window=window)
                            for r, p in enumerate(positions)])

    both = _error(_attend(q, banks.pool, indices, total, "fp8", route), want(128))
    one = _error(_attend(q, banks.pool, topk, lengths, "fp8", route, kind="one_bank"), want(0))
    wide = _error(_attend(q, banks.pool, indices, total, "fp8", route, precision="bf16"), want(128))
    print(f"fp8 records {route}: both banks {both:.6f}, one bank at GLM 5.3's width {one:.6f}, "
          f"both banks in 16 bits {wide:.6f}")
    assert both < 1.1 * one and wide < _limit("bf16")


@pytest.mark.parametrize("kv", KV)
def test_loop_attention_speculative_rows_equal_serial_decode(kv):
    """64 rows at consecutive positions after one ring write, then each alone, with the ring as
    serial decode leaves it."""
    require_b12x()
    banks = Banks(kv, width=4)
    first = 4096 - 64 - 5
    positions = list(range(first, first + 64))
    banks.ring(positions[-1])
    _, topk, lengths = banks.topk(positions)
    q = (torch.randn(64, 64, 576, generator=banks.gen) * 0.3).bfloat16().cuda()
    indices, total = _indices(topk, lengths, positions, banks.window)
    whole = _attend(q, banks.pool, indices, total, kv)
    for rows in (2, 3, 8, 9, 33):
        assert torch.equal(_attend(q[:rows], banks.pool, indices[:rows], total[:rows], kv), whole[:rows]), rows
    if not kv.startswith("i4m"):  # sealed pages hold whole pages only
        for logical in range(first // 64 - 1):
            banks.pool[int(banks.window[logical % 4])] = 0xFF
    for r in (0, 1, 31, 62, 63):
        if not kv.startswith("i4m"):
            banks.ring(positions[r])
        one, count = _indices(topk[r:r + 1], lengths[r:r + 1], positions[r:r + 1], banks.window)
        assert torch.equal(_attend(q[r:r + 1], banks.pool, one, count, kv), whole[r:r + 1]), r


@pytest.mark.parametrize("splits", [12, 34])
@pytest.mark.parametrize("kv", KV)
def test_loop_attention_across_two_gpus(kv, splits):
    """Pages split 1:3 between two cards (equal halves would hide a wrong LSE): each sees -1 for
    the other's window pages."""
    require_b12x()
    banks, positions = Banks(kv), [4095, 4001, 4060]
    banks.ring(4095)
    picks, topk, lengths = banks.topk(positions)
    q = (torch.randn(3, 64, 576, generator=banks.gen) * 0.3).bfloat16().cuda()
    want = torch.stack([ref.two_bank_attention(q[r], banks.a.cuda(), banks.b.cuda(), picks[r].cuda(), p,
                                               scale=GLM54.softmax_scale) for r, p in enumerate(positions)])
    for begin in (0, 32):
        program = _program("partial", max_rows=64, head_begin=begin, head_count=32, num_splits=splits, kv_cache=kv)
        scratch = torch.empty(program.scratch_bytes(64)["scratch"], dtype=torch.uint8, device="cuda")
        parts = []
        for rank in (0, 1):
            mine = torch.full_like(topk, -1)
            count = torch.empty_like(lengths)
            for r, at in enumerate(picks):
                keep = topk[r, :len(at)][((at // 64 % 4 > 0) == rank).cuda()]
                mine[r, :len(keep)], count[r] = keep, len(keep)
            window = torch.where((torch.arange(banks.width) % 4 > 0) == rank, banks.window, -1)
            indices, total = _indices(mine, count, positions, window)
            assert (indices == -1).any()
            out = torch.empty((3, 32, 512), dtype=torch.bfloat16, device="cuda")
            lse = torch.empty((3, 32), device="cuda")
            program.launch(q, banks.pool, indices, total, None, None, None, out, lse, scratch, scalars=(3,))
            for r in range(3):
                one, one_lse = torch.empty_like(out[:1]), torch.empty_like(lse[:1])
                program.launch(q[r:r + 1], banks.pool, indices[r:r + 1], total[r:r + 1], None, None, None, one,
                               one_lse, scratch, scalars=(1,))
                torch.cuda.synchronize()
                assert torch.equal(one[0], out[r]) and torch.equal(one_lse[0], lse[r])
            parts += [out, lse]
        both = torch.empty((3, 32, 512), dtype=torch.bfloat16, device="cuda")
        _program("combine", heads=32).launch(*parts, None, both, scalars=(3,))
        torch.cuda.synchronize()
        error = _error(both, want[:, begin:begin + 32])
        print(f"loop attention tp2 {kv} heads {begin}: relative error {error:.6f}")
        assert error < _limit(kv)


@pytest.mark.parametrize("kv", ["fp8", "i4m:i8"])
def test_loop_attention_far_apart_pages(kv):
    """Bank A at the pool's start, bank B past 2^31 bytes."""
    require_b12x()
    near, high = Banks(kv), 2 ** 31 // 20000 + 1
    near.ring(4095)
    positions = [4095, 4010]
    picks, topk, lengths = near.topk(positions)
    q = (torch.randn(2, 64, 576, generator=near.gen) * 0.3).bfloat16().cuda()
    want = _attend(q, near.pool, *_indices(topk, lengths, positions, near.window), kv)
    pool = torch.empty((high + near.width, near.pool.shape[1]), dtype=torch.uint8, device="cuda")
    assert high * pool.shape[1] > 2 ** 31
    pool[:len(near.pool)] = near.pool
    pool[near.window.cuda()] = 0xFF
    pool[high:] = near.pool[near.window.cuda()]
    got = _attend(q, pool, *_indices(topk, lengths, positions, torch.arange(near.width) + high), kv)
    assert torch.equal(got, want)
