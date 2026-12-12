"""SM12x GPU checks for #650 Inkling 2 Mini ``live_rows`` decode twins.

Each twin runs at a bucket with the header naming the live rows. Its live rows must be
bit-identical to the exact program at the live count, its padded output rows must keep a
poison sentinel (no store), persistent state (FIR history, residual arena, KV cache, replay
tape) must equal the exact program's, and one captured graph must replay correctly as the
header changes. Padded input rows carry NaN, and padded sequence metadata continues the last
live sequence into unused history and cache slots, so a twin that reads or commits a padded
row diverges from the exact program.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cutlass")

from ..conftest import require_b12x  # noqa: E402

BUCKETS = (1, 4, 8, 16, 32, 48, 64)
CAP = BUCKETS[-1]
H = 2304
KV = 1024
_INT_VIEW = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(_INT_VIEW[t.dtype]) if t.dtype in _INT_VIEW else t


def _equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _poison(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.int32, torch.int64, torch.uint8):
        return t.fill_(7 if t.dtype == torch.uint8 else -7)
    return t.fill_(float("nan"))


def _untouched(t: torch.Tensor) -> bool:
    if t.numel() == 0:
        return True
    if t.dtype in (torch.int32, torch.int64, torch.uint8):
        return bool((t == (7 if t.dtype == torch.uint8 else -7)).all())
    return bool(torch.isnan(t.float()).all())


def _lives(bucket: int) -> list[int]:
    return sorted({1, max(1, bucket // 2), max(1, bucket - 1), bucket})


@pytest.fixture(scope="module")
def device():
    return require_b12x()


class _Rand:
    def __init__(self, device, seed):
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def __call__(self, *shape, dtype=torch.float32, scale=1.0, shift=0.0):
        return (torch.randn(shape, generator=self.gen, device=self.device) * scale + shift).to(dtype)


# Operand descriptors. ``build(L, B)`` returns, in ABI order, one of:
#   ("in", exact, bucket)           read-only operand (bucket rows past L hold poison)
#   ("out", exact, bucket, axis)    row-indexed output, compared on rows < L, untouched past
#   ("state", exact, bucket)        persistent state, compared in full
#   ("tape", exact, bucket)         fixed [max_rows, ...] replay tape, rows < L compared
def _rows(master: torch.Tensor, rows: int, bucket: int, axis: int = 0, pad=float("nan")):
    exact = master.narrow(axis, 0, rows).contiguous()
    padded = master.narrow(axis, 0, bucket).contiguous().clone()
    padded.narrow(axis, rows, bucket - rows).fill_(pad)
    return ("in", exact, padded)


def _fixed(t: torch.Tensor):
    return ("in", t, t)


def _out(shape, rows, bucket, axis=0, dtype=torch.float32, device="cuda"):
    def make(n):
        s = list(shape)
        s[axis] = n
        return torch.empty(s, dtype=dtype, device=device)
    return ("out", make(rows), make(bucket), axis)


def _state(t: torch.Tensor):
    return ("state", t.clone(), t.clone())


def _tape(shape, dtype=torch.float32, device="cuda"):
    return ("tape", torch.empty(shape, dtype=dtype, device=device), torch.empty(shape, dtype=dtype, device=device))


def _prepare(ops):
    for op in ops:
        if op[0] in ("out", "tape"):
            _poison(op[1])
            _poison(op[2])


def _compare(label, ops, rows, bucket):
    for index, op in enumerate(ops):
        kind, exact, got = op[0], op[1], op[2]
        where = (label, bucket, rows, index, kind)
        if kind == "out":
            axis = op[3]
            assert _equal(got.narrow(axis, 0, rows).contiguous(), exact), where
            assert _untouched(got.narrow(axis, rows, bucket - rows)), where
        elif kind == "state":
            assert _equal(got, exact), where
        elif kind == "tape":
            assert _equal(got[:rows], exact[:rows]), where
            assert _untouched(got[rows:]), where


def _check(device, label, base, live, build, scalars):
    """Exact at ``L`` vs the twin at bucket ``B`` with the header at ``L``, then one graph."""
    header = torch.zeros(4, dtype=torch.int32, device=device)
    for bucket in BUCKETS:
        for rows in _lives(bucket):
            ops = build(rows, bucket)
            _prepare(ops)
            base.launch(*(op[1] for op in ops), scalars=scalars(rows))
            header[0], header[1] = rows, bucket
            live.launch(*(op[2] for op in ops), header, scalars=scalars(bucket))
            torch.cuda.synchronize()
            _compare(label, ops, rows, bucket)
    # One capture at the widest bucket replays every live count on its static buffers.
    static = build(CAP, CAP)
    header[0], header[1] = CAP, CAP
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        live.launch(*(op[2] for op in static), header, scalars=scalars(CAP))
    for rows in (1, 3, 17, 33, CAP):
        ops = build(rows, CAP)
        _prepare(ops)
        for mine, fresh in zip(static, ops):
            mine[2].copy_(fresh[2])
        header[0] = rows
        graph.replay()
        base.launch(*(op[1] for op in ops), scalars=scalars(rows))
        torch.cuda.synchronize()
        _compare(label + "/graph", [(op[0], op[1], mine[2], *op[3:]) for op, mine in zip(ops, static)], rows, CAP)


def _sequences(rows: int, bucket: int, device, live_slots=(1, 3, 5), pad_slot=6):
    """``first``/``slots`` for up to three sequences over ``rows`` live rows; padded rows continue
    the last live sequence and name an unused slot, so a twin that runs past ``rows`` both
    extends that sequence's history and writes a slot the exact program never touches."""
    cuts = sorted({0, rows} | {min(rows, max(1, rows // 3)), min(rows, max(1, 2 * rows // 3))})
    first = torch.zeros(CAP, dtype=torch.int32, device=device)
    slots = torch.full((CAP,), pad_slot, dtype=torch.int64, device=device)
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        first[a:b] = a
        slots[a:b] = live_slots[i]
    first[rows:] = first[rows - 1]
    return first, slots


def test_inkling2_mini_row_parallel_glue_live(device):
    from b12x.integration.cuteafd import inkling2_loop_controller as ctl
    from b12x.integration.cuteafd import inkling2_mini_glue as glue

    rnd = _Rand(device, 650)
    x = rnd(CAP, H, scale=2.0)
    w = rnd(H, dtype=torch.bfloat16, scale=0.2, shift=1.0)
    base, live = glue.compile_inkling2_mini_fast_norm_aot(), glue.compile_inkling2_mini_fast_norm_aot(live_rows=True)
    _check(device, "fast_norm", base, live,
           lambda L, B: [_rows(x, L, B), _fixed(w), _out((CAP, H), L, B, dtype=torch.bfloat16, device=device)],
           lambda r: (r,))

    arena = rnd(5, CAP, H)
    for queries, candidates in ((1, 4), (3, 5)):
        kw = dict(queries=queries, max_candidates=5)
        base = glue.compile_inkling2_mini_residual_norm_aot(**kw)
        live = glue.compile_inkling2_mini_residual_norm_aot(**kw, live_rows=True)
        query, weight = rnd(queries, H), rnd(queries, H, dtype=torch.bfloat16, scale=0.2, shift=1.0)
        _check(device, f"residual_norm_q{queries}", base, live,
               lambda L, B: [_fixed(arena), _fixed(query), _fixed(weight),
                             _out((queries, CAP, H), L, B, axis=1, dtype=torch.bfloat16, device=device)],
               lambda r, c=candidates: (r, CAP, c))

    for slots, bcast in ((1, False), (3, True), (3, False)):
        ds, ws = (1 if bcast else slots), (1 if bcast else slots)
        dest, msg, fg = rnd(ds, CAP, H), rnd(slots, CAP, H), rnd(slots, CAP, 2 * H, scale=1.5)
        weight = rnd(ws, H, dtype=torch.bfloat16, scale=0.2, shift=1.0)
        for tag, compile_ in (("fast", glue.compile_inkling2_mini_loop_blend_norm_aot),
                              ("stock", ctl.compile_inkling2_loop_blend_norm_aot)):
            kw = dict(slots=slots, broadcast_dest=bcast, broadcast_weight=bcast)
            _check(device, f"loop_blend_norm_{tag}_s{slots}_{bcast}", compile_(**kw), compile_(**kw, live_rows=True),
                   lambda L, B: [_rows(dest, L, B, 1), _rows(msg, L, B, 1), _rows(fg, L, B, 1), _fixed(weight),
                                 _out((slots, CAP, H), L, B, axis=1, dtype=torch.bfloat16, device=device)],
                   lambda r: (r,))
        kw = dict(slots=slots, broadcast_dest=bcast)
        _check(device, f"loop_pair_norm_s{slots}_{bcast}", ctl.compile_inkling2_loop_pair_norm_aot(**kw),
               ctl.compile_inkling2_loop_pair_norm_aot(**kw, live_rows=True),
               lambda L, B: [_rows(dest, L, B, 1), _rows(msg, L, B, 1),
                             _out((slots, CAP, 2 * H), L, B, axis=1, dtype=torch.bfloat16, device=device)],
               lambda r: (r,))

    query, msg = rnd(1, H), rnd(CAP, H)
    _check(device, "residual_pair_norm", glue.compile_inkling2_mini_residual_pair_norm_aot(),
           glue.compile_inkling2_mini_residual_pair_norm_aot(live_rows=True),
           lambda L, B: [_fixed(arena), _fixed(query), _rows(msg, L, B),
                         _out((CAP, H), L, B, device=device),
                         _out((CAP, 2 * H), L, B, dtype=torch.bfloat16, device=device)],
           lambda r: (r, CAP, 5))

    prev_arena, cross_query = rnd(2, CAP, H), rnd(4, H)
    for bcast in (True, False):
        ds = 1 if bcast else 3
        attn_query = rnd(ds, H)
        _check(device, f"attn_cross_pair_norm_{bcast}",
               glue.compile_inkling2_mini_attn_cross_pair_norm_aot(broadcast_dest=bcast),
               glue.compile_inkling2_mini_attn_cross_pair_norm_aot(broadcast_dest=bcast, live_rows=True),
               lambda L, B: [_fixed(arena), _fixed(attn_query), _fixed(prev_arena), _fixed(cross_query),
                             _out((ds, CAP, H), L, B, axis=1, device=device),
                             _out((4, CAP, H), L, B, axis=1, device=device),
                             _out((3, CAP, 2 * H), L, B, axis=1, dtype=torch.bfloat16, device=device)],
               lambda r: (r, CAP, 4))


def test_inkling2_mini_controller_live(device):
    from b12x.integration.cuteafd import inkling2_loop_controller as ctl

    rnd = _Rand(device, 651)
    x, w = rnd(CAP, 4608, dtype=torch.bfloat16), rnd(64, 4608, dtype=torch.bfloat16, scale=0.05)
    # Partials keep the launch rows' split pitch: [8, rows, 64].
    _check(device, "controller_down", ctl.compile_inkling2_mini_controller_down_aot(),
           ctl.compile_inkling2_mini_controller_down_aot(live_rows=True),
           lambda L, B: [_rows(x, L, B), _fixed(w), _out((CAP, 64), L, B, dtype=torch.bfloat16, device=device),
                         _out((8, CAP, 64), L, B, axis=1, device=device)],
           lambda r: (r,))
    x, w = rnd(CAP, 64, dtype=torch.bfloat16), rnd(4608, 64, dtype=torch.bfloat16, scale=0.2)
    _check(device, "controller_up", ctl.compile_inkling2_mini_controller_up_aot(),
           ctl.compile_inkling2_mini_controller_up_aot(live_rows=True),
           lambda L, B: [_rows(x, L, B), _fixed(w), _out((CAP, 4608), L, B, device=device)],
           lambda r: (r,))


@pytest.mark.parametrize("kind", ["local", "global"])
def test_inkling2_mini_attn_in_proj_live(device, kind):
    from b12x.integration.cuteafd import inkling2_mini_projections as proj

    rnd = _Rand(device, 652 + (kind == "global"))
    xs = [rnd(CAP, H, dtype=torch.bfloat16) for _ in range(3)]
    widths = [3072, 384, 3072, 24, 1024, 1024] + ([32, 32] if kind == "global" else [])
    weights = [rnd(n, H, dtype=torch.bfloat16, scale=0.02) for n in widths]
    out_dtypes = [torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.float32, torch.bfloat16, torch.bfloat16] \
        + ([torch.float32, torch.float32] if kind == "global" else [])
    compile_ = proj.compile_inkling2_mini_attn_in_proj_local_aot if kind == "local" \
        else proj.compile_inkling2_mini_attn_in_proj_global_aot
    # ABI weight order: wq, wr, wgate, wsink, wk, wv[, wk_dyn, wv_dyn].
    _check(device, f"attn_in_proj_{kind}", compile_(), compile_(live_rows=True),
           lambda L, B: [_rows(t, L, B) for t in xs] + [_fixed(t) for t in weights]
           + [_out((CAP, n), L, B, dtype=d, device=device) for n, d in zip(widths, out_dtypes)],
           lambda r: (r,))


@pytest.mark.parametrize("local,fp8", [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("replay", [True, False])
def test_inkling2_mini_attn_prep_live(device, local, fp8, replay):
    from b12x.integration.cuteafd import inkling2_mini_glue as glue

    rnd = _Rand(device, 653 + 4 * local + 2 * fp8 + replay)
    kw = dict(local=local, fp8=fp8, replay=replay)
    base, live = glue.compile_inkling2_mini_attn_prep_aot(**kw), glue.compile_inkling2_mini_attn_prep_aot(**kw,
                                                                                                         live_rows=True)
    q, q_scale = rnd(CAP, 24, 128, dtype=torch.bfloat16, scale=4.0), rnd(24, 128, dtype=torch.bfloat16, scale=0.2, shift=1)
    r, r_scale = rnd(CAP, 24, 16, dtype=torch.bfloat16, scale=4.0), rnd(24, 16, dtype=torch.bfloat16, scale=0.2, shift=1)
    positions = torch.randint(0, 300000, (CAP,), generator=rnd.gen, device=device)
    w_shape = (KV, 4) if local else (4, KV)
    k_bf16, v_bf16 = rnd(CAP, KV, dtype=torch.bfloat16, scale=3.0), rnd(CAP, KV, dtype=torch.bfloat16, scale=3.0)
    k_weight, v_weight = rnd(*w_shape, dtype=torch.bfloat16, scale=0.3), rnd(*w_shape, dtype=torch.bfloat16, scale=0.3)
    k_dyn, v_dyn = rnd(CAP, 8, 4, scale=0.2), rnd(CAP, 8, 4, scale=0.2)
    k_hist, v_hist = rnd(7, 3, KV), rnd(7, 3, KV)
    record = 2 * KV + 64 if fp8 else 2 * KV
    cache_rows = 2 * CAP + 8
    if fp8:
        cache = torch.randint(0, 255, (cache_rows, record), generator=rnd.gen, device=device, dtype=torch.uint8)
    else:
        cache = rnd(cache_rows, record, dtype=torch.bfloat16)

    def build(L, B):
        first, conv_slots = _sequences(L, B, device)
        # Live rows write distinct cache records; padded rows name unused ones.
        cache_slots = torch.arange(CAP, dtype=torch.int64, device=device) * 2 + 1
        cache_slots[L:] = torch.arange(CAP - L, dtype=torch.int64, device=device) * 2 + 2
        return [
            _rows(q, L, B), _fixed(q_scale), _rows(r, L, B), _fixed(r_scale),
            _rows(positions, L, B, pad=1 << 40),
            _out((CAP, 24, 128), L, B, dtype=torch.bfloat16, device=device),
            _out((CAP, 24, 64), L, B, dtype=torch.bfloat16, device=device),
            _rows(k_bf16, L, B), _fixed(k_weight), _rows(k_dyn, L, B), _state(k_hist),
            _rows(v_bf16, L, B), _fixed(v_weight), _rows(v_dyn, L, B), _state(v_hist),
            ("in", first[:L].contiguous(), first[:B].contiguous()),
            ("in", conv_slots[:L].contiguous(), conv_slots[:B].contiguous()),
            ("in", cache_slots[:L].contiguous(), cache_slots[:B].contiguous()),
            _state(cache),
            _tape((64, KV), device=device), _tape((64, KV), device=device),
        ]

    tag = f"attn_prep_{'local' if local else 'global'}_{'fp8' if fp8 else 'bf16'}_{'replay' if replay else 'strided'}"
    _check(device, tag, base, live, build, lambda n: (n, 3 * KV, KV, KV))


@pytest.mark.parametrize("program", ["attn_start", "attn_cont", "mlp"])
@pytest.mark.parametrize("replay", [True, False])
def test_inkling2_mini_post_conv_live(device, program, replay):
    from b12x.integration.cuteafd import inkling2_mini_glue as glue

    rnd = _Rand(device, 660 + 2 * len(program) + replay)
    if program == "mlp":
        base = glue.compile_inkling2_mini_post_mlp_conv_residual_aot(replay=replay)
        live = glue.compile_inkling2_mini_post_mlp_conv_residual_aot(replay=replay, live_rows=True)
    else:
        kw = dict(starts_block=program == "attn_start", replay=replay)
        base = glue.compile_inkling2_mini_post_attn_conv_aot(**kw)
        live = glue.compile_inkling2_mini_post_attn_conv_aot(**kw, live_rows=True)
    x = rnd(CAP, H, dtype=torch.bfloat16, scale=2.0)
    weight = rnd(H, 4, dtype=torch.bfloat16, scale=0.3)
    history = rnd(7, 3, H)
    residual = rnd(CAP, H)
    arena = rnd(5, CAP, H)

    def build(L, B):
        first, slots = _sequences(L, B, device)
        meta = [("in", first[:L].contiguous(), first[:B].contiguous()),
                ("in", slots[:L].contiguous(), slots[:B].contiguous())]
        if program == "mlp":
            # x, weight, history, first, slots, base (in), partial (out), arena, replay
            planes = [_rows(residual, L, B), _out((CAP, H), L, B, device=device)]
        else:
            # x, weight, history, first, slots, partial (in), arena, out_base (out), replay
            planes = [_rows(residual, L, B)]
        ops = [_rows(x, L, B), _fixed(weight), _state(history), *meta, *planes, _state(arena)]
        if program != "mlp":
            ops.append(_out((CAP, H), L, B, device=device))
        return ops + [_tape((64, H), device=device)]

    _check(device, f"post_{program}_{replay}", base, live, build, lambda n: (n, CAP, 2, 3 * H, H, H))
