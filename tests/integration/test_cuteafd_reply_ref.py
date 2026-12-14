"""CuteAFD RFC #573 PR 4: i6 replies and the reply-wire reference transform.

- The CPU oracle (``_reply_ref_oracle``) is pinned to CuteAFD's landed Rust reference by the
  digests in ``reply_ref_fixture.json``.
- The Spark writers (``expert_partial_{fp8,i8,nvfp4r,i6}_ref``, ``expert_partial_i6``), the
  coordinator rank sums and combines (``ergo_tp_combine_*_ref``, ``ergo_tp_combine_i6``), the
  staging gather, the standalone EXL3 down projection and the svd dequantize/Gram programs
  are checked bit for bit against that oracle or against the fused production chain.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ..conftest import require_b12x
from .._reference.host_stable import randn
from . import _reply_ref_oracle as O

FIXTURE = Path(__file__).with_name("reply_ref_fixture.json")
WIDTH, TOPK, EXPERTS = 8192, 8, 256


# -- CPU: the oracle against the Rust reference, and the i6 bit-level spec ------------------

def test_oracle_matches_the_rust_reference_digests():
    fixture = json.loads(FIXTURE.read_text())
    ranks = fixture["ranks"]
    assert fixture["width"] == WIDTH
    for name, case in fixture["cases"].items():
        n = case["rows"]
        y, q = O.fixture_rows(case["seed"], n, WIDTH)
        got = {"y.f32": O.digest(y.astype("<f4")), "q.u16": O.digest(q.astype("<u2")),
               "gain.f32": O.digest(O.gain(y, q))}
        rank_q = q.reshape(n // ranks, ranks, WIDTH).transpose(1, 0, 2)
        for format in O.REF_FORMATS:
            for tag, reference in (("ref", True), ("off", False)):
                records, _ = O.send(format, y, q if reference else None)
                got[f"send_{tag}_{format}.u8"] = O.digest(records)
                groups = records.reshape(n // ranks, ranks, -1).transpose(1, 0, 2)
                sums = (O.combine_sum(format, groups, rank_q) if reference
                        else O.combine_sum_off(format, groups, WIDTH))
                got[f"sum_{tag}_{format}.f32"] = O.digest(sums)
        assert got == case["files"], name


def test_record_strides_and_gain_offsets():
    from b12x.moe._shared.kernels.w4a16.expert_partial_ref import gain_offset, reference_row_bytes
    table = {"fp8": (8448, 8464, 8448), "nvfp4r": (4624, 4624, 4612),
             "i8": (8576, 8592, 8576), "i6": (6416, 6416, 6404)}
    for format, (off, on, gain_at) in table.items():
        assert reference_row_bytes(WIDTH, format, False) == O.record_bytes(format, WIDTH, False) == off
        assert reference_row_bytes(WIDTH, format, True) == O.record_bytes(format, WIDTH, True) == on
        assert gain_offset(WIDTH, format) == O.gain_offset(format, WIDTH) == gain_at
        assert on % 16 == 0
    for width in (1024, 2048, 7168):
        assert reference_row_bytes(width, "i6", True) == width * 6 // 8 + width // 32 + 16
    for bad in (0, 512, 1088):
        with pytest.raises(ValueError):
            reference_row_bytes(bad, "i6", False)
    with pytest.raises(ValueError):
        reference_row_bytes(WIDTH, "bf16", True)


def _hand_row(width=1024):
    """cuteafd_core::i6_row's hand-built row: s_row = 1, sigma = 0x55 (0.05078125), a half-step
    tie that rounds to the even code 0 and a one-and-a-half-step tie that rounds to 2."""
    row = np.zeros(width, dtype=np.float32)
    row[:4] = (1.5, -0.75, 0.025390625, 0.076171875)
    return row


def test_i6_bit_level_spec_on_the_oracle():
    width = 1024
    record = O.i6_encode(_hand_row(width)[None])[0]
    scales = record[width * 6 // 8:width * 6 // 8 + width // 32]
    assert scales[0] == 0x55 and O.E5M3[0x55] == np.float32(0.05078125)
    word = int(record[0]) | int(record[1]) << 8 | int(record[2]) << 16
    codes = [((word >> (6 * i)) & 63) - (64 if (word >> (6 * i)) & 32 else 0) for i in range(4)]
    assert codes == [30, -15, 0, 2]
    assert (scales[1:] == 1).all(), "all-zero groups of a nonzero row take the 2^-17 floor"
    assert not record[3:width * 6 // 8].any()
    assert np.frombuffer(record[-16:-12].tobytes(), np.float32)[0] == 1.0 and not record[-12:].any()
    back = O.i6_decode(record[None], width)[0]
    assert back[:4].tolist() == [30 * 0.05078125, -15 * 0.05078125, 0.0, 2 * 0.05078125]
    # Packing: c0 | c1 << 6 | c2 << 12 | c3 << 18, little-endian, two's complement. Row max 40:
    # s_row 32, sigma = round_up(1.25 / 31) = 1.375 * 2^-5, step 1.375, codes -29 and 29.
    tail = O.i6_encode(np.array([[-40.0, 40.0] + [0.0] * 1022], np.float32))[0]
    assert tail[width * 6 // 8] == (10 << 3) | 3 and tail[:3].tolist() == [0x63, 0x07, 0x00]
    zero = O.i6_encode(np.zeros((1, 8192), np.float32), np.array([-2.5], np.float32))[0]
    assert zero.shape == (6416,) and not zero[:6404].any() and not zero[6408:].any()
    assert np.frombuffer(zero[6404:6408].tobytes(), np.float32)[0] == -2.5
    assert (O.i6_decode(zero[None], 8192) == 0).all()


# -- GPU helpers -----------------------------------------------------------------------------

def _directions(gen, count, width=WIDTH):
    raw = torch.rand(count, width, generator=gen) - 0.5
    return O.to_bf16((raw / raw.norm(dim=-1, keepdim=True)).numpy())


def _real_shaped(gen, rows, q_of_route):
    """Partials whose routes span 2^0..2^-21, with a component along each route's direction."""
    noise = randn(rows, TOPK, WIDTH, generator=gen) * torch.exp2(-3.0 * torch.arange(TOPK))[:, None]
    along = (torch.rand(rows, TOPK, 1, generator=gen) * 40 - 20) * torch.exp2(-3.0 * torch.arange(TOPK))[:, None]
    return (noise + along * torch.from_numpy(O.bf16(q_of_route))).numpy().astype(np.float32)


def _case(seed, rows):
    """Rows, ids (with masked and unmapped slots), the expert map and per-local-expert q."""
    gen = torch.Generator().manual_seed(seed)
    local = 24
    expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32)
    owned = torch.randperm(EXPERTS, generator=gen)[:local]
    expert_map[owned] = torch.randperm(local, generator=gen).to(torch.int32)
    ids = owned[torch.randint(0, local, (rows, TOPK), generator=gen)].to(torch.int32)
    ids[0, 0] = -1                                   # masked
    ids[-1, -1] = EXPERTS                            # out of range
    ids[0, 1] = int((expert_map == -1).nonzero()[0])  # not owned here: no direction
    q = _directions(gen, local)
    has = np.zeros((rows, TOPK), dtype=bool)
    q_route = np.zeros((rows, TOPK, WIDTH), dtype=np.uint16)
    for r in range(rows):
        for k in range(TOPK):
            raw = int(ids[r, k])
            if 0 <= raw < EXPERTS and int(expert_map[raw]) >= 0:
                has[r, k] = True
                q_route[r, k] = q[int(expert_map[raw])]
    y = _real_shaped(gen, rows, q_route)
    if rows > 1:
        y[1, :2] = O.fixture_rows(seed, 2, WIDTH)[0]  # exact multi-octave rows, one all-zero
    return y, ids, expert_map, q, q_route, has, local


def _write(program, y, ids, expert_map, q, local, rowmap=None, reference=True):
    rows = y.shape[0]
    stride = program.geometry["row_bytes"]
    if rowmap is None:
        rowmap = torch.arange(rows, dtype=torch.int32)
    out = torch.full((len(rowmap), TOPK, stride), 0xA5, dtype=torch.uint8, device="cuda")
    pointers = [torch.from_numpy(y).cuda(), torch.empty(1, device="cuda"), ids.cuda(), expert_map.cuda(),
                rowmap.cuda().view(torch.uint32)]
    if reference:
        pointers.append(torch.from_numpy(q.view(np.int16)).cuda())
    program.launch(*pointers, out, scalars=[len(rowmap), rows, local, EXPERTS])
    torch.cuda.synchronize()
    return out.cpu().numpy()


# -- GPU: the Spark writers ------------------------------------------------------------------

@pytest.mark.parametrize("format", O.REF_FORMATS)
@pytest.mark.parametrize("rows", (1, 5, 33))
def test_referenced_writer_matches_the_oracle(format, rows):
    require_b12x()
    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_partial_ref_aot
    y, ids, expert_map, q, q_route, has, local = _case(5730 + rows, rows)
    program = compile_ergo_exl3_partial_ref_aot(format=format)
    got = _write(program, y, ids, expert_map, q, local)
    want, gains = O.send(format, y, q_route)
    assert np.array_equal(got, want)
    # Routes without a direction pass through: the transform-off payload and g = 0.
    plain, _ = O.send(format, y, None)
    plain_bytes = O.plain_bytes(format, WIDTH)
    off = ~has
    assert off.sum() >= 2 and (gains[off] == 0).all()
    payload = got[..., :plain_bytes].copy()
    if format in ("nvfp4r", "i6"):
        payload[..., plain_bytes - 12:plain_bytes - 8] = 0
    assert np.array_equal(payload[off], plain[off])
    # A sentinel / out-of-range row map leaves its region untouched; one region matches the batch.
    sentinel = torch.tensor([rows - 1, -1, rows, 0], dtype=torch.int32)
    some = _write(program, y, ids, expert_map, q, local, rowmap=sentinel)
    assert np.array_equal(some[0], got[rows - 1]) and np.array_equal(some[3], got[0])
    assert (some[1] == 0xA5).all() and (some[2] == 0xA5).all()


@pytest.mark.parametrize("format", O.REF_FORMATS)
def test_zero_direction_payload_is_the_transform_off_record(format):
    """RFC §8 item 2: q = 0 gives g = 0 and the transform-off payload, byte for byte, as the
    shipping transform-off writer (expert_partial / expert_partial_i6) writes it."""
    require_b12x()
    from b12x.integration.cuteafd.ergo_exl3_rank import (compile_ergo_exl3_partial_aot,
                                                         compile_ergo_exl3_partial_ref_aot)
    y, ids, expert_map, q, _, _, local = _case(91, 9)
    zero = np.zeros_like(q)
    referenced = _write(compile_ergo_exl3_partial_ref_aot(format=format), y, ids, expert_map, zero, local)
    plain = _write(compile_ergo_exl3_partial_aot(format=format), y, ids, expert_map, None, local, reference=False)
    width = O.plain_bytes(format, WIDTH)
    assert np.array_equal(referenced[..., :width], plain)
    assert not referenced[..., width:].any()
    assert np.array_equal(plain, O.send(format, y, None)[0][..., :width])


def _edge_rows(width, gen):
    rows = randn(4, TOPK, width, generator=gen).numpy()
    rows[0, 0] = 0.0
    rows[0, 1] = -0.0
    rows[0, 2, :64] = np.arange(64, dtype=np.float32) - 31.5
    rows[0, 3] *= np.float32(2.0 ** -140)                   # subnormal row: s_row clamps to 2^-126
    rows[0, 4] *= np.float32(2.0 ** 120)                    # rows near the top of F32
    rows[0, 4, 5] = np.float32(3.0e38)
    rows[0, 5, ::32] *= np.float32(2.0 ** 30)               # one big value per group
    rows[0, 6, 32:96] = 0.0
    rows[0, 7] = np.ldexp(np.round(rows[0, 7] * 64), -6)    # exact ties against the code grid
    rows[1] *= np.exp2(-3.0 * np.arange(TOPK))[:, None].astype(np.float32)
    return rows.astype(np.float32)


@pytest.mark.parametrize("width", (1024, 3072, 8192))
def test_i6_writer_matches_the_oracle_on_edge_rows(width):
    require_b12x()
    from b12x.moe._shared.kernels.w4a16.expert_partial_ref import compile_expert_partial_ref_aot
    gen = torch.Generator().manual_seed(width)
    rows = _edge_rows(width, gen)
    program = compile_expert_partial_ref_aot(width=width, topk=TOPK, format="i6", reference=False)
    out = torch.empty(4, TOPK, program.geometry["row_bytes"], dtype=torch.uint8, device="cuda")
    empty = torch.empty(1, device="cuda")
    rowmap = torch.arange(4, dtype=torch.int32, device="cuda").view(torch.uint32)
    program.launch(torch.from_numpy(rows).cuda(), empty, empty, empty, rowmap, out, scalars=[4, 4, 0, 0])
    torch.cuda.synchronize()
    assert np.array_equal(out.cpu().numpy(), O.i6_encode(rows))
    hand = np.zeros((1, TOPK, width), np.float32)
    hand[0, 0] = _hand_row(width)
    program.launch(torch.from_numpy(hand).cuda(), empty, empty, empty, rowmap[:1], out[:1], scalars=[1, 1, 0, 0])
    torch.cuda.synchronize()
    assert np.array_equal(out[:1].cpu().numpy(), O.i6_encode(hand))


# -- GPU: the coordinator rank sum and combine ---------------------------------------------

def _rank_records(format, ranks, rows, seed, reference=True):
    """Each rank's records for the same routes, its directions, and the staging slot."""
    from b12x.integration.cuteafd.ergo_exl3_rank import (compile_ergo_exl3_partial_aot,
                                                         compile_ergo_exl3_partial_ref_aot)
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, EXPERTS, (rows, TOPK), generator=gen).to(torch.int32)
    ids[0, 0] = -1
    ids[-1, -1] = EXPERTS
    valid = (ids >= 0) & (ids < EXPERTS)
    identity = torch.arange(EXPERTS, dtype=torch.int32)
    staging = np.zeros((EXPERTS, ranks, WIDTH), dtype=np.uint16)
    active = sorted(set(ids[valid].tolist()))
    staging[active] = _directions(gen, len(active) * ranks).reshape(len(active), ranks, WIDTH)
    program = (compile_ergo_exl3_partial_ref_aot(format=format) if reference
               else compile_ergo_exl3_partial_aot(format=format))
    records, q_rank = [], []
    for r in range(ranks):
        q_r = staging[:, r]                                   # this rank's q per (global) expert
        q_route = np.where(valid.numpy()[..., None], q_r[ids.clamp(0, EXPERTS - 1).numpy()], 0)
        y = _real_shaped(gen, rows, q_route)
        records.append(_write(program, y, ids, identity, q_r, EXPERTS, reference=reference))
        q_rank.append(q_route)
    return np.stack(records), np.stack(q_rank), staging, ids, valid


@pytest.mark.parametrize("format", O.REF_FORMATS)
@pytest.mark.parametrize("ranks", (1, 2, 3, 6, 8))
def test_rank_sum_follows_the_locked_order(format, ranks):
    require_b12x()
    from ._reply_ref_sum_oracle import compile_rank_sum_oracle_aot
    from .test_cuteafd_tp_replies import _rank_regions
    rows = 3
    records, q_rank, staging, ids, valid = _rank_records(format, ranks, rows, 1700 + ranks)
    replies = [torch.from_numpy(r).cuda() for r in records]
    sums = torch.full((rows, TOPK, WIDTH), float("nan"), device="cuda")
    compile_rank_sum_oracle_aot(format=format).launch(
        _rank_regions(replies), ids.cuda().view(torch.uint32), torch.from_numpy(staging.view(np.int16)).cuda(),
        sums, scalars=[ranks, rows])
    torch.cuda.synchronize()
    got = sums.cpu().numpy()
    want = O.combine_sum(format, records, q_rank)
    v = valid.numpy()
    assert np.array_equal(got[v].view(np.uint32), want[v].view(np.uint32))
    assert np.isnan(got[~v]).all()


@pytest.mark.parametrize("format", O.REF_FORMATS)
@pytest.mark.parametrize("ranks,rows", ((1, 1), (6, 65), (8, 4)))
def test_referenced_combine_matches_the_routed_reference(format, ranks, rows):
    require_b12x()
    from b12x.integration.cuteafd.ergo_tp_ref import compile_ergo_tp_combine_ref_aot
    from .test_cuteafd_tp_replies import _rank_regions, _routed_reference
    records, q_rank, staging, ids, valid = _rank_records(format, ranks, rows, 900 + ranks + rows)
    gen = torch.Generator().manual_seed(rows)
    weights = torch.rand(rows, TOPK, generator=gen) + 0.1
    scale = 0.5 + torch.rand(EXPERTS, WIDTH, generator=gen)
    replies = [torch.from_numpy(r).cuda() for r in records]
    out = torch.full((rows, WIDTH), float("nan"), dtype=torch.bfloat16, device="cuda")
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    compile_ergo_tp_combine_ref_aot(format=format).launch(
        _rank_regions(replies), rowmap, ids.cuda().view(torch.uint32), weights.cuda(), scale.cuda(),
        torch.from_numpy(staging.view(np.int16)).cuda(), out, scalars=[ranks, rows, rows])
    torch.cuda.synchronize()
    summed = torch.from_numpy(O.combine_sum(format, records, q_rank))
    want = _routed_reference([summed], scale, ids.long().clamp(0, EXPERTS - 1), torch.where(valid, weights, 0.0))
    assert torch.equal(out.cpu(), want)


@pytest.mark.parametrize("ranks,rows", ((1, 1), (6, 65), (8, 3)))
def test_i6_combine_matches_the_routed_reference(ranks, rows):
    require_b12x()
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    from .test_cuteafd_tp_replies import _rank_regions, _routed_reference
    records, _, _, ids, valid = _rank_records("i6", ranks, rows, 40 + ranks, reference=False)
    gen = torch.Generator().manual_seed(rows + 1)
    weights = torch.rand(rows, TOPK, generator=gen) + 0.1
    scale = 0.5 + torch.rand(EXPERTS, WIDTH, generator=gen)
    replies = [torch.from_numpy(r).cuda() for r in records]
    out = torch.full((rows, WIDTH), float("nan"), dtype=torch.bfloat16, device="cuda")
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    compile_ergo_tp_combine_aot(format="i6").launch(
        _rank_regions(replies), rowmap, ids.cuda().view(torch.uint32), weights.cuda(), scale.cuda(), out,
        scalars=[ranks, rows, rows])
    torch.cuda.synchronize()
    parts = [torch.from_numpy(O.i6_decode(r, WIDTH)) for r in records]
    want = _routed_reference(parts, scale, ids.long().clamp(0, EXPERTS - 1), torch.where(valid, weights, 0.0))
    assert torch.equal(out.cpu(), want)


# -- GPU: the staging gather ---------------------------------------------------------------

@pytest.mark.parametrize("ranks,ctas", ((1, 1), (6, 8), (8, 32), (6, 64)))
def test_staging_gather_copies_exactly_the_active_experts(ranks, ctas):
    require_b12x()
    from b12x.integration.cuteafd.reply_ref_gather import compile_reply_ref_gather_aot
    layers, rows = 3, 37
    gen = torch.Generator().manual_seed(ranks * 100 + ctas)
    host = torch.randint(-32768, 32767, (ranks, layers, EXPERTS, WIDTH), dtype=torch.int16,
                         generator=gen).pin_memory()
    ids = torch.randint(0, 40, (rows, TOPK), generator=gen).to(torch.int32) * 5   # duplicates, gaps
    ids[0] = -1
    ids[3, 2] = EXPERTS
    ids[5, 1] = 255
    staging = torch.full((EXPERTS, ranks, WIDTH), 0x5A5A, dtype=torch.int16, device="cuda")
    program = compile_reply_ref_gather_aot()
    for layer in range(layers):
        program.launch(host, ids.cuda().view(torch.uint32), staging, scalars=[rows, ranks, layer, layers, ctas])
        torch.cuda.synchronize()
        got = staging.cpu()
        active = sorted({e for e in ids.flatten().tolist() if 0 <= e < EXPERTS})
        for e in range(EXPERTS):
            if e in active:
                assert torch.equal(got[e], host[:, layer, e]), (layer, e)
            elif layer == 0:
                assert (got[e] == 0x5A5A).all(), e
    # Refused launches write nothing: zero rows, too many CTAs, a layer past the table.
    staging.fill_(0x5A5A)
    for scalars in ([0, ranks, 0, layers, ctas], [rows, ranks, 0, layers, 65], [rows, ranks, layers, layers, ctas]):
        program.launch(host, ids.cuda().view(torch.uint32), staging, scalars=scalars)
    torch.cuda.synchronize()
    assert (staging == 0x5A5A).all()


# -- GPU: the standalone EXL3 down projection and the svd programs -------------------------

def _exl3_operands(width, gen):
    from b12x.integration.cuteafd.ergo_exl3_rank import RankGeometry
    g = RankGeometry(width)
    payload = lambda: torch.randint(0, 256, (g.payload_bytes,), dtype=torch.uint8, generator=gen).cuda()
    scales = lambda n: ((torch.rand(n, generator=gen) * 0.5 + 0.75) * torch.where(
        torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)).half().cuda()
    return dict(up_trellis=payload(), up_suh=scales(8192), up_svh=scales(width),
                down_trellis=payload(), down_suh=scales(width), down_svh=scales(8192))


def _run_down(program, x, w, rows):
    from b12x.integration.cuteafd.ergo_exl3_down import _partial_stride
    s = dict(down_rotated=torch.empty(rows, x.shape[-1], dtype=torch.float16, device="cuda"),
             rotation_table=torch.empty(2, dtype=torch.int64, device="cuda"),
             down_scales=torch.empty(x.shape[-1] // 128, dtype=torch.float16, device="cuda"),
             partial=torch.empty(rows, _partial_stride(x.shape[-1]), device="cuda"),
             down_accum=torch.empty(rows, 8192, device="cuda"))
    out = torch.full((rows, 8192), float("nan"), device="cuda")
    program.launch(x, w["down_trellis"], w["down_suh"], w["down_svh"], s["down_rotated"], s["rotation_table"],
                   s["down_scales"], s["partial"], s["down_accum"], out, scalars=[rows, 132])
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("width", (640, 768))
def test_grouped_down_matches_packed_rank_bitwise(width):
    """Same K4 tile bytes in the two storage orders, exact one-row derivation."""
    require_b12x()
    from b12x.integration.cuteafd.ergo_exl3_down import compile_ergo_exl3_down_aot
    gen = torch.Generator().manual_seed(width)
    w = _exl3_operands(width, gen)
    x = randn(1, width, generator=gen).cuda()
    x *= 2.0 ** -torch.floor(torch.log2(x.abs().max()))
    # K16,N16 -> K128,N128,K16,N16. Keep each 128-byte tile intact.
    packed = w["down_trellis"].view(width // 128, 8, 64, 8, 128).transpose(1, 2).contiguous().flatten()
    expected = _run_down(compile_ergo_exl3_down_aot(width=width), x, dict(w, down_trellis=packed), 1)
    actual = _run_down(compile_ergo_exl3_down_aot(width=width, grouped=True), x, w, 1)
    assert actual.isfinite().all() and actual.abs().max() > 0
    assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))


@pytest.mark.parametrize("width", (640, 768))
def test_standalone_down_is_the_rank_programs_down_chain(width):
    """ergo_exl3_down on the fused rank program's own BF16 activation reproduces its output
    bit for bit (same down_in -> down -> down_out chain)."""
    require_b12x()
    from b12x.integration.cuteafd.ergo_exl3_down import compile_ergo_exl3_down_aot
    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_rank_aot
    gen = torch.Generator().manual_seed(width)
    w = _exl3_operands(width, gen)
    rows = 5
    rank = compile_ergo_exl3_rank_aot(width=width, max_rows=64)
    x = (randn(rows, 8192, generator=gen) * 0.05).bfloat16().cuda()
    stride = max(8 * width, ((width + 1023) // 1024) * 8192)
    scratch = [torch.empty(rows, 8192, dtype=torch.float16, device="cuda"),
               torch.empty(rows, width, dtype=torch.float16, device="cuda"),
               torch.empty(2, dtype=torch.int64, device="cuda"),
               torch.empty(64, dtype=torch.float16, device="cuda"),
               torch.empty(width // 128, dtype=torch.float16, device="cuda"),
               torch.empty(rows, stride, device="cuda"), torch.empty(rows, width, device="cuda"),
               torch.empty(rows, width, dtype=torch.bfloat16, device="cuda"), torch.empty(rows, 8192, device="cuda")]
    fused = torch.empty(rows, 8192, device="cuda")
    rank.launch(x, w["up_trellis"], w["up_suh"], w["up_svh"], w["down_trellis"], w["down_suh"], w["down_svh"],
                *scratch, fused, scalars=[rows, 132])
    torch.cuda.synchronize()
    activation = scratch[7].float()
    assert activation.abs().max() > 0
    down = _run_down(compile_ergo_exl3_down_aot(width=width, max_rows=64), activation, w, rows)
    assert torch.equal(down.view(torch.int32), fused.view(torch.int32))


@pytest.mark.parametrize("width", (512, 640, 768, 1024))
def test_dequant_is_the_down_chain_on_the_identity_and_gram_is_fixed_order(width):
    require_b12x()
    from b12x.integration.cuteafd.ergo_exl3_down import (compile_ergo_exl3_dequant_aot, compile_ergo_exl3_down_aot,
                                                          compile_ergo_exl3_gram_aot)
    gen = torch.Generator().manual_seed(17 + width)
    w = _exl3_operands(width, gen)
    eye = torch.eye(width, device="cuda")
    wt = _run_down(compile_ergo_exl3_dequant_aot(width=width), torch.empty(width, width, device="cuda"), w, width)
    by_down = _run_down(compile_ergo_exl3_down_aot(width=width, max_rows=width), eye, w, width)
    assert torch.equal(wt.view(torch.int32), by_down.view(torch.int32))
    # Linear up to the F16 rotation: W x against wt^T x.
    x = randn(3, width, generator=gen).cuda()
    scale = 2.0 ** -int(torch.floor(torch.log2(x.abs().max())))
    direct = _run_down(compile_ergo_exl3_down_aot(width=width, max_rows=width), x * scale, w, 3) / scale
    dense = x.double() @ wt.double()
    assert ((direct.double() - dense).norm() / dense.norm()) < 2e-3
    gram = torch.full((width, width), float("nan"), device="cuda")
    ones = torch.full((width,), float("nan"), device="cuda")
    compile_ergo_exl3_gram_aot(width=width).launch(wt, gram, ones, scalars=[])
    torch.cuda.synchronize()
    g, o, dense_wt = gram.cpu().numpy(), ones.cpu().numpy(), wt.cpu().numpy()
    assert np.array_equal(g.view(np.uint32), g.T.view(np.uint32)), "the fixed order is symmetric"
    picks = np.random.default_rng(width).integers(0, width, size=(2, 48))
    acc = np.zeros(48, np.float32)
    for n in range(8192):
        acc = O.fma_f32(dense_wt[picks[0], n], dense_wt[picks[1], n], acc)
    assert np.array_equal(g[picks[0], picks[1]].view(np.uint32), acc.view(np.uint32))
    total = np.zeros(width, np.float32)
    for n in range(8192):
        total = total + dense_wt[:, n]
    assert np.array_equal(o.view(np.uint32), total.view(np.uint32))
    reference = dense_wt.astype(np.float64) @ dense_wt.T.astype(np.float64)
    assert np.abs(g - reference).max() <= 1e-3 * np.abs(reference).max()


# -- refusals ------------------------------------------------------------------------------

@pytest.mark.parametrize("format,reference", [
    ("fp8", False), ("nvfp4r", False), ("i8", False),           # their transform-off programs are not these
    ("bf16", True), ("bf16", False), ("nvfp4", True), ("nvfp4", False), ("i8r", True), ("i8r", False),
    ("i6", 1), ("fp8", "yes"), ("i6", None),
])
def test_factories_refuse_unsupported_format_reference_pairs(format, reference):
    from b12x.integration.cuteafd.ergo_tp_ref import compile_ergo_tp_combine_ref_aot
    from b12x.moe._shared.kernels.w4a16.expert_partial_ref import compile_expert_partial_ref_aot
    with pytest.raises(ValueError):
        compile_expert_partial_ref_aot(format=format, reference=reference)
    with pytest.raises(ValueError):
        compile_ergo_tp_combine_ref_aot(format=format, reference=reference)


@pytest.mark.parametrize("format", ("bf16", "nvfp4", "i8r"))
def test_ergo_reference_factories_refuse_formats_without_a_reference(format):
    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_partial_ref_aot
    with pytest.raises(ValueError):
        compile_ergo_exl3_partial_ref_aot(format=format)


@pytest.mark.parametrize("width", (640, 768))
def test_dequant_has_one_full_width_launch(width):
    """The identity dequant covers the whole width in one launch: fixed operand shapes and
    scratch, a refusal on the host for any other row count, and a kernel that writes
    nothing if such a launch gets past the host."""
    require_b12x()
    import dataclasses
    from b12x.integration.cuteafd.ergo_exl3_down import compile_ergo_exl3_dequant_aot
    program = compile_ergo_exl3_dequant_aot(width=width)
    assert program.geometry["launch_rows"] == width == program.geometry["max_rows"]
    assert all("rows" not in shape for _, _, shape, _ in program.abi["pointers"])
    assert program.scratch_bytes(1) == program.scratch_bytes(width) == program.scratch_bytes(4096)
    w = _exl3_operands(width, torch.Generator().manual_seed(width))
    scratch = torch.empty(width, width, device="cuda")
    for rows in (1, width - 1, width // 2, width + 1):
        with pytest.raises(ValueError, match="full width"):
            _run_down(program, scratch, w, rows)
    unchecked = dataclasses.replace(program, validate_scalars=None)
    out = _run_down(unchecked, scratch, w, width // 2)
    assert torch.isnan(out).all()


def _grouped_i6_writer(kind, mean, fc2_dtype="bf16"):
    """The production (fused) or the checked grouped i6 writer, plain or with the mean."""
    from b12x.integration.cuteafd import ergo_exl3_rank as R
    if mean:
        return (R.compile_ergo_exl3_rot_partial_i6_ref_aot() if kind == "production"
                else R.compile_ergo_exl3_rot_partial_i6_ref_check_aot())
    return (R.compile_ergo_exl3_rot_partial_aot(format="i6", fc2_dtype=fc2_dtype) if kind == "production"
            else R.compile_ergo_exl3_rot_partial_i6_check_aot(fc2_dtype=fc2_dtype))


@pytest.mark.parametrize("kind", ("production", "checked"))
def test_grouped_i6_checked_writer_matches_oracle(kind):
    """BF16 grouped FC2 -> inverse rotation in F32 -> PR4 plain i6 record."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from .test_cuteafd_tp_replies import _unrotate

    case = json.loads(FIXTURE.read_text())["cases"]["fixture-s1-n24"]
    y, scales = O.fixture_rows(case["seed"], case["rows"], WIDTH)
    rows = len(y) // TOPK
    fc2 = torch.from_numpy(y).reshape(rows, TOPK, WIDTH).bfloat16()
    svh = torch.from_numpy(O.bf16(scales)).half()
    ids = torch.arange(len(y), dtype=torch.int32).reshape(rows, TOPK)
    expert_map = torch.arange(len(y) - 1, -1, -1, dtype=torch.int32)
    ids[-1, :2] = torch.tensor([-1, len(y)])  # invalid global ids
    expert_map[-2:] = torch.tensor([-1, len(y)])  # missing / invalid local experts
    restored = _unrotate(fc2) * svh.flip(0).reshape_as(fc2).float()
    restored[-1, :2] = 0
    restored[-1, -2:] = 0
    expected = O.i6_encode(restored.numpy())

    program = _grouped_i6_writer(kind, False)
    assert program.geometry["row_bytes"] == 6416
    assert program.geometry["check_nonfinite"] and program.geometry["rotated"]
    row_map = torch.tensor([2, -1, 0, rows, 1, 2], dtype=torch.int32)
    out = torch.full((len(row_map) + 1, TOPK, 6416), 0xA5, dtype=torch.uint8, device="cuda")
    flag = torch.full((1,), 2, dtype=torch.int32, device="cuda")

    def launch(count=len(row_map)):
        program.launch(fc2.cuda(), svh.cuda(), ids.cuda(), expert_map.cuda(),
                       row_map.cuda().view(torch.uint32), out[:-1], flag.view(torch.uint32),
                       scalars=[count, rows, len(svh), len(expert_map)])
        torch.cuda.synchronize()

    with pytest.raises(ValueError, match="grid.x overflow"):
        launch(program.geometry["max_region_rows"] + 1)
    launch(0)
    assert flag.item() == 2 and (out == 0xA5).all()
    svh[-1, -1] = float("inf")  # only id 0 reads this row
    ids[0, 0] = -1
    launch()
    assert flag.item() == 2
    ids[0, 0] = 0
    launch()
    assert flag.item() == 3
    flag.fill_(2)
    svh[-1, -1] = float(O.bf16(scales)[-1, -1])
    fc2[-1, 0, 0] = float("nan")  # masked route must not read FC2
    launch()
    assert flag.item() == 2
    got = out.cpu().numpy()
    assert np.array_equal(got[[0, 2, 4, 5]], expected[[2, 0, 1, 2]])
    assert (got[[1, 3, 6]] == 0xA5).all()
    out.fill_(0xA5)
    with kernel_resolution_guard("grouped i6 live row reuse"):
        launch(1)
    assert np.array_equal(out[0].cpu().numpy(), expected[2])
    assert (out[1:] == 0xA5).all()
    for bad in (float("inf"), float("nan")):
        flag.fill_(2)
        fc2[1, 3, -1] = bad
        launch()
        assert flag.item() == 3

    # The Hadamard stays finite. Only multiplication by the FP16 scale overflows.
    flag.fill_(2)
    fc2[1, 3].zero_()
    fc2[1, 3, 0] = 2.0 ** 120
    svh[expert_map[ids[1, 3]], 0] = 65504.0
    launch()
    assert flag.item() == 3


def _grouped_i6_edges():
    """Exercise the i6 hand row after BF16 inverse rotation, plus exponent boundaries."""
    from .test_cuteafd_tp_replies import _unrotate

    y, _ = O.fixture_rows(573, TOPK, WIDTH)
    fc2 = torch.from_numpy(y).bfloat16()
    svh = torch.ones_like(fc2, dtype=torch.float16)
    fc2[0].fill_(-0.0)
    # Three BF16 summands give the first four butterfly outputs 11.313709259033203.
    # F32 normalization rounds these to exactly 1, so svh supplies the hand row.
    fc2[1, 0:12:4] = torch.tensor([11.3125, 0.0012054443359375, 2.0 ** -18])
    svh[1] = torch.from_numpy(_hand_row(WIDTH))
    fc2[2:5].zero_()
    fc2[2, 0] = 2.0 ** -127
    fc2[3, 0] = 2.0 ** 115
    svh[3, 0] = 65504.0
    fc2[4, 0] = fc2[4, 32] = 1
    restored = (_unrotate(fc2) * svh.float()).numpy()
    assert np.array_equal(restored[1], _hand_row(WIDTH))  # half-step and 1.5-step ties
    assert 0 < restored[2, 0] < np.finfo(np.float32).tiny
    assert np.isfinite(restored[3, 0]) and restored[3, 0] > 2.0 ** 126
    assert restored[4, 0] != 0 and not restored[4, 32:64].any()
    return fc2, svh, O.i6_encode(restored)


@pytest.mark.parametrize("kind", ("production", "checked"))
def test_grouped_i6_edges_and_int64_offsets(kind):
    """Both live FC2 and the packed destination start beyond the signed 32-bit limit."""
    require_b12x()

    fc2, svh, expected = _grouped_i6_edges()
    program = _grouped_i6_writer(kind, False, fc2_dtype=" BF16 ")
    stride = program.geometry["row_bytes"]
    # Cross 2^31 FC2 elements (not just bytes), and 2^31 output bytes. Only the
    # tail region is live. All other CTAs see the sentinel and must skip the store.
    src = (1 << 31) // (TOPK * WIDTH) + 1
    dst = (1 << 31) // (TOPK * stride) + 1
    pool = torch.empty((src + 1, TOPK, WIDTH), dtype=torch.bfloat16, device="cuda")
    pool[src].copy_(fc2)
    ids = torch.empty((src + 1, TOPK), dtype=torch.int32, device="cuda")
    expert_map = torch.arange(TOPK, dtype=torch.int32, device="cuda")
    ids[src].copy_(expert_map)
    row_map = torch.full((dst + 1,), -1, dtype=torch.int32, device="cuda")
    row_map[dst] = src
    out = torch.empty((dst + 2, TOPK, stride), dtype=torch.uint8, device="cuda")
    out[dst - 1:].fill_(0xA5)
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    program.launch(pool, svh.cuda(), ids, expert_map, row_map.view(torch.uint32),
                   out[:-1], flag.view(torch.uint32), scalars=[dst + 1, src + 1, TOPK, TOPK])
    assert flag.item() == 0
    assert np.array_equal(out[dst].cpu().numpy(), expected)
    assert (out[dst - 1] == 0xA5).all() and (out[dst + 1] == 0xA5).all()


@pytest.mark.parametrize("kind", ("production", "checked"))
def test_grouped_i6_mean_checked_writer_matches_oracle(kind):
    """Every byte, including the canonical F32 gain, for remapped grouped FC2 rows."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from .test_cuteafd_tp_replies import _unrotate

    rows = 5
    y, ids, expert_map, q, routed, has, local = _case(5730 + rows, rows)
    fc2 = torch.from_numpy(y).bfloat16()
    scales = O.fixture_rows(1, local, WIDTH)[1]
    svh = torch.from_numpy(O.bf16(scales)).half()
    index = expert_map[ids.clamp(0, EXPERTS - 1).long()].clamp_min(0).long()
    restored = _unrotate(fc2) * svh[index].float()
    restored[~has] = 0
    expected, gains = O.send("i6", restored.numpy(), routed)
    assert (gains[has] != 0).any()
    fc2[0, 0, 0] = float("nan")  # masked route
    expert_map[ids[0, 1]] = local  # out-of-range mapped expert
    row_map = torch.tensor([4, 0, -1, rows, 1, 4, 2, 3], dtype=torch.int32)
    out = torch.full((len(row_map) + 1, TOPK, 6416), 0xA5, dtype=torch.uint8, device="cuda")
    flag = torch.full((1,), 2, dtype=torch.int32, device="cuda")
    directions = torch.from_numpy(q.view(np.int16)).view(torch.bfloat16)
    program = _grouped_i6_writer(kind, True)
    assert program.geometry["reference"] and program.geometry["gain_offset"] == 6404

    def launch(count):
        program.launch(fc2.cuda(), svh.cuda(), ids.cuda(), expert_map.cuda(),
                       row_map.cuda().view(torch.uint32), directions.cuda(), out[:-1],
                       flag.view(torch.uint32), scalars=[count, rows, local, EXPERTS])
        torch.cuda.synchronize()

    with pytest.raises(ValueError, match="grid.x overflow"):
        launch(program.geometry["max_region_rows"] + 1)
    launch(0)
    assert (out == 0xA5).all()
    launch(len(row_map))
    assert flag.item() == 2
    got = out.cpu().numpy()
    assert np.array_equal(got[[0, 1, 4, 5, 6, 7]], expected[[4, 0, 1, 4, 2, 3]])
    assert (got[[2, 3, 8]] == 0xA5).all()
    out.fill_(0xA5)
    with kernel_resolution_guard("grouped i6 mean live row reuse"):
        launch(1)
    assert np.array_equal(out[0].cpu().numpy(), expected[4])
    assert (out[1:] == 0xA5).all()
    directions[index[4, 0], -1] = float("inf")
    launch(1)
    assert flag.item() == 3
    flag.fill_(2)
    directions[index[4, 0], -1] = 0
    fc2[4, 0, 0] = float("nan")
    launch(1)
    assert flag.item() == 3


# -- GPU: the fused production grouped i6 writers against the checked writers (#804) ---------

def _grouped_directions(width, gen):
    """Per-expert BF16 directions shaped like a TP6 rank's: the grouped down program of this rank
    width over random inputs, each output row normalized (as the derivation's unit mean)."""
    from b12x.integration.cuteafd.ergo_exl3_down import compile_ergo_exl3_down_aot
    w = _exl3_operands(width, gen)
    x = randn(EXPERTS, width, generator=gen).cuda()
    y = _run_down(compile_ergo_exl3_down_aot(width=width, grouped=True), x, w, EXPERTS)
    assert y.isfinite().all()
    q = (y / y.norm(dim=-1, keepdim=True)).bfloat16()
    q[3].zero_()  # a zero direction: g = 0
    return q


def _grouped_rows(rows, q, expert_map, ids, gen):
    """Rotated BF16 FC2 over many octaves with a component along each route's local direction,
    and the hand, all-zero, subnormal and near-overflow rows of _grouped_i6_edges as row 0."""
    local = len(q)
    octave = torch.exp2(-torch.randint(0, 40, (rows, TOPK, 1), generator=gen).float())
    y = randn(rows, TOPK, WIDTH, generator=gen) * octave
    mapped = expert_map[ids.clamp(0, EXPERTS - 1).long()].long()
    along = (torch.rand(rows, TOPK, 1, generator=gen) * 64 - 32) * octave
    along[(mapped < 0) | (mapped >= local)] = 0
    y = y + along * q.float().cpu()[mapped.clamp(0, local - 1)]
    fc2 = y.bfloat16()
    fc2[0] = _grouped_i6_edges()[0]
    return fc2


def _grouped_case(width, local):
    """Rows, the global -> local expert map (with unowned and out-of-range entries), ids (masked,
    invalid and unowned slots), svh and the local direction table for one TP6 rank width."""
    gen = torch.Generator().manual_seed(8040 + width + local)
    rows = 41
    q = _grouped_directions(width, gen)[:local].contiguous()
    expert_map = torch.randperm(EXPERTS, generator=gen).to(torch.int32)
    expert_map[expert_map >= local] = -1
    expert_map[torch.randint(0, EXPERTS, (3,), generator=gen)] = local  # out of range on this rank
    ids = torch.randint(0, EXPERTS, (rows, TOPK), generator=gen, dtype=torch.int32)
    ids[1, 0], ids[2, 7], ids[3, 3] = -1, EXPERTS, EXPERTS + 77  # masked and invalid global ids
    ids[4, 2] = int((expert_map == local).nonzero()[0])
    if (expert_map == -1).any():
        ids[4, 5] = int((expert_map == -1).nonzero()[0])
    fc2 = _grouped_rows(rows, q, expert_map, ids, gen)
    svh = (torch.rand(local, WIDTH, generator=gen) * 1.5 + 0.25).half()
    svh[5] = torch.from_numpy(_hand_row(WIDTH)).half()
    return gen, rows, fc2, svh, ids, expert_map, q


def _launch_pair(programs, fc2, svh, ids, expert_map, row_map, q, rows, local, mean, count=None):
    """Both writers on the same inputs: their records (over a 0xA5 sentinel) and flags."""
    count = len(row_map) if count is None else count
    results = []
    for program in programs:
        out = torch.full((len(row_map) + 1, TOPK, 6416), 0xA5, dtype=torch.uint8, device="cuda")
        flag = torch.full((1,), 2, dtype=torch.int32, device="cuda")
        pointers = [fc2, svh, ids, expert_map, row_map.view(torch.uint32), *((q,) if mean else ()),
                    out[:-1], flag.view(torch.uint32)]
        program.launch(*pointers, scalars=[count, rows, local, EXPERTS])
        torch.cuda.synchronize()
        results.append((out.cpu(), flag.item()))
    return results


@pytest.mark.parametrize("mean", (False, True), ids=("plain", "mean"))
@pytest.mark.parametrize("width", (640, 768))
def test_grouped_i6_production_writer_is_the_checked_writer(width, mean):
    """Every record byte (codes, scales, row scale, gain) and the failure flag of the fused
    writer equal the checked writer's: both TP6 widths' directions, every local-expert
    count shape, masked and invalid routes, sentinel and out-of-range region rows, every region
    row count, and non-finite FC2, svh and direction values."""
    require_b12x()
    programs = [_grouped_i6_writer("production", mean), _grouped_i6_writer("checked", mean)]
    for local in (EXPERTS, 43):
        gen, rows, fc2, svh, ids, expert_map, q = _grouped_case(width, local)
        fc2, svh, ids, expert_map, q = (t.cuda() for t in (fc2, svh, ids, expert_map, q))
        order = torch.randperm(rows, generator=gen).to(torch.int32)
        row_map = torch.cat([order, torch.tensor([-1, rows, rows + 5, 0, 0], dtype=torch.int32)])
        row_map = row_map[torch.randperm(len(row_map), generator=gen)].cuda()
        for count in (1, 2, 3, 7, 8, 31, len(row_map)):
            (got, got_flag), (want, want_flag) = _launch_pair(
                programs, fc2, svh, ids, expert_map, row_map, q, rows, local, mean, count)
            assert torch.equal(got, want), (local, count)
            assert got_flag == want_flag == 2, (local, count)
            assert (got[count:] == 0xA5).all()
        full = got
        assert (full[:-1] != 0xA5).any(dim=(1, 2)).sum() >= rows
        if mean:
            gains = full[:-1, :, 6404:6408].contiguous().view(torch.float32)
            assert (gains != 0).sum() > rows and (gains == 0).sum() > 0

        # Non-finite inputs, one at a time, on live routes: same bytes and the same flag.
        valid = (row_map.cpu() >= 0) & (row_map.cpu() < rows)
        live_row = int(row_map[valid.nonzero()[0, 0]])
        live_route = next(k for k in range(TOPK) if 0 <= int(ids[live_row, k]) < EXPERTS
                          and 0 <= int(expert_map[ids[live_row, k]]) < local)
        expert = int(expert_map[ids[live_row, live_route]])
        cases = [("fc2", (live_row, live_route, 129), float("nan")),
                 ("fc2", (live_row, live_route, 4000), float("inf")),
                 ("fc2", (live_row, live_route, 7), -float("inf")),
                 ("svh", (expert, 8191), float("inf"))]
        if mean:
            cases.append(("q", (expert, 77), float("inf")))
        for name, at, bad in cases:
            tensor = {"fc2": fc2, "svh": svh, "q": q}[name]
            keep = tensor[at].clone()
            tensor[at] = bad
            (got, got_flag), (want, want_flag) = _launch_pair(
                programs, fc2, svh, ids, expert_map, row_map, q, rows, local, mean)
            tensor[at] = keep
            assert got_flag == want_flag == 3, (name, at, bad)
            assert torch.equal(got, want), (name, at, bad)


@pytest.mark.parametrize("mean", (False, True), ids=("plain", "mean"))
def test_grouped_i6_production_writer_int64_offsets(mean):
    """FC2 past 2^31 elements and records past 2^31 bytes: the production writer's bytes are the
    checked writer's, and every other region stays untouched."""
    require_b12x()
    gen, rows, fc2, svh, ids, expert_map, q = _grouped_case(768, EXPERTS)
    stride = 6416
    src = (1 << 31) // (TOPK * WIDTH) + 1
    dst = (1 << 31) // (TOPK * stride) + 1
    pool = torch.empty((src + 1, TOPK, WIDTH), dtype=torch.bfloat16, device="cuda")
    pool[src].copy_(fc2[0])
    pool[src - 1].copy_(fc2[1])
    big_ids = torch.empty((src + 1, TOPK), dtype=torch.int32, device="cuda")
    big_ids[src].copy_(ids[6])
    big_ids[src - 1].copy_(ids[7])
    row_map = torch.full((dst + 2,), -1, dtype=torch.int32, device="cuda")
    row_map[dst], row_map[dst + 1] = src, src - 1
    outs = []
    for program in (_grouped_i6_writer("production", mean), _grouped_i6_writer("checked", mean)):
        out = torch.empty((dst + 3, TOPK, stride), dtype=torch.uint8, device="cuda")
        out[dst - 1:].fill_(0xA5)
        flag = torch.zeros(1, dtype=torch.int32, device="cuda")
        program.launch(pool, svh.cuda(), big_ids, expert_map.cuda(), row_map.view(torch.uint32),
                       *((q.cuda(),) if mean else ()), out[:-1], flag.view(torch.uint32),
                       scalars=[dst + 2, src + 1, EXPERTS, EXPERTS])
        torch.cuda.synchronize()
        assert flag.item() == 0
        assert (out[dst - 1] == 0xA5).all() and (out[dst + 2] == 0xA5).all()
        outs.append(out[dst:dst + 2].cpu())
        del out
    assert torch.equal(outs[0], outs[1])
    assert (outs[0] != 0xA5).any()


def test_grouped_i6_production_geometry_is_the_checked_writers():
    """The engine binds the same names, ABI and geometry (it validates the manifest)."""
    require_b12x()
    for mean in (False, True):
        fused, checked = _grouped_i6_writer("production", mean), _grouped_i6_writer("checked", mean)
        assert fused.geometry == checked.geometry
        assert fused.abi == checked.abi
