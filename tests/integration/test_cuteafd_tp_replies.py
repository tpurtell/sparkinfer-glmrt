"""Shared expert partial reply codecs and Muse canonical TP combine."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest
import torch
from ..conftest import require_b12x
from .._reference.host_stable import randn, sqrt_rn
from .test_cuteafd_muse import _canonical_norm


@contextmanager
def _no_flush_denormal():
    """Disable host FTZ for the duration of a test and restore the prior mode."""
    prior = (torch.tensor([2.0 ** -140], dtype=torch.float32) * torch.tensor([1.0], dtype=torch.float32)).item() == 0.0
    changed = torch.set_flush_denormal(False)
    try:
        yield
    finally:
        if changed:
            torch.set_flush_denormal(prior)

ROWS = (1, 8, 16, 64, 65, 80, 2752, 4096)
FORMATS = ("bf16", "nvfp4", "fp8")
# The plain records, then the row-scaled NVFP4 and the (rotated) i8 records (H1024 widths only).
CODECS = FORMATS + ("nvfp4r", "i8", "i8r")


def _rotation(x, inverse=False):
    """RHT_128 with the table-free signs, as the "i8r" writer (forward) and reader (inverse) apply it."""
    from b12x.attention._shared.rht128 import rht128_fp32_emulate, rht128_hash_signs
    return rht128_fp32_emulate(x.float(), rht128_hash_signs(x.shape[-1]), inverse=inverse, layout="contig4")


def _rank_regions(data):
    return torch.tensor([plane.data_ptr() for plane in data], dtype=torch.int64, device="cuda")


def _row_scale(x):
    """The "nvfp4r" row scale: 2^(e - 10) for 2^e <= row maximum < 2^(e + 1), 0 for a zero row."""
    amax = x.abs().amax(-1)
    exponent = ((amax.view(torch.int32) >> 23) & 255) - 10
    scale = (exponent.clamp(1, 253) << 23).view(torch.float32)
    return torch.where(amax.view(torch.int32) == 0, 0., scale)


def _encode(x, format):
    x = x.cpu().float().contiguous()
    width = x.shape[-1]
    if format in ("i8", "i8r"):
        # The (rotated) row as K1 v1 per-64 i8 groups: codes, FP16 scales, zero points.
        from b12x.attention._shared.kv_int_quant import quantize_group64_asym_torch
        codes, scales, zeros = quantize_group64_asym_torch(_rotation(x) if format == "i8r" else x, bits=8)
        return torch.cat((codes.flatten(-2), scales.contiguous().view(torch.uint8), zeros), -1)
    if format == "nvfp4r":
        # Dividing by the power-of-two row scale is exact; the blocks are plain NVFP4.
        scale = _row_scale(x)
        inverse = torch.where(scale == 0, 0., 1 / scale)
        trailer = torch.zeros(*scale.shape, 16, dtype=torch.uint8)
        trailer[..., :4] = scale.unsqueeze(-1).contiguous().view(torch.uint8)
        return torch.cat((_encode(x * inverse[..., None], "nvfp4"), trailer), -1)
    if x.numel() > 2**21 and format != "bf16":
        records = x.reshape(-1, width)
        chunks = [_encode(chunk, format) for chunk in records.split(256)]
        return torch.cat(chunks).reshape(*x.shape[:-1], chunks[0].shape[-1])
    if format == "bf16":
        out = x.bfloat16()
        # GPU cvt.rn.bf16x2.f32 / BFloat16() canonicalizes NaN to 0x7FFF (CPU torch writes 0xFFFF).
        if torch.isnan(x).any():
            qnan = torch.tensor(0x7FFF, dtype=torch.uint16).view(torch.bfloat16)
            out = torch.where(torch.isnan(x), qnan, out)
        return out
    block = 16 if format == "nvfp4" else 32
    groups = x.reshape(*x.shape[:-1], width // block, block)
    amax = groups.abs().amax(-1)
    if format == "nvfp4":
        # IEEE division like div_rn_f32 (no scalar reciprocal multiply near E4M3 ties).
        pos = amax > 0
        raw_scale = (amax / torch.full_like(amax, 6.0)).clamp(max=448).to(torch.float8_e4m3fn).float().clamp_min(2.0 ** -9)
        scale = torch.where(pos, raw_scale, 1.0)
        values = groups / scale[..., None]
        grid = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        dist = (values.abs().clamp_max(6)[..., None] - grid).abs()
        # An exact tie picks the even code, independently of grid index order.
        best = torch.zeros_like(values, dtype=torch.int64)
        minimum = dist[..., 0]
        for i in range(1, 8):
            choose = (dist[..., i] < minimum) | ((dist[..., i] == minimum) & (i % 2 == 0) & (best % 2 == 1))
            best = torch.where(choose, i, best)
            minimum = torch.minimum(minimum, dist[..., i])
        code = best.byte() | (torch.signbit(values).byte() << 3)
        # Blackwell cvt.rn.satfinite.e2m1x2.f32 maps NaN to nibble 0x7 (+6.0).
        code = torch.where(torch.isnan(values), torch.tensor(7, dtype=torch.uint8), code)
        code = code.reshape(*x.shape[:-1], width)
        payload = code[..., ::2] | (code[..., 1::2] << 4)
        scales = torch.where(pos, scale, 0.).to(torch.float8_e4m3fn).view(torch.uint8)
        payload = torch.where((amax == 0).repeat_interleave(block // 2, -1), 0, payload)
    else:
        pos = amax > 0
        exp = torch.ceil(torch.log2(amax.double() / 448)).clamp(-127, 127)
        # fp8_scale() extracts the raw IEEE exponent for +Inf (255 - 135 = 120).
        exp = torch.where(torch.isinf(amax), torch.tensor(120.0, dtype=torch.float64), exp)
        scale = torch.where(pos, torch.exp2(exp).float(), 1.0)
        scaled = groups / scale[..., None]
        q = scaled.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        # cvt.rn.satfinite.e4m3x2.f32 canonicalizes every NaN (including -NaN) to 0x7F.
        q = torch.where(torch.isnan(scaled), torch.tensor(0x7F, dtype=torch.uint8), q)
        payload = q.reshape_as(x)
        payload = torch.where((amax == 0).repeat_interleave(block, -1), 0, payload)
        scales = torch.where(pos, exp + 127, 0.0).byte()
    return torch.cat((payload, scales), -1)


def _decode(data, format, width):
    """The F32 values a reader sums over the ranks. For "i8r" they are in the rotated basis:
    apply _rotation(sum, inverse=True) to the rank sum."""
    if format == "bf16":
        return data.float()
    if format in ("i8", "i8r"):
        codes = data[..., :width].float().unflatten(-1, (-1, 64))
        scales = data[..., width:width + width // 32].contiguous().view(torch.float16).float()
        zeros = data[..., width + width // 32:].float()
        return ((codes - zeros[..., None]) * scales[..., None]).flatten(-2)
    if format == "nvfp4r":
        scale = data[..., -16:-12].contiguous().view(torch.float32)
        assert not data[..., -12:].any()
        # Exact in F64, then exactly representable in F32 (six significant bits).
        return (_decode(data[..., :-16], "nvfp4", width).double() * scale.double()).float()
    if format == "nvfp4":
        packed, scales = data[..., :width // 2], data[..., width // 2:]
        code = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
        grid = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        values = grid[(code & 7).long()]
        values = torch.where((code & 8) != 0, -values, values)
        return (values.reshape(*values.shape[:-1], width // 16, 16) *
                scales.view(torch.float8_e4m3fn).float()[..., None]).reshape_as(values)
    values = data[..., :width].view(torch.float8_e4m3fn).double()
    scales = torch.exp2(data[..., width:].double() - 127)
    # ARM host Torch may flush an F32 subnormal scale before multiplying it;
    # widen the exact dyadic multiply, then round once to the F32 contract.
    return (values.reshape(*values.shape[:-1], width // 32, 32) * scales[..., None]).reshape_as(values).float()



def _routed_reference(parts, scale, ids, gamma, rotated=False):
    """The Ergo TP combine (ergo_tp.ErgoTpCombine) in its operation order, from decoded rank parts."""
    value = parts[0]
    for rank in parts[1:]:
        value = value + rank
    if rotated:  # "i8r": the ranks are summed in the rotated basis.
        value = _rotation(value, inverse=True)
    value = value.bfloat16().float()
    # The shipping kernel assigns cols tid + 256*i to each thread.
    lanes = value.square().unflatten(-1, (-1, 8, 32))
    total = lanes[..., 0, :, :].clone()
    for slab in range(1, lanes.shape[-3]):
        total = total + lanes[..., slab, :, :]
    for bit in range(5):
        total = total + total[..., torch.arange(32) ^ (1 << bit)]
    squares = total[..., 0, 0]
    for warp in range(1, 8):
        squares = squares + total[..., warp, 0]
    # sqrt_rn: the kernel's sqrt.rn.f32. Host Torch sqrt is not correctly rounded on every
    # CPU build (one F32 ulp on 4 of 16 checkpoint rows under AVX512), which can flip a
    # BF16 tie downstream.
    inv = 1.0 / sqrt_rn(squares / 8192 + 1e-12)
    normed = ((value * inv[..., None]) * scale[ids]).bfloat16().float()
    weighted = normed * gamma[..., None]
    routed = weighted[:, 0]
    for route in range(1, ids.shape[1]):
        routed = routed + weighted[:, route]
    return routed.bfloat16()


def _combine(partials, weights, norm):
    ranks, rows, topk, width = partials.shape
    out = torch.zeros(rows, width)
    for route in range(topk):
        total = torch.zeros(rows, width)
        for rank in range(ranks):
            total = total + partials[rank, :, route]
        scaled = (total.bfloat16().float() * (1 + norm.float()).bfloat16().float()).bfloat16()
        value = _canonical_norm(scaled, eps=1e-8).bfloat16().float()
        out = (out + (value * weights[:, route, None]).bfloat16().float()).bfloat16().float()
    return out.bfloat16()


@pytest.mark.parametrize("format", ("nvfp4", "fp8"))
def test_partial_record_alignment(format):
    from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes
    with pytest.raises(ValueError, match="non-16-byte-aligned record"):
        partial_row_bytes(128, format)
    assert partial_row_bytes(512, format) % 16 == 0
    assert [partial_row_bytes(4096, f) for f in FORMATS] == [8192, 2304, 4224]


@pytest.mark.parametrize("wide_format", ("nvfp4", "fp8"))
@pytest.mark.parametrize("active_format", ("bf16", "wide"))
def test_empty_regions_in_uniform_wave(wide_format, active_format):
    require_b12x()
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    rows, width, topk = 16, 4096, 8
    gen = torch.Generator().manual_seed(155)
    x = randn(rows, topk, width, generator=gen)
    weights = torch.full((rows, topk), 1.0 / topk)
    norm = torch.zeros(width, dtype=torch.bfloat16)
    selected = "bf16" if active_format == "bf16" else wide_format
    expected = _combine(_decode(_encode(x, selected), selected, width).unsqueeze(0), weights, norm)
    data, w, n = x.cuda(), weights.cuda(), norm.cuda()
    empty = torch.empty(1, device="cuda")
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    combined = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
    programs = []
    for format in ("bf16", wide_format):
        p = compile_expert_partial_aot(width=width, topk=topk, format=format, rotated=False)
        c = compile_tp_combine_aot(format=format)
        reply = torch.full_like(_encode(x, format), 7, device="cuda")
        count = rows if format == selected else 0
        programs.append((p, c, reply, count, _rank_regions(reply.unsqueeze(0))))

    def launch():
        for p, c, reply, count, table in programs:
            p.launch(data, empty, empty, empty, rowmap, reply, scalars=[count, rows, 0, 0])
            c.launch(table, rowmap, w, n, combined, scalars=[1, count, rows])

    launch()
    assert torch.equal(combined.cpu(), expected)
    for _, _, reply, count, _ in programs:
        if count == 0:
            assert (reply == 7).all()
    from b12x._lib.runtime_control import kernel_resolution_guard
    with kernel_resolution_guard("Uniform waves reuse empty and populated region programs"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        combined.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(combined.cpu(), expected)
        for _, _, reply, count, _ in programs:
            if count == 0:
                assert (reply == 7).all()
        # A completely empty wave also reuses the same precompiled callables.
        saved = combined.clone()
        for p, c, reply, _, table in programs:
            before = reply.clone()
            p.launch(data, empty, empty, empty, rowmap[:0], reply, scalars=[0, 0, 0, 0])
            c.launch(table, rowmap[:0], w, n, combined, scalars=[1, 0, 0])
            assert torch.equal(reply, before)
        assert torch.equal(combined, saved)


def _scale_edges(width):
    """Rows on and around the row-scale exponent boundaries, the E4M3 floor and F32's ends."""
    gen = torch.Generator().manual_seed(540)
    rows = []
    for peak in (2.0 ** 120, 3.0e38, 2688., 448., 2048., 2047.9999, 1024., 6., 1., .2, .06, 1e-3,
                 2.0 ** -9, 1e-5, 1e-9, 2.0 ** -116, 2.0 ** -117, 2.0 ** -126, 2.0 ** -140, 2.0 ** -149):
        row = (torch.rand(width, generator=gen) * 2 - 1) * peak
        row[5] = -peak
        rows.append(row)
    mixed = randn(width, generator=gen) * .05
    mixed[16:32] = 0                      # a zero block beside a live one
    mixed[32:64] *= 2.0 ** -9             # small blocks in a larger row
    mixed[64:80] *= 2.0 ** -15            # near the last full-mantissa block scale
    mixed[80:96] *= 2.0 ** -19            # below the scaled 2^-9 floor
    rows.extend((mixed, torch.zeros(width), -torch.zeros(width)))
    return torch.stack(rows)


def _relative_error(x, decoded):
    return ((decoded - x).double().norm(dim=-1) / x.double().norm(dim=-1)).max().item()


def test_row_scaled_nvfp4_reference():
    """CPU reference of the "nvfp4r" record: layout, exactness and error bounds (no kernel)."""
    from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes
    assert partial_row_bytes(8192, "nvfp4r") == 4624 and partial_row_bytes(1024, "nvfp4r") % 16 == 0
    with pytest.raises(ValueError, match="H1024"):
        partial_row_bytes(512, "nvfp4r")
    torch.set_flush_denormal(False)
    gen = torch.Generator().manual_seed(541)
    width = 1024
    x = randn(64, width, generator=gen)
    encoded = _encode(x, "nvfp4r")
    assert encoded.shape[-1] == partial_row_bytes(width, "nvfp4r")
    # The row scale puts the row maximum in [1024, 2048): every block scale is at most 352.
    scale = encoded[..., -16:-12].contiguous().view(torch.float32)
    assert ((x.abs().amax(-1) / scale.squeeze(-1) >= 1024) & (x.abs().amax(-1) / scale.squeeze(-1) < 2048)).all()
    assert encoded[..., width // 2:-16].view(torch.float8_e4m3fn).float().max() <= 352
    reference = _relative_error(x, _decode(encoded, "nvfp4r", width))
    assert reference < 0.12
    # Scaling a row by a power of two scales its decoded values by the same power: the
    # relative error does not depend on the magnitude. The plain record's does.
    for power in (-100, -40, -17, -12, -9, -4, 3, 11, 60):
        shifted = x * 2.0 ** power
        decoded = _decode(_encode(shifted, "nvfp4r"), "nvfp4r", width)
        assert torch.equal(decoded, _decode(encoded, "nvfp4r", width) * 2.0 ** power), power
    # Against the row peak: flat at about 0.095 where the plain record goes from 0.10
    # (peak 0.1) through 0.14 (0.03) to 0.9 (0.001).
    unit = x / x.abs().amax(-1, keepdim=True)
    for peak, plain in ((.2, None), (.06, .10), (.03, .13), (.003, .3), (.001, .8)):
        small = unit * peak
        assert _relative_error(small, _decode(_encode(small, "nvfp4r"), "nvfp4r", width)) < 0.12
        if plain is not None:
            assert _relative_error(small, _decode(_encode(small, "nvfp4"), "nvfp4", width)) > plain
    # Per value: at most 3/16 of its block maximum (half the top E2M1 step, with the E4M3
    # scale within 1/16 of amax / 6), wherever the block scale is a normal E4M3 number:
    # for every block within 2^-13 of the row maximum, in every row that peaks at 2^-116
    # or above (smaller peaks clamp the row scale at 2^-126).
    edges = _scale_edges(width)
    decoded = _decode(_encode(edges, "nvfp4r"), "nvfp4r", width)
    assert torch.isfinite(decoded).all()
    blocks, got = edges.unflatten(-1, (-1, 16)).double(), decoded.unflatten(-1, (-1, 16)).double()
    block_max = blocks.abs().amax(-1, keepdim=True)
    bounded = (block_max >= edges.abs().amax(-1).double()[:, None, None] * 2.0 ** -13).expand_as(blocks).clone()
    bounded[17:20] = False
    assert ((got - blocks).abs() <= block_max * 3 / 16)[bounded].all()
    assert bounded[:17].all() and _relative_error(edges[:17], decoded[:17]) < 0.12
    # A zero row is an all-zero record, and an all-zero record decodes to zeros.
    assert not _encode(edges[-2:], "nvfp4r").any()
    assert not _decode(torch.zeros(2, partial_row_bytes(width, "nvfp4r"), dtype=torch.uint8), "nvfp4r", width).any()


def test_integer_record_reference():
    """CPU reference of the "i8" and "i8r" records: layout, signs, zero rows and error (no kernel)."""
    from b12x.attention._shared.rht128 import rht128_hash_signs
    from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes
    for format in ("i8", "i8r"):
        assert partial_row_bytes(8192, format) == 8576 and partial_row_bytes(1024, format) % 16 == 0
        with pytest.raises(ValueError, match="H1024"):
            partial_row_bytes(512, format)
    signs = rht128_hash_signs(8192)
    assert ((signs == 1) | (signs == -1)).all() and abs(signs.sum().item()) < 3 * 8192 ** .5
    # No 128-block repeats another, and no block is all one sign.
    blocks = signs.view(64, 128)
    assert len({tuple(block.tolist()) for block in blocks}) == 64 and (blocks.sum(-1).abs() < 64).all()
    gen = torch.Generator().manual_seed(542)
    width = 1024
    x = randn(64, width, generator=gen)
    assert torch.allclose(_rotation(_rotation(x), inverse=True), x, atol=1e-5)
    assert torch.allclose(_rotation(x).norm(dim=-1), x.norm(dim=-1), rtol=1e-5)
    encoded = _encode(x, "i8r")
    assert encoded.dtype == torch.uint8 and encoded.shape[-1] == partial_row_bytes(width, "i8r")
    assert _relative_error(x, _rotation(_decode(encoded, "i8r", width), inverse=True)) < 0.012
    # Heavy tails, which cost the unrotated K1 record most: one large value per 64.
    spiky = x.clone()
    spiky[:, ::64] *= 40
    plain = _decode(_encode(spiky, "i8"), "i8", width)
    assert _relative_error(x, _decode(_encode(x, "i8"), "i8", width)) < 0.012
    rotated = _rotation(_decode(_encode(spiky, "i8r"), "i8r", width), inverse=True)
    assert _relative_error(spiky, rotated) < 0.7 * _relative_error(spiky, plain) < 0.012
    # Rank sums commute with the rotation up to F32 rounding.
    parts = randn(6, 8, width, generator=gen)
    decoded = _decode(_encode(parts, "i8r"), "i8r", width)
    total = decoded[0]
    for rank in decoded[1:]:
        total = total + rank
    assert torch.allclose(_rotation(total, inverse=True), _rotation(decoded, inverse=True).sum(0), atol=1e-5)
    assert _relative_error(parts.sum(0), _rotation(total, inverse=True)) < 0.012
    # The relative error does not depend on the magnitude, down to the FP16 scale's range.
    for power in (-9, 3, 11):
        shifted = _rotation(_decode(_encode(x * 2.0 ** power, "i8r"), "i8r", width), inverse=True)
        assert _relative_error(x * 2.0 ** power, shifted) < 0.012, power
    # A zero row is an all-zero record, and an all-zero record decodes to zeros.
    zero = torch.stack((torch.zeros(width), -torch.zeros(width)))
    for format in ("i8", "i8r"):
        assert not _encode(zero, format).any()
        assert not _decode(torch.zeros(2, partial_row_bytes(width, format), dtype=torch.uint8), format, width).any()
    assert torch.isfinite(_decode(_encode(_scale_edges(width), "i8r"), "i8r", width)).all()


@pytest.mark.parametrize("format", CODECS)
@pytest.mark.parametrize("rows", ROWS)
def test_partial_codec(rows, format):
    require_b12x()
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    # Codec qualification takes the exact F32 partial as input; the worker
    # unrotation is qualified separately against the existing epilogue.
    gen = torch.Generator().manual_seed(51)
    width = 1024 if format in ("nvfp4r", "i8", "i8r") else 512  # Every format's unpadded record is 16-byte aligned.
    x = randn(rows, 8, width, generator=gen)
    x[0, 0] = -0.
    x[0, 1, :16] = torch.linspace(-1e-5, 1e-5, 16)
    x[0, 2, :16] = torch.tensor([0., -.0, .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6., -6., -.25, -.75, -1.25, -3.5, -5.])
    if format == "fp8":
        for route, value in enumerate((448., 449., 1.75, 2.0**-140, 2.0**-126, 2.0**120), 2):
            x[0, route] = value
    if format in ("i8", "i8r") and rows > 0:
        # FP16-subnormal group scales (span / 255 < 2^-14), the clamped FP16 maximum
        # (span / 255 > 65504: codes saturate) and non-finite input, which the writer
        # sanitizes after the "i8r" rotation has spread it over its 128-column block.
        x[0, 3] = randn(width, generator=gen) * 1e-6
        x[0, 3, 64:128] = torch.linspace(-3e-8, 3e-8, 64)
        x[0, 4] = randn(width, generator=gen) * 1e9
        x[0, 4, 128:192] = 65504.0 * 255
        x[0, 5, 7], x[0, 5, 300], x[0, 5, 700] = float("nan"), float("inf"), -float("inf")
    if format == "nvfp4r":
        torch.set_flush_denormal(False)
        edges = _scale_edges(width)
        count = min(len(edges), rows * 8 - 3)
        x.view(-1, width)[3:3 + count] = edges[:count]
    expect = _encode(x, format)
    program = compile_expert_partial_aot(width=width, topk=8, format=format, rotated=False)
    data = x.cuda()
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    empty = torch.empty(1, device="cuda")
    out = torch.empty_like(expect, device="cuda")
    program.launch(data, empty, empty, empty, rowmap, out, scalars=[rows, rows, 0, 0])
    assert torch.equal(out.cpu().view(torch.uint8), expect.view(torch.uint8))
    small = torch.empty_like(out[:1])
    for row in sorted({0, rows // 2, rows - 1}):
        program.launch(data, empty, empty, empty, rowmap[row:row + 1], small, scalars=[1, rows, 0, 0])
        assert torch.equal(small, out[row:row + 1])


@pytest.mark.parametrize("format", ("i8", "i8r"))
def test_integer_records_need_a_block_reader(format):
    from b12x.integration.cuteafd._tp_partials import PartialReader
    with pytest.raises(ValueError, match=f"no reader for the {format} record"):
        PartialReader(8192, 8, format)


@pytest.mark.parametrize("format", FORMATS + ("nvfp4r",))
@pytest.mark.parametrize("rows", ROWS)
def test_tp_combine(rows, format):
    require_b12x()
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    gen = torch.Generator().manual_seed(52)
    ranks, topk, width = 2, 8, 4096
    partials = randn(ranks, rows, topk, width, generator=gen)
    if format == "nvfp4r":
        # A different row scale for every route and rank, down to rows the plain record crushes.
        partials = partials * torch.exp2(-3. * torch.arange(topk))[:, None]
        partials[1] = partials[1] * 2.0 ** -5
    encoded = _encode(partials, format)
    dequantized = _decode(encoded, format, width)
    weights = torch.rand(rows, topk, generator=gen)
    weights /= weights.sum(-1, keepdim=True)
    norm = (randn(width, generator=gen) * .1).bfloat16()
    expected = _combine(dequantized, weights, norm)
    program = compile_tp_combine_aot(format=format)
    data, w, n = encoded.cuda(), weights.cuda(), norm.cuda()
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    out = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
    table = _rank_regions(data)
    program.launch(table, rowmap, w, n, out, scalars=[ranks, rows, rows])
    if format != "nvfp4r":  # The frozen oracle predates the row-scaled record.
        from ._muse_tp_contiguous_oracle import compile_contiguous_oracle_aot
        old = torch.empty_like(out)
        compile_contiguous_oracle_aot(format=format).launch(
            data, rowmap, w, n, old, scalars=[ranks, rows, rows])
        assert torch.equal(out.view(torch.int16), old.view(torch.int16))
    assert torch.equal(out.cpu(), expected), (out.cpu().float() - expected.float()).abs().max()
    small = torch.empty_like(out[:1])
    for row in sorted({0, rows // 2, rows - 1}):
        compact = data[:, row:row + 1].contiguous()
        zero = torch.zeros(1, dtype=torch.int32, device="cuda").view(torch.uint32)
        program.launch(_rank_regions(compact), zero, w[row:row + 1], n, small, scalars=[ranks, 1, 1])
        assert torch.equal(small[0], out[row])


def _unrotate(x):
    work = x.float().reshape(*x.shape[:-1], -1, 128)
    for stage in range(7):
        pairs = work.reshape(*work.shape[:-1], -1, 2, 1 << stage)
        lo, hi = pairs[..., 0, :].clone(), pairs[..., 1, :].clone()
        work = torch.stack((lo + hi, lo - hi), -2).reshape_as(work)
    return (work * np.float32(0.088388347648)).reshape_as(x)


@pytest.mark.parametrize("format", CODECS)
def test_rotated_partial_and_mixed_maps(format):
    require_b12x()
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    gen = torch.Generator().manual_seed(53)
    rows, topk, width, experts = 145, 8, 4096, 16
    x = randn(rows, topk, width, generator=gen).half()
    svh = (randn(experts, width, generator=gen) * .2 + 1).half()
    ids = torch.randint(experts, (rows, topk), generator=gen, dtype=torch.int32)
    expert_map = torch.randperm(experts, generator=gen).int()
    ids[0, 0], ids[0, 1] = -1, experts
    expert_map[2] = -1
    local = expert_map[ids.clamp(0, experts - 1).long()].long()
    valid = (ids >= 0) & (ids < experts) & (local >= 0)
    partial = _unrotate(x) * svh[local.clamp_min(0)].float()
    partial = torch.where(valid[..., None], partial, 0.)
    expect = _encode(partial, format)
    program = compile_expert_partial_aot(width=width, topk=topk, format=format)
    device_args = [v.cuda() for v in (x, svh, ids, expert_map)]
    all_rows = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    full = torch.empty_like(expect, device="cuda")
    program.launch(*device_args, all_rows, full, scalars=[rows, rows, experts, experts])
    assert torch.equal(full.cpu().view(torch.uint8), expect.view(torch.uint8))
    from b12x._lib.runtime_control import kernel_resolution_guard
    with kernel_resolution_guard("Expert partial epilogue is precompiled"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            program.launch(*device_args, all_rows, full, scalars=[rows, rows, experts, experts])
        full.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(full.cpu().view(torch.uint8), expect.view(torch.uint8))
    # Request segments 1/64/80 remain exact in discontiguous mixed regions.
    for indices in (torch.cat((torch.arange(65), torch.arange(130, 145))), torch.arange(65, 130)):
        rowmap = indices.int().cuda().view(torch.uint32)
        region = torch.empty_like(full[:len(indices)])
        program.launch(*device_args, rowmap, region, scalars=[len(indices), rows, experts, experts])
        assert torch.equal(region, full[indices.cuda()])


@pytest.mark.parametrize("format", ("nvfp4", "fp8"))
def test_combine_scale_edges(format):
    require_b12x()
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    # PyTorch defaults to host FTZ on ARM; the contract is IEEE F32 and BF16,
    # including the subnormal weighted route products at this edge.
    torch.set_flush_denormal(False)
    width, topk = 4096, 8
    partials = torch.zeros(1, 1, topk, width)
    if format == "fp8":
        partials[..., :32] = 2.0**-126
        partials[..., 32:64] = 1.75
        partials[..., 64:96] = 449.
    else:
        partials[..., :16] = 2.0**-12
        partials[..., 16:32] = 6.
    encoded = _encode(partials, format)
    weights = torch.full((1, topk), 1.0 / topk)
    norm = torch.zeros(width, dtype=torch.bfloat16)
    expected = _combine(_decode(encoded, format, width), weights, norm)
    out = torch.empty_like(expected, device="cuda")
    program = compile_tp_combine_aot(format=format)
    data = encoded.cuda()
    program.launch(_rank_regions(data), torch.zeros(1, dtype=torch.int32, device="cuda").view(torch.uint32),
                   weights.cuda(), norm.cuda(), out, scalars=[1, 1, 1])
    assert torch.equal(out.cpu(), expected), dict(
        encoded=encoded.flatten()[:4], scales=encoded[..., width:].flatten()[:4],
        decoded=_decode(encoded, format, width).flatten()[:4],
        expected=expected.flatten()[:4], actual=out.cpu().flatten()[:4])


@pytest.mark.parametrize("ranks", (1, 3, 6, 8))
def test_combine_format_neutrality_and_wave_mix(ranks):
    require_b12x()
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    gen = torch.Generator().manual_seed(54)
    rows, topk, width = 81, 8, 4096
    # These dyadic values are exactly representable in every reply format.
    grid = torch.tensor([-6., -4., -3., -2., -1., 0., 1., 2., 3., 4., 6.])
    partials = grid[torch.randint(len(grid), (ranks, rows, topk, width), generator=gen)]
    partials[..., ::16] = 6.
    weights = torch.rand(rows, topk, generator=gen)
    norm = (randn(width, generator=gen) * .1).bfloat16().cuda()
    reference = None
    for format in FORMATS:
        data = _encode(partials, format)
        assert torch.equal(_decode(data, format, width), partials)
        data = data.cuda()
        out = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
        rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
        program = compile_tp_combine_aot(format=format)
        table = _rank_regions(data)
        program.launch(table, rowmap, weights.cuda(), norm, out, scalars=[ranks, rows, rows])
        if reference is None:
            reference = out.clone()
        assert torch.equal(out, reference)
        # Every format replays the same precompiled program without resolution.
        from b12x._lib.runtime_control import kernel_resolution_guard
        w = weights.cuda()
        with kernel_resolution_guard("TP replies use precompiled geometry only"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                program.launch(table, rowmap, w, norm, out, scalars=[ranks, rows, rows])
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, reference)
            compact = data[:, :1].contiguous()
            one = torch.empty_like(out[:1])
            program.launch(_rank_regions(compact), rowmap[:1], w, norm, one, scalars=[ranks, 1, rows])
            assert torch.equal(one[0], reference[0])
        # Disjoint mixed regions write their original wave rows, no repacking output.
        out.fill_(float("nan"))
        for indices in (torch.cat((torch.arange(1), torch.arange(17, rows))), torch.arange(1, 17)):
            compact = data[:, indices.cuda()].contiguous()
            mapped = indices.int().cuda().view(torch.uint32)
            program.launch(_rank_regions(compact), mapped, weights.cuda(), norm, out, scalars=[ranks, len(indices), rows])
        assert torch.equal(out, reference)


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("ranks", (1, 2, 3))
def test_combine_disjoint_rank_regions_and_table_replay(ranks, format):
    require_b12x()
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    from ._muse_tp_contiguous_oracle import compile_contiguous_oracle_aot
    from b12x._lib.runtime_control import kernel_resolution_guard
    gen = torch.Generator().manual_seed(156)
    rows, topk, width = 17, 8, 4096
    encoded = _encode(randn(ranks, rows, topk, width, generator=gen), format)
    contiguous = encoded.cuda()
    w = torch.rand(rows, topk, generator=gen).cuda()
    n = (randn(width, generator=gen) * .1).bfloat16().cuda()
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    expected = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
    compile_contiguous_oracle_aot(format=format).launch(
        contiguous, rowmap, w, n, expected, scalars=[ranks, rows, rows])
    # Separate own/peer-shaped allocations, with gaps and a 256-byte wide offset.
    size = contiguous[0].numel()
    offset = 256 // contiguous.element_size()
    buffers = [torch.full((size + offset + 128,), 7, dtype=contiguous.dtype, device="cuda")
               for _ in range(ranks)]
    planes = [buffer[offset:offset + size].view_as(contiguous[0]) for buffer in buffers]
    planes.sort(key=lambda plane: plane.data_ptr(), reverse=True)
    assert all(plane.data_ptr() % 16 == 0 for plane in planes)
    if ranks == 3:
        planes[1], planes[2] = planes[2], planes[1]
        assert planes[1].data_ptr() < planes[2].data_ptr() < planes[0].data_ptr()
    for rank, plane in enumerate(planes):
        plane.copy_(contiguous[rank])
    table = _rank_regions(planes)
    table_address = table.data_ptr()
    out = torch.empty_like(expected)
    program = compile_tp_combine_aot(format=format)
    program.launch(table, rowmap, w, n, out, scalars=[ranks, rows, rows])
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    # Mutate the fixed-address table from pinned staging before graph replay.
    # Different data proves the replay actually dereferences the new addresses.
    replacement = _encode(randn(ranks, rows, topk, width, generator=gen), format).cuda()
    next_expected = torch.empty_like(expected)
    compile_contiguous_oracle_aot(format=format).launch(
        replacement, rowmap, w, n, next_expected, scalars=[ranks, rows, rows])
    staging = torch.tensor([plane.data_ptr() for plane in replacement], dtype=torch.int64,
                           pin_memory=True)
    with kernel_resolution_guard("Rank region addresses are runtime table contents"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            program.launch(table, rowmap, w, n, out, scalars=[ranks, rows, rows])
        table.copy_(staging, non_blocking=True)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
    assert table.data_ptr() == table_address
    assert torch.equal(out.view(torch.int16), next_expected.view(torch.int16))
    assert not torch.equal(expected, next_expected)
    for buffer in buffers:
        assert (buffer[:offset] == 7).all()
        assert (buffer[offset + size:] == 7).all()



ERGO_REPLY_CASES = ((1, 1), (2, 64), (6, 65), (6, 129))


@pytest.mark.parametrize("format", CODECS)
@pytest.mark.parametrize("ranks,rows", ERGO_REPLY_CASES)
def test_ergo_partial_to_combine(ranks, rows, format):
    """Checkpoint-free Ergo reply path: the Spark writer (ergo_exl3 partial) is byte-exact to the
    CPU codec, and the coordinator combine (ergo_tp) is bit-exact to _routed_reference over
    those records, with masked expert slots and a CUDA graph replay on new replies."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_partial_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    gen = torch.Generator().manual_seed(1731 + 100 * ranks + rows)
    topk, width = 8, 8192
    writer = compile_ergo_exl3_partial_aot(format=format)
    reader = compile_ergo_tp_combine_aot(format=format)
    record = width if format == "bf16" else writer.geometry["row_bytes"]
    dtype = torch.bfloat16 if format == "bf16" else torch.uint8
    empty = torch.empty(1, device="cuda")
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    replies = [torch.empty(rows, topk, record, dtype=dtype, device="cuda") for _ in range(ranks)]
    table = _rank_regions(replies)

    def write():
        # Routes span 2^0..2^-21 so row and group scales differ across records.
        parts = randn(ranks, rows, topk, width, generator=gen) * torch.exp2(-3.0 * torch.arange(topk))[:, None]
        for part, reply in zip(parts, replies):
            reply.view(torch.uint8).fill_(0xA5)
            writer.launch(part.cuda(), empty, empty, empty, rowmap, reply, scalars=[rows, rows, 0, 0])
        torch.cuda.synchronize()
        for part, reply in zip(parts, replies):
            assert torch.equal(reply.cpu().view(torch.uint8), _encode(part, format).view(torch.uint8))
        return [_decode(reply.cpu(), format, width) for reply in replies]

    ids = torch.randint(0, 256, (rows, topk), generator=gen)
    ids[0, 0] = -1
    ids[-1, -1] = 256
    valid = (ids >= 0) & (ids < 256)
    weights = torch.rand(rows, topk, generator=gen) + 0.1
    scale = 0.5 + torch.rand(256, width, generator=gen)
    operands = (ids.to(torch.int32).view(torch.uint32).cuda(), weights.cuda(), scale.cuda())

    def expected(decoded):
        return _routed_reference(decoded, scale, ids.clamp(0, 255), torch.where(valid, weights, 0.0),
                                 rotated=format == "i8r")

    out = torch.full((rows, width), float("nan"), dtype=torch.bfloat16, device="cuda")
    first = expected(write())
    reader.launch(table, rowmap, *operands, out, scalars=[ranks, rows, rows])
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), first)
    with kernel_resolution_guard("Rank region contents change between replays"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            reader.launch(table, rowmap, *operands, out, scalars=[ranks, rows, rows])
        second = expected(write())
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(out.cpu(), second) and not torch.equal(first, second)


@pytest.mark.parametrize("format", ("nvfp4r", "i8", "i8r"))
def test_ergo_reply_offsets_past_2gib(format):
    """Int64 addressing: writer source row, writer output row, and combine output row past 2^31 bytes."""
    require_b12x()
    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_partial_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    gen = torch.Generator().manual_seed(2 ** 31 % 977)
    topk, width = 8, 8192
    writer = compile_ergo_exl3_partial_aot(format=format)
    stride = writer.geometry["row_bytes"]
    empty = torch.empty(1, device="cuda")
    # 1. Writer source row 8193 starts at (8193 * 8) * 8192 * 4 bytes > 2^31.
    far = 8193
    source = torch.empty(far + 1, topk, width, device="cuda")
    part = randn(1, topk, width, generator=gen)
    source[far] = part[0].cuda()
    reply = torch.empty(1, topk, stride, dtype=torch.uint8, device="cuda")
    rowmap = torch.tensor([far], dtype=torch.int32, device="cuda").view(torch.uint32)
    writer.launch(source, empty, empty, empty, rowmap, reply, scalars=[1, far + 1, 0, 0])
    torch.cuda.synchronize()
    assert torch.equal(reply.cpu(), _encode(part, format))
    del source
    torch.cuda.empty_cache()
    # 2. Writer output row where pair * stride > 2^31 bytes (all 8 routes of final region row past 2 GiB).
    far_region = (2 ** 31) // (topk * stride) + 4
    assert far_region * topk * stride > 2 ** 31
    small_src = randn(2, topk, width, generator=gen)
    out_far = torch.empty(far_region + 1, topk, stride, dtype=torch.uint8, device="cuda")
    for idx in (0, 1, far_region - 1, far_region):
        out_far[idx].fill_(0xA5)
    far_map = torch.full((far_region + 1,), 0xFFFFFFFF, dtype=torch.uint32, device="cuda")
    far_map[0] = 0
    far_map[far_region] = 1
    writer.launch(small_src.cuda(), empty, empty, empty, far_map, out_far, scalars=[far_region + 1, 2, 0, 0])
    torch.cuda.synchronize()
    assert torch.equal(out_far[0].cpu(), _encode(small_src[0], format))
    assert torch.equal(out_far[far_region].cpu(), _encode(small_src[1], format))
    assert (out_far[1] == 0xA5).all() and (out_far[far_region - 1] == 0xA5).all()
    del out_far, far_map
    torch.cuda.empty_cache()
    # 3. Combine output row 131073 starts at 131073 * 8192 * 2 bytes > 2^31.
    far = 131073
    reader = compile_ergo_tp_combine_aot(format=format)
    ids = torch.zeros(far + 1, topk, dtype=torch.int64)
    ids[far] = torch.randint(0, 256, (topk,), generator=gen)
    weights = torch.zeros(far + 1, topk)
    weights[far] = torch.rand(topk, generator=gen) + 0.1
    scale = 0.5 + torch.rand(256, width, generator=gen)
    out = torch.full((far + 1, width), float("nan"), dtype=torch.bfloat16, device="cuda")
    rowmap = torch.tensor([far], dtype=torch.int32, device="cuda").view(torch.uint32)
    reader.launch(_rank_regions([reply]), rowmap, ids.to(torch.int32).view(torch.uint32).cuda(), weights.cuda(),
                  scale.cuda(), out, scalars=[1, 1, far + 1])
    torch.cuda.synchronize()
    want = _routed_reference([_decode(reply.cpu(), format, width)], scale, ids[far:], weights[far:],
                             rotated=format == "i8r")
    assert torch.equal(out[far:].cpu(), want)
    assert torch.isnan(out[:far]).all()


def _fill_nonfinite_and_edge_routes(x: torch.Tensor, gen: torch.Generator) -> None:
    """Populate row 0's 8 routes with +-0.0, subnormals, NaN payloads, +-Inf, +-FLT_MAX, and ties (width >= 128)."""
    flt_max = float(torch.finfo(torch.float32).max)
    qnan_pos = torch.tensor(0x7FC00000, dtype=torch.uint32).view(torch.float32)
    qnan_neg = torch.tensor(0xFFC00000, dtype=torch.uint32).view(torch.float32)
    qnan_pay = torch.tensor(0x7FC12345, dtype=torch.uint32).view(torch.float32)
    snan_pay = torch.tensor(0x7F812345, dtype=torch.uint32).view(torch.float32)
    width = x.shape[-1]
    x[0, 0] = -0.0
    x[0, 1] = 0.0
    x[0, 2] = randn(width, generator=gen) * 1e-6
    x[0, 2, :64] = torch.arange(64, dtype=torch.float32) - 31.5
    # NaN lanes: mixed with finite, mixed NaN payloads, all-NaN block, and NaN+0-only block.
    x[0, 3, 0] = qnan_pos
    x[0, 3, 16] = qnan_neg
    x[0, 3, 32] = qnan_pay
    x[0, 3, 48] = snan_pay
    x[0, 3, 64:96] = qnan_pos
    x[0, 3, 96:128] = 0.0
    x[0, 3, 97] = qnan_pos
    # +-Inf lanes (mixed with finite, all-+Inf, all--Inf, and NaN+Inf+0 block).
    x[0, 4, 0] = float("inf")
    x[0, 4, 1] = -float("inf")
    x[0, 4, 32:64] = float("inf")
    x[0, 4, 64:96] = -float("inf")
    x[0, 4, 96:128] = 0.0
    x[0, 4, 97] = qnan_pos
    x[0, 4, 98] = float("inf")
    # +-FLT_MAX lanes (mixed with finite, all-+FLT_MAX, all--FLT_MAX).
    x[0, 5, 0] = flt_max
    x[0, 5, 1] = -flt_max
    x[0, 5, 32:64] = flt_max
    x[0, 5, 64:96] = -flt_max
    # All-NaN row covering positive/negative quiet NaN, payload NaN, and signaling NaN.
    x[0, 6, :] = qnan_pos
    x[0, 6, 1::4] = qnan_neg
    x[0, 6, 2::4] = qnan_pay
    x[0, 6, 3::4] = snan_pay
    # Subnormal / zero-adjacent block beside normal values.
    x[0, 7, :32] = 2.0 ** -140
    x[0, 7, 32:64] = -(2.0 ** -126)
    x[0, 7, 64:96] = 0.0


@pytest.mark.parametrize("format", CODECS)
def test_partial_codec_nonfinite_matches_partial_writer(format):
    """ExpertPartial must be 100% bit-identical to legacy PartialWriter.store on NaN payloads, +-Inf, +-FLT_MAX, +-0.0."""
    require_b12x()
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    from ._partial_writer_oracle import compile_partial_writer_oracle_aot
    with _no_flush_denormal():
        width, rows, topk = 1024, 2, 8
        gen = torch.Generator().manual_seed(1790 + len(format))
        x = randn(rows, topk, width, generator=gen)
        _fill_nonfinite_and_edge_routes(x, gen)
        prog = compile_expert_partial_aot(width=width, topk=topk, format=format, rotated=False)
        ref = compile_partial_writer_oracle_aot(width=width, topk=topk, format=format)
        dtype = torch.bfloat16 if format == "bf16" else torch.uint8
        cols = width if format == "bf16" else prog.geometry["row_bytes"]
        data = x.cuda()
        empty = torch.empty(1, device="cuda")
        rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
        got = torch.empty(rows, topk, cols, dtype=dtype, device="cuda")
        want_gpu = torch.empty_like(got)
        got.view(torch.uint8).fill_(0xA5)
        want_gpu.view(torch.uint8).fill_(0x5A)
        prog.launch(data, empty, empty, empty, rowmap, got, scalars=[rows, rows, 0, 0])
        ref.launch(data, want_gpu, scalars=[rows])
        torch.cuda.synchronize()
        got_u8 = got.cpu().view(torch.uint8)
        want_u8 = want_gpu.cpu().view(torch.uint8)
        assert torch.equal(got_u8, want_u8), f"{format}: ExpertPartial diverged from PartialWriter.store"
        assert torch.equal(got_u8, _encode(x, format).view(torch.uint8)), f"{format}: diverged from CPU _encode"
        # Host-side Int32 grid.x overflow guard rejects region_rows * topk * grid_z >= 2^31 fail-closed.
        with pytest.raises(ValueError, match="grid.x overflow"):
            prog.launch(data, empty, empty, empty, rowmap, got, scalars=[0x7FFF_FFFF, rows, 0, 0])


EDGE_WIDTH_CASES = (
    # bf16: gcd=1 (128, 384, 640, 1152), gcd=2 (256), gcd=4 (512), gcd=8 (1024, 8192)
    ("bf16", 128),
    ("bf16", 256),
    ("bf16", 384),
    ("bf16", 512),
    ("bf16", 640),
    ("bf16", 1024),
    ("bf16", 1152),
    ("bf16", 8192),
    # nvfp4: gcd=2 (256, 768), gcd=4 (512), gcd=8 slabs=1 (1024, 3072), gcd=8 slabs=2 (2048)
    ("nvfp4", 256),
    ("nvfp4", 512),
    ("nvfp4", 768),
    ("nvfp4", 1024),
    ("nvfp4", 2048),
    ("nvfp4", 3072),
    # fp8: gcd=4 (512, 1536), gcd=8 slabs=1 (1024, 3072), gcd=8 slabs=2 (2048)
    ("fp8", 512),
    ("fp8", 1024),
    ("fp8", 1536),
    ("fp8", 2048),
    ("fp8", 3072),
    # i8 / i8r: gcd=8 slabs=1 (1024, 3072) and slabs=2 (2048, 8192)
    ("i8", 1024),
    ("i8", 2048),
    ("i8", 3072),
    ("i8", 8192),
    ("i8r", 1024),
    ("i8r", 2048),
    ("i8r", 3072),
    ("i8r", 8192),
    # nvfp4r: full_smem (<256 v4: 1024, 3072; ==256 v4: 8192) and streaming >8192 (9216, 10240)
    ("nvfp4r", 1024),
    ("nvfp4r", 3072),
    ("nvfp4r", 8192),
    ("nvfp4r", 9216),
    ("nvfp4r", 10240),
)


@pytest.mark.parametrize("format,width", EDGE_WIDTH_CASES)
def test_partial_codec_edge_widths_and_sentinels(format, width):
    """Verify every tile-width / SMEM-staging branch, NaN/+-Inf/+-FLT_MAX, 0xFFFFFFFF/OOB sentinels, and row invariance."""
    require_b12x()
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    with _no_flush_denormal():
        gen = torch.Generator().manual_seed(5740 + width)
        rows, topk = 5, 8
        x = randn(rows, topk, width, generator=gen)
        _fill_nonfinite_and_edge_routes(x, gen)
        expect = _encode(x, format).view(torch.uint8)
        prog = compile_expert_partial_aot(width=width, topk=topk, format=format, rotated=False)
        dtype = torch.bfloat16 if format == "bf16" else torch.uint8
        cols = width if format == "bf16" else prog.geometry["row_bytes"]
        empty = torch.empty(1, device="cuda")
        data = x.cuda()
        rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
        out = torch.empty(rows, topk, cols, dtype=dtype, device="cuda")
        out.view(torch.uint8).fill_(0xA5)
        prog.launch(data, empty, empty, empty, rowmap, out, scalars=[rows, rows, 0, 0])
        torch.cuda.synchronize()
        got = out.cpu().view(torch.uint8)
        assert torch.equal(got, expect)
        # 0xFFFFFFFF sentinel and OOB row >= rows leave their slots untouched.
        sent_map = torch.tensor([0, -1, 2, rows, rows - 1], dtype=torch.int32, device="cuda").view(torch.uint32)
        out_sent = torch.empty_like(out)
        out_sent.view(torch.uint8).fill_(0x55)
        prog.launch(data, empty, empty, empty, sent_map, out_sent, scalars=[rows, rows, 0, 0])
        torch.cuda.synchronize()
        got_sent = out_sent.cpu().view(torch.uint8)
        assert torch.equal(got_sent[0], got[0])
        assert (got_sent[1] == 0x55).all()
        assert torch.equal(got_sent[2], got[2])
        assert (got_sent[3] == 0x55).all()
        assert torch.equal(got_sent[4], got[rows - 1])
        # Single-row launch matches the full-batch output byte-for-byte.
        one = torch.empty(1, topk, cols, dtype=dtype, device="cuda")
        prog.launch(data, empty, empty, empty, rowmap[rows - 1:rows], one, scalars=[1, rows, 0, 0])
        torch.cuda.synchronize()
        assert torch.equal(one.cpu().view(torch.uint8), got[rows - 1:rows])


def test_ergo_reply_timing():
    """Writer and reader time per format at the Ergo prefill shape (set B12X_REPLY_TIMING to a JSON path).

    One Spark rank writes rows x 8 records of 8192 values; the coordinator combines six ranks.
    The difference between "i8" and "i8r" is the cost of the rotation on each side.
    """
    import json
    import os
    import time
    target = os.environ.get("B12X_REPLY_TIMING")
    if not target:
        pytest.skip("set B12X_REPLY_TIMING to a result path to time the reply formats")
    require_b12x()
    from b12x.integration.cuteafd.ergo_exl3_rank import compile_ergo_exl3_partial_aot
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    rows, ranks, topk, width, repeats = int(os.environ.get("B12X_REPLY_TIMING_ROWS", "2752")), 6, 8, 8192, 10
    gen = torch.Generator().manual_seed(543)
    x = randn(rows, topk, width, generator=gen).cuda()
    rowmap = torch.arange(rows, dtype=torch.int32, device="cuda").view(torch.uint32)
    ids = torch.randint(0, 256, (rows, topk), generator=gen).cuda().to(torch.uint32)
    weights = torch.full((rows, topk), 1.0 / topk, device="cuda")
    scale = torch.ones(256, width, device="cuda")
    out = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
    empty = torch.empty(1, device="cuda")

    def timed(launch):
        launch()
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            launch()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1e3)
        return sorted(samples)[len(samples) // 2]

    result = {"device": torch.cuda.get_device_name(), "rows": rows, "ranks": ranks, "formats": {}}
    for format in ("bf16", "fp8", "nvfp4r", "i8", "i8r"):
        writer = compile_ergo_exl3_partial_aot(format=format)
        reader = compile_ergo_tp_combine_aot(format=format)
        stride = writer.geometry["row_bytes"]
        reply = torch.empty(rows, topk, width if format == "bf16" else stride,
                            dtype=torch.bfloat16 if format == "bf16" else torch.uint8, device="cuda")
        write_ms = timed(lambda: writer.launch(x, empty, empty, empty, rowmap, reply, scalars=[rows, rows, 0, 0]))
        # The timed launches did the whole job: the last record is the reference's.
        assert torch.equal(reply[-1].cpu().view(torch.uint8).flatten(),
                           _encode(x[-1].cpu(), format).view(torch.uint8).flatten())
        replies = [reply.clone() for _ in range(ranks)]  # six distinct regions, as six ranks land them
        table = _rank_regions(replies)
        out.fill_(float("nan"))
        read_ms = timed(lambda: reader.launch(table, rowmap, ids, weights, scale, out, scalars=[ranks, rows, rows]))
        assert torch.isfinite(out.float()).all() and out[-1].count_nonzero() > width // 2
        last = _decode(reply[-1:].cpu(), format, width)
        expected = _routed_reference([last] * ranks, scale.cpu(), ids[-1:].cpu().long(), weights[-1:].cpu(),
                                     rotated=format == "i8r")
        assert torch.equal(out[-1:].cpu(), expected), format
        result["formats"][format] = {"row_bytes": stride, "write_ms": round(write_ms, 3), "combine_ms": round(read_ms, 3)}
    import warnings
    warnings.warn("reply timing " + json.dumps(result))  # reaches the log of a passing run
    try:
        with open(target, "w") as handle:
            json.dump(result, handle, indent=1)
    except OSError:
        pass
