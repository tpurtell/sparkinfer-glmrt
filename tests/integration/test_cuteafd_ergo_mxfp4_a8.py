"""Ergo W4A8 (MXFP8 activations x MXFP4 weights) partials against the official checkpoint and Torch.

ERGO_CHECKPOINT points to a local Amazon-FMR/Ergo snapshot (nothing is downloaded).
The oracle follows the A8 contract in ``ergo_mxfp4_a8``: FP8 wire input used as is,
BF16 input quantized with the wire rule, ReLU^2 intermediate quantized to MXFP8.
"""
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard

from ..conftest import require_b12x
from .test_cuteafd_ergo_mxfp4 import _weights, checkpoint  # noqa: F401  (module fixture)
from .test_cuteafd_mxfp4_moe_aot import dequant
from .test_cuteafd_tp_replies import _decode, _encode


def _pow2_ceil(x):
    bits = x.float().contiguous().view(torch.int32)
    bumped = torch.where((bits & 0x7FFFFF) != 0, (bits + 0x800000) & 0x7F800000, bits)
    return bumped.view(torch.float32)


def _mxfp8(x, floor, wire):
    """Per-32 UE8M0 MXFP8 quantize-dequantize. ``wire``: the mxfp8_rows scale rule
    (max(amax, 1e-4) * (1/448)); else max(amax, 448 * 2^-126) / 448."""
    g = x.float().unflatten(-1, (-1, 32))
    amax = g.abs().amax(-1).clamp_min(floor)
    raw = amax * torch.tensor(1.0 / 448, dtype=torch.float32) if wire else amax / 448
    scale = _pow2_ceil(raw)[..., None]
    q = (g / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q.double() * scale.double()).float().reshape_as(x)


def _reference(x, local_ids, planes):
    """x: the GEMM's MXFP8 input values (F32). Returns F32 [rows, 8, 8192] raw down outputs."""
    up, us, down, ds = planes
    result = torch.empty(*local_ids.shape, x.shape[-1])
    for expert in range(len(up)):
        source, slot = (local_ids == expert).nonzero(as_tuple=True)
        u = (x[source].double() @ dequant(up[expert], us[expert]).double().T).float().bfloat16()
        act = (u.float().relu().bfloat16().float() ** 2).bfloat16()
        act = _mxfp8(act, 448 * 2.0 ** -126, wire=False)
        result[source, slot] = (act.double() @ dequant(down[expert], ds[expert]).double().T).float()
    return result


def _compile(width, input_format, format, live_rows=False):
    from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot
    return compile_ergo_mxfp4_a8_partials_aot(slice_width=width, input_format=input_format, format=format,
                                              live_rows=live_rows)


@pytest.mark.parametrize("width,begin,input_format", [
    (672, 3424, "fp8"), (704, 0, "fp8"), (1024, 1024, "fp8"), (2048, 0, "bf16"), (4096, 0, "bf16")])
def test_a8_checkpoint_projections(checkpoint, width, begin, input_format):
    device = require_b12x()
    read, prefix, x, experts, _, local, _ = checkpoint
    planes = _weights(read, prefix, experts, begin, width)
    if input_format == "fp8":
        source_rows = _encode(x, "fp8")
        gemm_input = _decode(source_rows, "fp8", 8192)
    else:
        source_rows = x.bfloat16()
        gemm_input = _mxfp8(source_rows, 1e-4, wire=True)
    expected = _reference(gemm_input, local, planes)
    on_device = tuple(t.to(device) for t in planes)
    repeats = torch.arange(35) % len(x)
    source = source_rows[repeats].to(device)
    ids = local[repeats].to(device)
    permutation = torch.arange(len(repeats) - 1, -1, -1)
    mapped = permutation.to(device=device, dtype=torch.uint32)
    for format in ("bf16", "nvfp4", "fp8", "i8"):
        program = _compile(width, input_format, format)
        scratch = torch.empty(program.scratch_bytes(len(repeats))["scratch"], dtype=torch.uint8, device=device)
        wanted = _encode(expected[repeats[permutation]], format)
        output = torch.empty_like(wanted, device=device)

        def launch(row_map, out, count):
            program.launch(source, ids, *on_device, row_map, out, scratch, scalars=(count, len(repeats)))

        launch(mapped, output, len(repeats))
        observed = _decode(output.cpu(), format, 8192)
        oracle = _decode(wanted, format, 8192)
        assert torch.isfinite(observed).all() and (observed != 0).any()
        # Exact MXFP8 operands; only the K32 tensor-core FP32 summation order (and an
        # output-code rounding tie it can cross) separates the device from the FP64 oracle.
        minimum = 0.99999 if format == "bf16" else (0.999 if format in ("fp8", "i8") else 0.995)
        assert torch.nn.functional.cosine_similarity(observed, oracle, dim=-1).amin() > minimum
        one = torch.empty_like(output[:1])
        for i in (0, 1, 15, 16, len(repeats) - 1):
            launch(mapped[i:i + 1], one, 1)
            assert torch.equal(one, output[i:i + 1])
        # Warm launches above resolved the program; capture, replay and the count-0/1
        # launches below must not compile or load anything.
        with kernel_resolution_guard(f"ergo_a8_{input_format}_w{width}_{format}_graph"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(mapped, output, len(repeats))
            before = output.clone()
            output.zero_()
            graph.replay()
            assert torch.equal(output, before)
            launch(mapped[:0], output, 0)
            assert torch.equal(output, before)
            ids[permutation[0].item(), 0] = -1
            launch(mapped[:1], one, 1)
            assert one[0, 0].count_nonzero() == 0
            assert torch.equal(one[0, 1:], before[0, 1:])
            ids[permutation[0].item(), 0] = local[repeats[permutation[0]], 0].item()


def _concentrated_route_ids(expert0_routes, total_rows):
    flat = torch.ones(total_rows * 8, dtype=torch.int32)
    flat[:expert0_routes] = 0
    return flat.view(total_rows, 8)


@pytest.mark.parametrize("width,begin", [(672, 3424), (704, 0)])
def test_a8_buckets_and_row_invariance(checkpoint, width, begin):
    """Sparse (<=16), mid (17..96), 97..128 and wide (129..192) buckets, a trailing
    expert, the scratch boundary, and bitwise one-row == batch on every bucket."""
    device = require_b12x()
    read, prefix, x, experts, _, _, _ = checkpoint
    planes = _weights(read, prefix, experts, begin, width)
    encoded = _encode(x, "fp8")
    x_dec = _decode(encoded, "fp8", 8192)
    on_device = tuple(t.to(device) for t in planes)
    cases = [_concentrated_route_ids(24, 4), _concentrated_route_ids(100, 14),
             _concentrated_route_ids(136, 19), _concentrated_route_ids(136, 17)]
    for format in ("bf16", "fp8", "nvfp4", "i8"):
        program = _compile(width, "fp8", format)
        for route_ids in cases:
            m = route_ids.shape[0]
            repeats = torch.arange(m) % len(x)
            source = encoded[repeats].to(device)
            ids_dev = route_ids.to(device=device, dtype=torch.int32)
            mapped = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
            scratch = torch.full((program.scratch_bytes(m)["scratch"],), 0xA5, dtype=torch.uint8, device=device)
            wanted = _encode(_reference(x_dec[repeats], route_ids, planes), format)
            output = torch.empty_like(wanted, device=device)
            program.launch(source, ids_dev, *on_device, mapped, output, scratch, scalars=(m, m))
            observed = _decode(output.cpu(), format, 8192)
            oracle = _decode(wanted, format, 8192)
            assert torch.isfinite(observed).all()
            minimum = 0.99999 if format == "bf16" else (0.999 if format in ("fp8", "i8") else 0.995)
            assert torch.nn.functional.cosine_similarity(observed, oracle, dim=-1).amin() > minimum
            one = torch.empty_like(output[:1])
            for r in sorted({0, m // 2, m - 1}):
                program.launch(source, ids_dev, *on_device, mapped[r:r + 1], one, scratch, scalars=(1, m))
                assert torch.equal(one, output[r:r + 1])


@pytest.mark.parametrize("format", ["bf16", "fp8"])
@pytest.mark.parametrize("rows", [1, 8, 64, 128])
def test_a8_live_rows_twin_matches_exact(checkpoint, rows, format):
    """The BF16-input live twin (bucketed decode, m64/m128) keeps the exact program's bits
    for every live count, from launches and from one graph replayed at several counts,
    and never touches the padded rows (NaN input, routed to the active expert 0)."""
    device = require_b12x()
    read, prefix, x, experts, _, local, _ = checkpoint
    width = 2048
    planes = tuple(t.to(device) for t in _weights(read, prefix, experts, 0, width))
    repeats = torch.arange(rows) % len(x)
    source = x.bfloat16()[repeats].to(device)
    ids = local[repeats].to(device)
    mapped = torch.arange(rows, dtype=torch.int32, device=device).view(torch.uint32)
    exact = _compile(width, "bf16", format)
    live = _compile(width, "bf16", format, live_rows=True)
    bucket = 128
    scratch = torch.empty(exact.scratch_bytes(bucket)["scratch"], dtype=torch.uint8, device=device)
    want = torch.empty_like(_encode(torch.zeros(rows, 8, 8192), format), device=device)
    exact.launch(source, ids, *planes, mapped, want, scratch, scalars=(rows, rows))
    padded_source = torch.full((bucket, *source.shape[1:]), float("nan"), dtype=source.dtype, device=device)
    padded_source[:rows] = source
    padded_ids = torch.zeros((bucket, 8), dtype=torch.int32, device=device)
    padded_ids[:rows] = ids
    padded_map = torch.arange(bucket, dtype=torch.int32, device=device).view(torch.uint32)
    got = torch.empty((bucket, *want.shape[1:]), dtype=want.dtype, device=device)
    live_rows = torch.empty(1, dtype=torch.int32, device=device)

    def run(count, replay=None):
        got.fill_(7)
        live_rows.fill_(count)
        if replay is None:
            live.launch(padded_source, padded_ids, *planes, padded_map, got, scratch, live_rows,
                        scalars=(bucket, bucket))
        else:
            replay.replay()
        torch.cuda.synchronize()
        # Rows are independent, so a shorter live prefix keeps the same bits.
        assert torch.equal(got[:count], want[:count])
        assert (got[count:] == 7).all()

    run(rows)  # resolves the live program
    counts = sorted({rows, rows // 2, 0})
    with kernel_resolution_guard(f"ergo_a8_live_{format}_{rows}"):
        for count in counts:
            run(count)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            live.launch(padded_source, padded_ids, *planes, padded_map, got, scratch, live_rows,
                        scalars=(bucket, bucket))
        for count in counts[::-1]:
            run(count, graph)


def _synthetic_planes(experts, width, device):
    """Random MXFP4 planes in the checkpoint layout; E8M0 scales near 2^0 keep values finite."""
    g = torch.Generator().manual_seed(width)
    up = torch.randint(0, 256, (experts, width, 4096), dtype=torch.uint8, generator=g)
    us = torch.randint(118, 124, (experts, width, 256), dtype=torch.uint8, generator=g)
    down = torch.randint(0, 256, (experts, 8192, width // 2), dtype=torch.uint8, generator=g)
    ds = torch.randint(118, 124, (experts, 8192, width // 32), dtype=torch.uint8, generator=g)
    return tuple(t.to(device) for t in (up, us, down, ds))


@pytest.mark.parametrize("activations", ["a8", "a4"])
@pytest.mark.parametrize("width,input_format", [(672, "fp8"), (2048, "bf16")])
def test_synthetic_launch_matrix(activations, width, input_format):
    """Checkpoint-free launches of the A8 programs (and the A4 control) over every row
    bucket, a ragged K32 width and a trailing expert: finite outputs and one-row == batch
    bits. Sized for compute-sanitizer runs on hosts without the checkpoint."""
    device = require_b12x()
    if activations == "a8":
        from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot as compile_
    else:
        from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot as compile_
    planes = _synthetic_planes(2, width, device)
    for format in ("bf16", "fp8", "nvfp4", "i8"):
        program = compile_(slice_width=width, input_format=input_format, format=format)
        for route_ids in (_concentrated_route_ids(5, 2), _concentrated_route_ids(24, 4),
                          _concentrated_route_ids(100, 14), _concentrated_route_ids(136, 19)):
            m = route_ids.shape[0]
            x = torch.randn(m, 8192) * 4
            source = (_encode(x, "fp8") if input_format == "fp8" else x.bfloat16()).to(device)
            ids = route_ids.to(device=device, dtype=torch.int32)
            mapped = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
            scratch = torch.empty(program.scratch_bytes(m)["scratch"], dtype=torch.uint8, device=device)
            out = torch.empty_like(_encode(torch.zeros(m, 8, 8192), format), device=device)
            program.launch(source, ids, *planes, mapped, out, scratch, scalars=(m, m))
            assert torch.isfinite(_decode(out.cpu(), format, 8192)).all()
            one = torch.empty_like(out[:1])
            for r in sorted({0, m - 1}):
                program.launch(source, ids, *planes, mapped[r:r + 1], one, scratch, scalars=(1, m))
                assert torch.equal(one, out[r:r + 1])


@pytest.mark.parametrize("format", ["nvfp4r", "i8r"])
def test_a8_refuses_row_scaled_and_rotated_reply_formats(format):
    """The row-scaled record needs the row maximum before the first tile is stored; the
    epilogue applies no 128-column rotation."""
    from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot
    with pytest.raises(ValueError, match="bf16, nvfp4, fp8 or i8"):
        compile_ergo_mxfp4_a8_partials_aot(slice_width=1024, input_format="fp8", format=format)


@pytest.mark.parametrize("kwargs", [
    dict(slice_width=1040, input_format="fp8"),   # not a 32-multiple
    dict(slice_width=32, input_format="fp8"),     # below the 64-column up tile
    dict(slice_width=1024, input_format="fp8", max_rows=0),
    dict(slice_width=1024, input_format="fp8", max_rows=4097),
    dict(slice_width=1024, input_format="nvfp4"),
    dict(slice_width=1024, input_format="fp8", live_rows=1),  # must be a bool
])
def test_a8_refuses_invalid_geometry(kwargs):
    from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot
    with pytest.raises(ValueError):
        compile_ergo_mxfp4_a8_partials_aot(format="fp8", **kwargs)
