"""MC-FITQ native trellis linear against the independent Torch CPU oracle."""
import numpy as np
import pytest
import torch

from tests._reference import fitq_trellis as ref

CODEBOOKS = ("fitq_t4", "fitq_q4k6", "fitq_plain8")


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")


def _fragments(raw, codebook, k, n, side):
    """Integer fragments ``[k, n]`` of a native payload (128-wide shards on ``side``)."""
    def unit(chunk, projection, hidden):
        tiles = ref.tile_matrix(ref.engine_fragments(chunk.tobytes(), codebook))
        return ref.unit_matrix(tiles, projection, hidden)
    if side == 1:
        return torch.cat([unit(chunk, "gate", k) for chunk in raw.reshape(n // 128, -1)], dim=1)
    return torch.cat([unit(chunk, "down", n) for chunk in raw.reshape(k // 128, -1)], dim=0)


class Weight:
    """One random FITQ operand: tiles, row scales, and the oracle's rotated weight."""

    def __init__(self, rng, k, n, side, codebook, srow_dtype=torch.float16):
        self.raw = rng.integers(0, 256, k * n // 256 * ref.TILE_WORDS[codebook] * 4, dtype=np.uint8)
        self.srow = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=srow_dtype)
        tail = np.frombuffer(self.srow.numpy().tobytes(), dtype=np.uint8)
        self.payload = torch.tensor(np.concatenate([self.raw, tail]), dtype=torch.uint8, device="cuda")
        self.fragments = _fragments(self.raw, codebook, k, n, side)
        self.scale = ref.engine_scale(self.srow, codebook)

    def exact(self):
        return self.fragments.double() * self.scale.double()[None, :]


class Case:
    def __init__(self, codebook, k=1152, n=256, side=1, rows=512, input_dtype="bf16",
                 live_rows=False, block_scales=True, srow_dtype=torch.float16):
        from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
        rng = np.random.default_rng(444)
        self.k, self.n, self.live = k, n, live_rows
        self.w = Weight(rng, k, n, side, codebook, srow_dtype)
        dtype = torch.bfloat16 if input_dtype == "bf16" else torch.float16
        self.x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=dtype)
        self.other_x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=dtype)
        self.inputs = torch.tensor([self.other_x.data_ptr(), self.x.data_ptr()], dtype=torch.int64, device="cuda")
        blocks = rng.uniform(.5, 2, k // 128) if block_scales else np.ones(k // 128)
        self.scales = torch.tensor(blocks, dtype=torch.float16, device="cuda")
        self.partial = torch.empty((rows, (k + 1023) // 1024, n), dtype=torch.float32, device="cuda")
        self.output = torch.empty((rows, n), dtype=torch.float32, device="cuda")
        self.live_rows = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.program = compile_trellis_linear_aot(
            input_features=k, output_features=n, sharded_side=side,
            bits=ref.DENSE_PLANAR.get(codebook, ref.BITS[codebook]),
            codebook=codebook, rotation_count=2, max_rows=rows, input_dtype=input_dtype,
            live_rows=live_rows, fitq_srow_bytes=self.w.srow.element_size())

    def reference(self, x):
        weight = self.w.exact() * self.scales.cpu().double().repeat_interleave(128)[:, None]
        return x.cpu().double() @ weight

    def launch(self, rows, limit=188 * 4, rotation=1, live=None):
        tail = ()
        if self.live:
            self.live_rows.fill_(rows if live is None else live)
            tail = (self.live_rows,)
        self.program.launch(self.inputs, self.w.payload, self.scales,
                            self.partial.flatten(), self.output.flatten(), *tail,
                            scalars=(rows, rotation, limit))


def _decode_probe(codebook, staged):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import from_dlpack
    from cuda.bindings import driver as cuda
    from b12x._lib.intrinsics import ld_global_nc_u32
    from b12x.gemm.trellis_linear._fitq import (
        fitq_k6_pair_words_to_half2x4, fitq_t4_own_word_to_half2x4)
    from b12x.gemm.trellis_linear._native import _dequant_k8_words_to_half2x4, decode_tile

    bits = ref.BITS[codebook]

    @cute.kernel
    def decode(payload: cute.Tensor, output: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        lane, tile = Int32(lane), Int32(tile)
        base = Int64(payload.iterator.toint()) + tile.to(Int64) * Int64(32 * bits)
        if cutlass.const_expr(not staged):
            values = decode_tile(Int64(payload.iterator.toint()), tile, lane, bits, False, codebook)
        elif cutlass.const_expr(bits == 4):
            # The K4 producers hold one tile word per lane.
            values = fitq_t4_own_word_to_half2x4(ld_global_nc_u32(base + lane.to(Int64) * Int64(4)), lane)
        elif cutlass.const_expr(bits == 6):
            # The K6 producers hold tile words 3j + (l & 1) and the next one.
            first = base + ((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))).to(Int64) * Int64(4)
            values = fitq_k6_pair_words_to_half2x4(
                ld_global_nc_u32(first), ld_global_nc_u32(first + Int64(4)), lane, codebook)
        else:
            u0 = ld_global_nc_u32(base + lane.to(Int64) * Int64(8))
            u1 = ld_global_nc_u32(base + lane.to(Int64) * Int64(8) + Int64(4))
            values = _dequant_k8_words_to_half2x4(u0, u0, u1, codebook)
        for j in cutlass.range_constexpr(4):
            output[tile * 128 + lane * 4 + j] = values[j]

    @cute.jit
    def probe(payload: cute.Tensor, output: cute.Tensor, stream):
        decode(payload, output).launch(grid=(4096, 1, 1), block=(32, 1, 1), stream=stream)

    raw = np.random.default_rng(444).integers(0, 256, 4096 * 32 * bits, dtype=np.uint8)
    if codebook == "fitq_q4k6":
        # Code 240 is too rare for random tiles (about one value in two million): decode the tiles that hold it.
        golden = np.frombuffer(ref.q4k6_golden()["trellis_i16"], dtype=np.uint8)
        raw[:golden.size] = golden
    p = torch.tensor(raw, device="cuda")
    out = torch.empty(4096 * 128, dtype=torch.uint32, device="cuda")
    pv, ov = from_dlpack(p), from_dlpack(out)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cute.compile(probe, pv, ov, stream)(pv, ov, stream)
    return raw, out.view(torch.float16).cpu().reshape(4096, 256)


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize("staged", [False, True])
def test_decoded_fragments_bitwise_equal_reference(codebook, staged):
    raw, values = _decode_probe(codebook, staged)
    expected = ref.engine_fragments(raw.tobytes(), codebook)
    # Fragment halves are in the tile's value order: p = 8 * lane + half.
    assert torch.equal(values.view(torch.int16), expected.to(torch.float16).view(torch.int16))
    # The whole code range of the code type is exercised.
    codes = ref.decode_codes(raw.tobytes(), codebook)
    assert (int(codes.min()), int(codes.max())) == (0, {"fitq_t4": 57, "fitq_q4k6": 240, "fitq_plain8": 255}[codebook])


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("input_dtype", ["f16", "bf16"])
def test_gemm_rows_of_decoded_weight_bitwise(codebook, side, input_dtype):
    """One-hot inputs read weight rows back: fragment * (srow * unit / 2), one FP32 product."""
    c = Case(codebook, side=side, input_dtype=input_dtype, rows=256, block_scales=False)
    picks = torch.randperm(c.k, generator=torch.Generator().manual_seed(444))[:256]
    c.x.zero_()
    c.x[torch.arange(256), picks.cuda()] = 1.0
    expected = c.w.fragments[picks].to(torch.float32) * c.w.scale[None, :]
    for rows in (1, 16, 17, 33, 49, 64, 129, 130, 256):
        c.output.fill_(float("nan"))
        c.launch(rows)
        assert torch.equal(c.output[:rows].cpu().view(torch.int32), expected[:rows].view(torch.int32))
        assert torch.isnan(c.output[rows:]).all()


@pytest.mark.parametrize("codebook", (*CODEBOOKS, *ref.DENSE_PLANAR))
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("input_dtype", ["f16", "bf16"])
def test_accuracy_rows_and_cta_invariance(codebook, side, input_dtype):
    c = Case(codebook, side=side, input_dtype=input_dtype)
    c.launch(64, rotation=0)
    other_expected = c.output[:64].clone()
    c.launch(64)
    expected = c.output[:64].clone()
    assert not torch.equal(other_expected, expected)
    for got, x in ((other_expected, c.other_x[:64]), (expected, c.x[:64])):
        exact = c.reference(x)
        error = torch.linalg.vector_norm(got.cpu().double() - exact) / torch.linalg.vector_norm(exact)
        assert error <= 1e-5, error.item()
    for rows in (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 36, 48, 49, 63, 64):
        for limit in (1, 48, 170 * 4, 188 * 4):
            c.partial.fill_(float("nan"))
            c.output.fill_(float("nan"))
            c.launch(rows, limit, rotation=rows % 2)
            selected = expected if rows % 2 else other_expected
            assert torch.equal(c.output[:rows].view(torch.int32), selected[:rows].view(torch.int32))
            assert torch.isnan(c.output[rows:]).all()
    for rows in (129, 130, 257, 512):
        c.output.fill_(float("nan"))
        c.launch(rows)
        exact = c.reference(c.x[:rows])
        error = torch.linalg.vector_norm(c.output[:rows].cpu().double() - exact) / torch.linalg.vector_norm(exact)
        assert error <= 1e-5, error.item()
        assert torch.equal(c.output[:64].view(torch.int32), expected.view(torch.int32))
        assert torch.isnan(c.output[rows:]).all()


@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_graph_replay_and_invalid_launch(codebook):
    c = Case(codebook, k=1152, n=128, rows=256)
    for graph_rows in (17, 200):
        c.launch(graph_rows)
        expected = c.output[:graph_rows].clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            c.launch(graph_rows)
        for _ in range(3):
            c.partial.fill_(float("nan"))
            c.output.fill_(float("nan"))
            graph.replay()
            assert torch.equal(c.output[:graph_rows].view(torch.int32), expected.view(torch.int32))
            assert torch.isnan(c.output[graph_rows:]).all()
    for rows, rotation, limit in ((0, 0, 1), (257, 0, 1), (1, -1, 1), (1, 2, 1), (1, 0, 0)):
        c.output.fill_(float("nan"))
        c.launch(rows, limit, rotation)
        assert torch.isnan(c.output).all()


@pytest.mark.parametrize("codebook", (*CODEBOOKS, *ref.DENSE_PLANAR))
@pytest.mark.parametrize("side", [1, 2])
def test_live_128_graph_matches_single_rows(codebook, side):
    from b12x._lib.runtime_control import kernel_resolution_guard

    exact = Case(codebook, rows=128, side=side, srow_dtype=torch.float32)
    live = Case(codebook, rows=128, side=side, srow_dtype=torch.float32, live_rows=True)
    expected = torch.empty_like(exact.output)
    original = exact.x.clone()
    for i in range(128):
        exact.x[0].copy_(original[i])
        exact.launch(1)
        expected[i].copy_(exact.output[0])
    exact.x.copy_(original)
    assert torch.isfinite(expected).all() and expected.count_nonzero()
    live.launch(128)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("FITQ live count reuses one compiled program"):
        with torch.cuda.graph(graph):
            # Keep the count write outside capture so replay sees each update.
            live.program.launch(live.inputs, live.w.payload, live.scales, live.partial.flatten(),
                                live.output.flatten(), live.live_rows, scalars=(128, 1, 188 * 4))
        for count in range(129):
            live.live_rows.fill_(count)
            for case in (exact, live):
                case.output.fill_(float("nan"))
                case.partial.fill_(float("nan"))
                if case is live:
                    graph.replay()
                else:
                    exact.launch(count)
                assert torch.equal(case.output[:count].view(torch.int32), expected[:count].view(torch.int32)), count
                assert torch.isnan(case.output[count:]).all(), count
        for bucket in (65, 96, 127, 128):
            live.output.fill_(float("nan"))
            live.launch(bucket, limit=1, live=bucket + 1)
            assert torch.equal(live.output[:bucket].view(torch.int32), expected[:bucket].view(torch.int32))
            assert torch.isnan(live.output[bucket:]).all()


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize("side", [1, 2])
def test_live_rows_match_exact_rows_and_leave_padding(codebook, side):
    exact = Case(codebook, side=side, rows=64)
    live = Case(codebook, side=side, rows=64, live_rows=True)
    exact.launch(64)
    expected = exact.output.clone()
    for bucket in (1, 8, 16, 17, 32, 33, 48, 49, 64):
        for count in sorted({0, 1, bucket // 2, bucket - 1, bucket}):
            live.partial.fill_(float("nan"))
            live.output.fill_(float("nan"))
            live.launch(bucket, live=count)
            assert torch.equal(live.output[:count].view(torch.int32), expected[:count].view(torch.int32))
            assert torch.isnan(live.output[count:]).all()
    # A live count above the bucket is clamped to the bucket.
    live.output.fill_(float("nan"))
    live.launch(16, live=40)
    assert torch.equal(live.output[:16].view(torch.int32), expected[:16].view(torch.int32))
    assert torch.isnan(live.output[16:]).all()


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("input_dtype", ["f16", "bf16"])
def test_grouped_matches_standalone_bitwise_with_graph_replay(codebook, side, input_dtype):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rng = np.random.default_rng(273)
    k, n, max_rows, bits = 1152, 256, 512, ref.BITS[codebook]
    splits = (k + 1023) // 1024
    dtype = torch.bfloat16 if input_dtype == "bf16" else torch.float16
    rotations = [torch.tensor(rng.normal(0, 0.1, (max_rows, k)), device="cuda", dtype=dtype) for _ in range(4)]
    inputs = torch.tensor([t.data_ptr() for t in rotations], device="cuda", dtype=torch.int64)
    weights = [Weight(rng, k, n, side, codebook) for _ in range(4)]
    payloads = [w.payload for w in weights]
    scales = [torch.tensor(rng.uniform(0.5, 2.0, k // 128), device="cuda", dtype=torch.float16) for _ in range(4)]
    standalone_partial = torch.empty((max_rows, splits, n), device="cuda", dtype=torch.float32)
    standalone_outputs = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(4)]
    grouped_partial = torch.empty((4, max_rows, splits, n), device="cuda", dtype=torch.float32)
    grouped_outputs = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(4)]
    common = dict(input_features=k, output_features=n, bits=bits, codebook=codebook,
                  sharded_side=side, rotation_count=4, max_rows=max_rows, input_dtype=input_dtype)
    standalone = compile_trellis_linear_aot(groups=1, **common)
    grouped = compile_trellis_linear_aot(groups=4, **common)

    def run_standalone(rows, limit):
        for i in range(4):
            standalone.launch(inputs, payloads[i], scales[i], standalone_partial.flatten(),
                              standalone_outputs[i].flatten(), scalars=(rows, i, limit))

    def run_grouped(rows, limit, rotation_id=0):
        grouped.launch(inputs, *payloads, *scales, grouped_partial.flatten(),
                       *(out.flatten() for out in grouped_outputs), scalars=(rows, rotation_id, limit))

    with kernel_resolution_guard("grouped fitq trellis linear uses precompiled kernels"):
        for rows in (1, 8, 16, 17, 32, 33, 36, 48, 49, 63, 64, 129, 130, 255, 256, 257, 512):
            for limit in (48, 188 * 4):
                for out in standalone_outputs + grouped_outputs:
                    out.fill_(float("nan"))
                run_standalone(rows, limit)
                run_grouped(rows, limit)
                for i in range(4):
                    assert torch.equal(grouped_outputs[i][:rows].view(torch.int32),
                                       standalone_outputs[i][:rows].view(torch.int32))
                    assert torch.isnan(grouped_outputs[i][rows:]).all()
        for i in range(4):
            block = scales[i].cpu().double().repeat_interleave(128)[:, None]
            exact = rotations[i].cpu().double() @ (weights[i].exact() * block)
            error = torch.linalg.vector_norm(grouped_outputs[i].cpu().double() - exact) / torch.linalg.vector_norm(exact)
            assert error <= 1e-5, (i, error.item())
        for graph_rows in (8, 36, 130):
            run_standalone(graph_rows, 188 * 4)
            expected = [out[:graph_rows].clone() for out in standalone_outputs]
            run_grouped(graph_rows, 188 * 4)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_grouped(graph_rows, 188 * 4)
            for _ in range(3):
                for out in grouped_outputs:
                    out.fill_(float("nan"))
                graph.replay()
                for i in range(4):
                    assert torch.equal(grouped_outputs[i][:graph_rows].view(torch.int32), expected[i].view(torch.int32))
                    assert torch.isnan(grouped_outputs[i][graph_rows:]).all()


@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_grouped_live_rows_match_exact_rows(codebook):
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rng = np.random.default_rng(316)
    k, n, max_rows, bits = 1152, 256, 64, ref.BITS[codebook]
    splits = (k + 1023) // 1024
    rotations = [torch.tensor(rng.normal(0, 0.1, (max_rows, k)), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    inputs = torch.tensor([t.data_ptr() for t in rotations], device="cuda", dtype=torch.int64)
    payloads = [Weight(rng, k, n, 1, codebook).payload for _ in range(4)]
    scales = [torch.tensor(rng.uniform(0.5, 2.0, k // 128), device="cuda", dtype=torch.float16) for _ in range(4)]
    partial = torch.empty((4, max_rows, splits, n), device="cuda", dtype=torch.float32)
    outputs = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(4)]
    live_rows = torch.zeros(1, dtype=torch.int32, device="cuda")
    common = dict(input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=1,
                  rotation_count=4, max_rows=max_rows, groups=4, input_dtype="bf16")
    exact = compile_trellis_linear_aot(**common)
    live = compile_trellis_linear_aot(live_rows=True, **common)
    exact.launch(inputs, *payloads, *scales, partial.flatten(), *(o.flatten() for o in outputs),
                 scalars=(64, 0, 188 * 4))
    expected = [o.clone() for o in outputs]
    for bucket in (8, 16, 17, 32, 33, 48, 49, 64):
        for count in sorted({0, 1, bucket // 2, bucket}):
            for o in outputs:
                o.fill_(float("nan"))
            live_rows.fill_(count)
            live.launch(inputs, *payloads, *scales, partial.flatten(), *(o.flatten() for o in outputs),
                        live_rows, scalars=(bucket, 0, 188 * 4))
            for i in range(4):
                assert torch.equal(outputs[i][:count].view(torch.int32), expected[i][:count].view(torch.int32))
                assert torch.isnan(outputs[i][count:]).all()


@pytest.mark.parametrize("codebook,k,n,side", [
    ("fitq_t4", 2048, 1536, 1), ("fitq_t4", 1536, 2048, 2),      # routed-expert K4 shapes
    ("fitq_q4k6", 2048, 6144, 1), ("fitq_q4k6", 6144, 2048, 2),
    ("fitq_plain8", 2048, 6144, 1), ("fitq_plain8", 6144, 2048, 2),  # K8 core projections
])
def test_core_shapes_against_reference(codebook, k, n, side):
    c = Case(codebook, k=k, n=n, side=side, rows=192)
    c.launch(64)
    expected = c.output[:64].clone()
    for rows in (1, 16, 33, 64, 192):
        c.output.fill_(float("nan"))
        c.launch(rows)
        exact = c.reference(c.x[:rows])
        error = torch.linalg.vector_norm(c.output[:rows].cpu().double() - exact) / torch.linalg.vector_norm(exact)
        assert error <= 1e-5, error.item()
        assert torch.equal(c.output[:min(rows, 64)].view(torch.int32), expected[:min(rows, 64)].view(torch.int32))
        assert torch.isnan(c.output[rows:]).all()


@pytest.mark.parametrize("k,n,side", [
    (4096, 512, 1), (4096, 1536, 1), (3072, 1024, 2), (4096, 2048, 1), (4096, 4096, 1), (4096, 4096, 2), (3072, 6144, 1)])
def test_k6_decode_buckets_of_three_and_four_splits(k, n, side):
    """Every decode bucket of the GLM-5.3-Flash input width, static and live, returns the same bits: the buckets take
    different kernels by output width."""
    c = Case("fitq_q4k6", k=k, n=n, side=side, rows=64)
    c.launch(64)
    expected, exact = c.output.clone(), c.reference(c.x)
    error = torch.linalg.vector_norm(expected.cpu().double() - exact) / torch.linalg.vector_norm(exact)
    assert error <= 1e-5, error.item()
    live = Case("fitq_q4k6", k=k, n=n, side=side, rows=64, live_rows=True)
    for rows in (1, 7, 8, 9, 12, 15, 16, 17, 32, 33, 48, 49, 64):
        for case, count in ((c, rows), (live, rows), (live, rows // 2)):
            case.output.fill_(float("nan"))
            case.launch(rows, live=count)
            assert torch.equal(case.output[:count].view(torch.int32), expected[:count].view(torch.int32)), (rows, count)
            assert torch.isnan(case.output[count:]).all(), (rows, count)


def _route_rows(geometry, max_rows):
    """Both sides of every arithmetic edge of a program, plus the prefill edge."""
    from b12x.gemm.trellis_linear._native import decode_route_thresholds
    edges = set(decode_route_thresholds(geometry)) | {8, 16, 32, 48, 64, 65, 96, 127, 129}
    return sorted(r for r in {1, max_rows} | edges | {e + 1 for e in edges} if r <= max_rows)


@pytest.mark.parametrize("codebook", (*CODEBOOKS, *ref.DENSE_PLANAR))
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("live_rows", [False, True])
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_every_route_reads_reference_weights_bitwise(codebook, side, groups, live_rows, srow_dtype):
    """Each program route (narrow, wide, prefill; grouped; live) against the oracle's weights."""
    from b12x.gemm.trellis_linear._native import live_rows_unsupported
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot, geometry

    rng = np.random.default_rng(1212)
    k, n, bits = 1152, 256, ref.DENSE_PLANAR.get(codebook, ref.BITS[codebook])
    max_rows = 128 if live_rows else 256
    common = dict(input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
                  rotation_count=4, max_rows=max_rows, groups=groups, input_dtype="bf16",
                  fitq_srow_bytes=4 if srow_dtype == torch.float32 else 2)
    g = geometry(**{key: value for key, value in common.items()})
    if live_rows and live_rows_unsupported(g) is not None:
        with pytest.raises(ValueError):
            compile_trellis_linear_aot(live_rows=True, **common)
        return
    program = compile_trellis_linear_aot(live_rows=live_rows, **common)
    weights = [Weight(rng, k, n, side, codebook, srow_dtype) for _ in range(groups)]
    picks = [torch.randperm(k, generator=torch.Generator().manual_seed(7 + i))[:max_rows] for i in range(4)]
    xs = []
    for pick in picks:
        x = torch.zeros((max_rows, k), device="cuda", dtype=torch.bfloat16)
        x[torch.arange(max_rows), pick.cuda()] = 1.0
        xs.append(x)
    inputs = torch.tensor([x.data_ptr() for x in xs], device="cuda", dtype=torch.int64)
    ones = [torch.ones(k // 128, device="cuda", dtype=torch.float16) for _ in range(groups)]
    partial = torch.empty((groups, max_rows, (k + 1023) // 1024, n), device="cuda", dtype=torch.float32)
    outputs = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(groups)]
    live = torch.zeros(1, dtype=torch.int32, device="cuda")
    rotation = 0 if groups == 4 else 2
    expected = [(w.fragments[picks[i if groups == 4 else rotation]].to(torch.float32) * w.scale[None, :])
                for i, w in enumerate(weights)]
    for rows in _route_rows(g, max_rows):
        count = max(1, rows - 1) if live_rows else rows
        for out in outputs:
            out.fill_(float("nan"))
        live.fill_(count)
        program.launch(inputs, *(w.payload for w in weights), *ones, partial.flatten(),
                       *(out.flatten() for out in outputs), *((live,) if live_rows else ()),
                       scalars=(rows, rotation, 188 * 4))
        for out, want in zip(outputs, expected):
            assert torch.equal(out[:count].cpu().view(torch.int32), want[:count].view(torch.int32)), rows
            assert torch.isnan(out[count:]).all(), rows


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize(
    "k,n,side,rows,cta_limit",
    [
        # Exercises FitqPrefill128x96Full mode=5 on SM120 (N=4096 m=512 -> 172 CTAs)
        # and tail_mode=5 on SM121 (96 p128 + 43 p128x96).
        (1024, 4096, 1, 512, 188 * 4),
        (1024, 4096, 1, 512, 48 * 4),
        # Exercises FitqPrefill128x96Full mode=5 on SM121 (N=1024 m=512 -> 44 CTAs)
        # and SM120 split-K p64_sk (N=1024/1536 m=512 with splits>1).
        (2048, 1024, 1, 512, 48 * 4),
        (2048, 1536, 1, 512, 188 * 4),
        # Non-multiple-of-128 rows on sharded_side=2 exercising general m_start + N-tail clamping.
        (1024, 1024, 2, 450, 48 * 4),
    ],
)
def test_prefill_128x96_and_wide_modes_against_reference(codebook, k, n, side, rows, cta_limit):
    """General 128x96 WS prefill and wide-mode dispatch match FP64 oracle and preserve NaN tail."""
    max_rows = rows + 17
    c = Case(codebook, k=k, n=n, side=side, rows=max_rows, input_dtype="bf16")
    c.output.fill_(float("nan"))
    c.launch(rows, limit=cta_limit)
    exact = c.reference(c.x[:rows])
    got = c.output[:rows].cpu()
    assert torch.isfinite(got).all()
    error = torch.linalg.vector_norm(got.double() - exact) / torch.linalg.vector_norm(exact)
    assert error <= 1e-5, f"{codebook} {k}x{n} s{side} m={rows} lim={cta_limit}: err={error.item()}"
    assert torch.isnan(c.output[rows:]).all()

