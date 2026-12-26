"""FITQ 2.0 dense trellis linear against the independent Torch CPU oracle (2.0 tile order, #1037)."""
import functools
import numpy as np
import pytest
import torch

from tests._reference import fitq2_trellis as ref

CODEBOOKS = ("fitq_t4", "fitq_q4k6", "fitq_plain8")
DENSE_PLANAR = ("fitq_fq2", "fitq_q3k2p5", "fitq_fq3", "fitq_q2k3p5", "fitq_q3k4p5", "fitq_q3k5", "fitq_q3k5p5")


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")


@functools.lru_cache(maxsize=None)
def _perm_index(k, device):
    """Device copy of the producer permutation, made once outside any graph capture."""
    return ref.a16_perm_index(k).to(device)


def produce(x, out=None):
    """Activations as the producer writes them for FITQ 2.0 A16 consumers: each 16-wide chunk in the m16n8k16 logical
    k order (``ref.A16_K_PERM``)."""
    index = _perm_index(x.shape[-1], x.device)
    return torch.index_select(x, -1, index, out=out) if out is not None else torch.index_select(x, -1, index)


class Weight:
    """One random FITQ 2.0 operand: staged tiles, row scales, and the oracle's rotated weight."""

    def __init__(self, rng, k, n, side, codebook, srow_dtype=torch.float32):
        raw, q = ref.dense_tiles(rng, k * n // 256, codebook)
        self.raw = np.frombuffer(raw, dtype=np.uint8)
        self.srow = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=srow_dtype)
        tail = np.frombuffer(self.srow.numpy().tobytes(), dtype=np.uint8)
        self.payload = torch.tensor(np.concatenate([self.raw, tail]), dtype=torch.uint8, device="cuda")
        self.fragments = ref.dense_matrix(q, codebook, k, n, side)
        self.scale = ref.engine_scale(self.srow, ref.DENSE_CODE[codebook])

    def exact(self):
        return self.fragments.double() * self.scale.double()[None, :]


class Case:
    """``x`` / ``other_x`` hold natural-order activations (tests edit them); ``launch`` writes the producer order into
    the rotated buffers the program reads."""

    def __init__(self, codebook, k=1152, n=256, side=1, rows=512, input_dtype="bf16",
                 live_rows=False, block_scales=True, srow_dtype=torch.float32):
        from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
        rng = np.random.default_rng(444)
        self.k, self.n, self.live = k, n, live_rows
        self.w = Weight(rng, k, n, side, codebook, srow_dtype)
        dtype = torch.bfloat16 if input_dtype == "bf16" else torch.float16
        self.x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=dtype)
        self.other_x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=dtype)
        self.xk, self.other_xk = torch.empty_like(self.x), torch.empty_like(self.x)
        self.inputs = torch.tensor([self.other_xk.data_ptr(), self.xk.data_ptr()], dtype=torch.int64, device="cuda")
        blocks = rng.uniform(.5, 2, k // 128) if block_scales else np.ones(k // 128)
        self.scales = torch.tensor(blocks, dtype=torch.float16, device="cuda")
        self.partial = torch.empty((rows, (k + 1023) // 1024, n), dtype=torch.float32, device="cuda")
        self.output = torch.empty((rows, n), dtype=torch.float32, device="cuda")
        self.live_rows = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.program = compile_trellis_linear_aot(
            input_features=k, output_features=n, sharded_side=side, bits=ref.DENSE_BITS[codebook],
            codebook=codebook, rotation_count=2, max_rows=rows, input_dtype=input_dtype,
            live_rows=live_rows)

    def reference(self, x):
        weight = self.w.exact() * self.scales.cpu().double().repeat_interleave(128)[:, None]
        return x.cpu().double() @ weight

    def produce(self):
        produce(self.x, self.xk)
        produce(self.other_x, self.other_xk)

    def launch(self, rows, limit=188 * 4, rotation=1, live=None):
        self.produce()
        tail = ()
        if self.live:
            self.live_rows.fill_(rows if live is None else live)
            tail = (self.live_rows,)
        self.program.launch(self.inputs, self.w.payload, self.scales,
                            self.partial.flatten(), self.output.flatten(), *tail,
                            scalars=(rows, rotation, limit))


def _decode_probe(codebook, dtype):
    """Every lane's fragments of 4096 staged tiles through the dense kernels' decode (``_fitq2``)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import from_dlpack
    from cuda.bindings import driver as cuda
    from b12x._lib.intrinsics import ld_global_nc_v2_u32
    from b12x.gemm.trellis_linear._fitq import fitq_plain8_to_bf16x2x4, fitq_plain8_to_half2x4
    from b12x.gemm.trellis_linear._fitq2 import fitq2_lane_consts, fitq2_lane_word_offsets, fitq2_split_decode

    tile_bytes = 4 * ref.dense_tile_words(codebook)

    @cute.kernel
    def decode(payload: cute.Tensor, output: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        lane, tile = Int32(lane), Int32(tile)
        base = Int64(payload.iterator.toint()) + tile.to(Int64) * Int64(tile_bytes)
        first, second = fitq2_lane_word_offsets(lane, codebook)
        u0, u1 = ld_global_nc_v2_u32(base + first.to(Int64))
        if cutlass.const_expr(codebook == "fitq_plain8"):
            if cutlass.const_expr(dtype == "bf16"):
                values = fitq_plain8_to_bf16x2x4(u0, u1)
            else:
                values = fitq_plain8_to_half2x4(u0, u1)
        else:
            f0, f1 = ld_global_nc_v2_u32(base + second.to(Int64))
            values = fitq2_split_decode(u0, u1, f0, f1, fitq2_lane_consts(lane, codebook), codebook, dtype)
        for j in cutlass.range_constexpr(len(values)):
            output[tile * Int32(32 * len(values)) + lane * Int32(len(values)) + Int32(j)] = values[j]

    @cute.jit
    def probe(payload: cute.Tensor, output: cute.Tensor, stream):
        decode(payload, output).launch(grid=(4096, 1, 1), block=(32, 1, 1), stream=stream)

    rng = np.random.default_rng(444)
    words = None
    if codebook == "fitq_q4k6":
        # Code 240 is too rare for random tiles (about one value in two million): tile 0 holds it.
        words = rng.integers(0, 1 << 32, (4096, ref.dense_tile_words(codebook)), dtype=np.uint32)
        words[0] = ref.fq6_max_tile()
    raw, q = ref.dense_tiles(rng, 4096, codebook, words)
    regs = 2 if dtype == "s8" else 4
    p = torch.tensor(np.frombuffer(raw, dtype=np.uint8), device="cuda")
    out = torch.empty(4096 * 32 * regs, dtype=torch.uint32, device="cuda")
    pv, ov = from_dlpack(p), from_dlpack(out)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cute.compile(probe, pv, ov, stream)(pv, ov, stream)
    return q, out.view(torch.int32).cpu().to(torch.int64).reshape(4096, 32, regs) & 0xFFFFFFFF


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize("dtype", ["f16", "bf16", "bf16_i2f", "s8"])
def test_decoded_fragments_bitwise_equal_reference(codebook, dtype):
    if codebook == "fitq_plain8" and dtype in ("bf16_i2f", "s8"):
        pytest.skip("plain8 uses lane-order staging")
    q, regs = _decode_probe(codebook, dtype)
    code = ref.DENSE_CODE[codebook]
    want = ref.lane_fragments(q, code)
    if dtype == "s8":
        assert torch.equal(regs, want["s8"])
    elif dtype == "f16":
        steps = ref.bf16_fragment(q, code).reshape(4096, 64, 4)[:, ref.code_lane_steps(code), :].to(torch.float16)
        halves = steps.view(torch.int16).to(torch.int64) & 0xFFFF
        assert torch.equal(regs, (halves[..., 0::2] | (halves[..., 1::2] << 16)).flatten(-2))
    else:
        assert torch.equal(regs, want["bf16"])
    # The whole code range of the code type is exercised.
    assert (int(q.min()), int(q.max())) == (0, {"fitq_t4": 57, "fitq_q4k6": 240, "fitq_plain8": 255}[codebook])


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


@pytest.mark.parametrize("codebook", (*CODEBOOKS, *DENSE_PLANAR))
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


@pytest.mark.parametrize("codebook", (*CODEBOOKS, *DENSE_PLANAR))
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
    k, n, max_rows, bits = 1152, 256, 512, ref.DENSE_BITS[codebook]
    splits = (k + 1023) // 1024
    dtype = torch.bfloat16 if input_dtype == "bf16" else torch.float16
    rotations = [torch.tensor(rng.normal(0, 0.1, (max_rows, k)), device="cuda", dtype=dtype) for _ in range(4)]
    produced = [produce(t) for t in rotations]
    inputs = torch.tensor([t.data_ptr() for t in produced], device="cuda", dtype=torch.int64)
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
    k, n, max_rows, bits = 1152, 256, 64, ref.DENSE_BITS[codebook]
    splits = (k + 1023) // 1024
    rotations = [produce(torch.tensor(rng.normal(0, 0.1, (max_rows, k)), device="cuda", dtype=torch.bfloat16))
                 for _ in range(4)]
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
    (4096, 512, 1), (4096, 1536, 1), (3072, 1024, 2), (4096, 2048, 1), (4096, 4096, 1), (4096, 4096, 2), (3072, 6144, 1),
    (6656, 19968, 1), (19968, 6656, 1), (9984, 6656, 2), (1152, 2048, 1)])
def test_k6_decode_buckets_with_split_k(k, n, side):
    """Check static and live buckets for GLM Flash, Glimmer and a one-block final split."""
    c = Case("fitq_q4k6", k=k, n=n, side=side, rows=64)
    c.launch(64)
    expected, exact = c.output.clone(), c.reference(c.x)
    error = torch.linalg.vector_norm(expected.cpu().double() - exact) / torch.linalg.vector_norm(exact)
    assert error <= 1e-5, error.item()
    live = Case("fitq_q4k6", k=k, n=n, side=side, rows=64, live_rows=True)
    for rows in (1, 7, 8, 9, 12, 15, 16, 17, 32, 33, 48, 49, 64):
        # Force a CTA to reuse the same stage after the one-block final
        # split. With the default 752 CTAs each of the 64 tasks runs once
        # on a fresh CTA and never exercises the fence between tasks.
        limits = (752, 1, 7) if k == 1152 and rows in (48, 64) else (752,)
        for case, count in ((c, rows), (live, rows), (live, rows // 2)):
            for limit in limits:
                case.output.fill_(float("nan"))
                case.launch(rows, live=count, limit=limit)
                bits = case.output[:count].view(torch.int32)
                assert torch.equal(bits, expected[:count].view(torch.int32)), (rows, count, limit)
                assert torch.isnan(case.output[count:]).all(), (rows, count, limit)


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize("k,n,side", [(2048, 1536, 1), (4096, 4096, 1), (6144, 2048, 2), (2048, 12288, 1)])
def test_decode_routes_wide_outputs_bitwise(codebook, k, n, side):
    """Decode buckets (rows <= 64) of output widths that take the SM120 decode kernels: one-hot rows read the oracle's
    weight rows back bit for bit, static and live."""
    rng = np.random.default_rng(31)
    for live in (False, True):
        c = Case(codebook, k=k, n=n, side=side, rows=64, live_rows=live, block_scales=False,
                 srow_dtype=torch.float32)
        picks = torch.from_numpy(rng.permutation(k)[:64])
        c.x.zero_()
        c.x[torch.arange(64), picks.cuda()] = 1.0
        expected = c.w.fragments[picks].to(torch.float32) * c.w.scale[None, :]
        for rows in (1, 5, 8, 9, 16, 17, 32, 33, 48, 49, 64):
            c.output.fill_(float("nan"))
            c.launch(rows, live=max(1, rows - 1) if live else None)
            count = max(1, rows - 1) if live else rows
            assert torch.equal(c.output[:count].cpu().view(torch.int32), expected[:count].view(torch.int32)), rows
            assert torch.isnan(c.output[count:]).all(), rows


def _route_rows(geometry, max_rows):
    """Both sides of every arithmetic edge of a program, plus the prefill edge."""
    from b12x.gemm.trellis_linear._native import decode_route_thresholds
    edges = set(decode_route_thresholds(geometry)) | {8, 16, 32, 48, 64, 65, 96, 127, 129}
    return sorted(r for r in {1, max_rows} | edges | {e + 1 for e in edges} if r <= max_rows)


@pytest.mark.parametrize("codebook", (*CODEBOOKS, *DENSE_PLANAR))
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("live_rows", [False, True])
@pytest.mark.parametrize("srow_dtype", [torch.float32])
def test_every_route_reads_reference_weights_bitwise(codebook, side, groups, live_rows, srow_dtype):
    """Each program route (narrow, wide, prefill; grouped; live) against the oracle's weights."""
    from b12x.gemm.trellis_linear._native import live_rows_unsupported
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot, geometry

    rng = np.random.default_rng(1212)
    k, n, bits = 1152, 256, ref.DENSE_BITS[codebook]
    max_rows = 128 if live_rows else 256
    common = dict(input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
                  rotation_count=4, max_rows=max_rows, groups=groups, input_dtype="bf16")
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
        xs.append(produce(x))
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

