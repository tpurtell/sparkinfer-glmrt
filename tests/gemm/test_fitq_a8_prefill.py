"""Explicit opt-in INT8 IMMA (A8) prefill on FITQ 2.0 tiles against the independent Torch CPU oracle (#1037).

The rotated-input programs read activations in the A16 producer order (``ref.A16_K_PERM`` per 16-wide chunk, what
``trellis_input`` writes for FITQ 2.0); the fused H128 programs read raw natural ``x``."""

import numpy as np
import pytest
import torch

from tests._reference import fitq2_trellis as ref

CODEBOOKS = ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k4p5", "fitq_q3k5", "fitq_q3k5p5")


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")


def produce(x: torch.Tensor) -> torch.Tensor:
    """Natural-order activations as the producer writes them for FITQ 2.0 (chunk position ``j`` holds input
    ``A16_K_PERM[j]``)."""
    return torch.index_select(x, -1, ref.a16_perm_index(x.shape[-1]).to(x.device))


class _FitqWeight:
    """One random FITQ 2.0 operand: staged tiles, row scales, and the oracle's fragment matrix ``[k, n]``."""

    def __init__(self, rng: np.random.Generator, k: int, n: int, side: int, codebook: str, srow_dtype=torch.float16):
        raw, q = ref.dense_tiles(rng, k * n // 256, codebook)
        self.raw = np.frombuffer(raw, dtype=np.uint8)
        self.srow = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=srow_dtype)
        tail = np.frombuffer(self.srow.numpy().tobytes(), dtype=np.uint8)
        self.payload = torch.tensor(np.concatenate([self.raw, tail]), dtype=torch.uint8, device="cuda")
        self.fragments = ref.dense_matrix(q, codebook, k, n, side)
        self.scale = ref.engine_scale(self.srow, ref.DENSE_CODE[codebook])

    def exact(self) -> torch.Tensor:
        return self.fragments.double() * self.scale.double()[None, :]


@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_a8_s8_decoders_exact_reference(codebook: str):
    """The A8 producers' tile loads + s8 decode give every lane's two IMMA B registers of 2.0 tiles bit-for-bit."""
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import from_dlpack
    from cuda.bindings import driver as cuda

    from b12x.gemm.trellis_linear._fitq_a8 import (
        _a8_fitq_decode_s8,
        _a8_fitq_lane_byte,
        _a8_fitq_lane_consts,
        _a8_fitq_load_words,
    )

    tiles = 4096
    tile_bytes = 4 * ref.dense_tile_words(codebook)

    @cute.kernel
    def probe_k(payload: cute.Tensor, output: cute.Tensor):
        lane = Int32(cute.arch.thread_idx()[0])
        tile = Int32(cute.arch.block_idx()[0])
        lane_byte, fine_delta = _a8_fitq_lane_byte(lane, codebook)
        consts = _a8_fitq_lane_consts(lane, codebook)
        p0 = payload.iterator.toint() + tile.to(Int64) * Int64(tile_bytes) + lane_byte.to(Int64)
        words = _a8_fitq_load_words(p0, 0, fine_delta, codebook, lane)
        w0, w1 = _a8_fitq_decode_s8(words, consts, codebook)
        output[tile * Int32(64) + lane * Int32(2)] = w0
        output[tile * Int32(64) + lane * Int32(2) + Int32(1)] = w1

    @cute.jit
    def probe(payload: cute.Tensor, output: cute.Tensor, stream):
        probe_k(payload, output).launch(grid=(tiles, 1, 1), block=(32, 1, 1), stream=stream)

    rng = np.random.default_rng(447)
    words = None
    if codebook == "fitq_q4k6":
        # Code 240 is too rare for random tiles: tile 0 holds it.
        words = rng.integers(0, 1 << 32, (tiles, ref.dense_tile_words(codebook)), dtype=np.uint32)
        words[0] = ref.fq6_max_tile()
    raw, q = ref.dense_tiles(rng, tiles, codebook, words)
    p = torch.tensor(np.frombuffer(raw, dtype=np.uint8), device="cuda")
    out = torch.empty(tiles * 64, dtype=torch.uint32, device="cuda")
    pv, ov = from_dlpack(p), from_dlpack(out)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cute.compile(probe, pv, ov, stream)(pv, ov, stream)

    got = out.view(torch.int32).cpu().to(torch.int64).reshape(tiles, 32, 2) & 0xFFFFFFFF
    assert torch.equal(got, ref.lane_fragments(q, ref.DENSE_CODE[codebook])["s8"])
    if codebook in ("fitq_t4", "fitq_q4k6", "fitq_plain8"):
        assert (int(q.min()), int(q.max())) == (0, {"fitq_t4": 57, "fitq_q4k6": 240, "fitq_plain8": 255}[codebook])


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize(
    "k,n,side,rows,cta_limit",
    [
        # Exercises prefill_64_a8 (narrow N, non-multiple-of-64 rows)
        (640, 256, 1, 130, 188 * 4),
        # Exercises prefill_128_a8 (wide N, non-multiple-of-128 rows; sms=4 forces 128x128 path)
        (1024, 1024, 1, 259, 4 * 4),
        # Exercises sharded_side=2 (down-projection unit layout; sms=4 forces 128x128 path)
        (1024, 512, 2, 256, 4 * 4),
        # Long K, medium N on 188 SMs: SM120 64x128 TMA-B with 2-way split-K + reduce
        (8192, 4096, 1, 192, 188 * 4),
    ],
)
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_fitq_a8_exact_on_quantized_inputs(codebook: str, k: int, n: int, side: int, rows: int, cta_limit: int, srow_dtype):
    """When BF16 inputs already lie on the per-(row, K128) int8 grid, A8 IMMA matches FP64 oracle to FP32 precision.

    The program reads the producer order; the reference multiplies the natural-order activations."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_aot

    rng = np.random.default_rng(4470 + k + n + side)
    w = _FitqWeight(rng, k, n, side, codebook, srow_dtype)
    # Build BF16 inputs that are exact integer multiples in [-127, 127] with max |x|=127 per (row, K128)
    # so dynamic quantization incurs ZERO rounding error.
    x_int = rng.integers(-64, 65, (rows, k // 128, 128), dtype=np.int32)
    x_int[:, :, 0] = 127
    x_bf16 = torch.tensor(x_int.reshape(rows, k), dtype=torch.bfloat16, device="cuda")
    x_prod = produce(x_bf16)
    other_x = torch.zeros_like(x_bf16)
    inputs = torch.tensor([other_x.data_ptr(), x_prod.data_ptr()], dtype=torch.int64, device="cuda")
    scales = torch.tensor(rng.uniform(0.5, 2.0, k // 128), dtype=torch.float16, device="cuda")

    prog = compile_trellis_linear_a8_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook,
        fitq_srow_bytes=w.srow.element_size(),
        sharded_side=side, rotation_count=2, max_rows=512, input_dtype="bf16",
    )
    scratch = torch.empty(prog.scratch["scratch"](512), dtype=torch.uint8, device="cuda")
    output = torch.full((rows, n), float("nan"), dtype=torch.float32, device="cuda")
    prog.launch(inputs, w.payload, scales, scratch, output.flatten(), scalars=(rows, 1, cta_limit))
    torch.cuda.synchronize()

    ref_w = w.exact() * scales.cpu().double().repeat_interleave(128)[:, None]
    expected = (x_bf16.cpu().double() @ ref_w).float()
    got = output.cpu()
    assert torch.isfinite(got).all()
    rel_l2 = float(torch.linalg.norm(got - expected) / torch.linalg.norm(expected))
    assert rel_l2 < 1e-5, f"{codebook} {k}x{n} s{side} rows={rows}: rel_l2={rel_l2:.3e}"


@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_fitq_a8_gaussian_accuracy_and_graph_replay(codebook: str):
    """Realistic BF16 Gaussian activations achieve high cosine / low KL and replay cleanly inside CUDA graphs."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_aot

    k, n, side, max_rows = 1024, 1024, 1, 512
    rng = np.random.default_rng(4479)
    w = _FitqWeight(rng, k, n, side, codebook)
    x_bf16 = torch.tensor(rng.normal(0.0, 0.25, (max_rows, k)), dtype=torch.bfloat16, device="cuda")
    x_prod = produce(x_bf16)
    inputs = torch.tensor([x_prod.data_ptr()], dtype=torch.int64, device="cuda")
    scales = torch.tensor(rng.uniform(0.5, 2.0, k // 128), dtype=torch.float16, device="cuda")

    prog = compile_trellis_linear_a8_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook,
        sharded_side=side, rotation_count=1, max_rows=max_rows, input_dtype="bf16",
    )
    scratch = torch.empty(prog.scratch["scratch"](max_rows), dtype=torch.uint8, device="cuda")
    output = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    cta_limit = sms * 4

    # Warmup & eager check across multiple live row counts with the same compiled callable
    ref_w = w.exact() * scales.cpu().double().repeat_interleave(128)[:, None]
    for rows in (128, 512):
        output.fill_(float("nan"))
        prog.launch(inputs, w.payload, scales, scratch, output[:rows].flatten(), scalars=(rows, 0, cta_limit))
        torch.cuda.synchronize()
        got = output[:rows].cpu()
        expected = (x_bf16[:rows].cpu().double() @ ref_w).float()
        assert torch.isfinite(got).all()
        rel_l2 = float(torch.linalg.norm(got - expected) / torch.linalg.norm(expected))
        cos = float(torch.nn.functional.cosine_similarity(got.flatten(), expected.flatten(), dim=0))
        # Normalized softmax KL proxy (temperature-scaled unit-variance logits)
        scale_t = float(expected.std().clamp_min(1e-6))
        p = torch.softmax(expected / scale_t, dim=-1)
        q = torch.softmax(got / scale_t, dim=-1)
        kl = float((p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))).sum(dim=-1).mean())
        # Theoretical per-K128 int8 Gaussian noise floor: E[max_128 |Z|] / (127 * sqrt(12)) ~= 0.00643.
        assert rel_l2 < 8e-3, f"{codebook} rows={rows}: rel_l2={rel_l2}"
        assert cos > 0.99995, f"{codebook} rows={rows}: cos={cos}"
        assert kl < 1e-3, f"{codebook} rows={rows}: kl={kl}"

    # CUDA graph capture and replay with zero allocations
    graph_out = torch.full((max_rows, n), -999.0, dtype=torch.float32, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        prog.launch(inputs, w.payload, scales, scratch, graph_out.flatten(), scalars=(max_rows, 0, cta_limit))
    graph_out.fill_(-999.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, output)


def _had128_cpu_double(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal H128 along the last dimension in FP64."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h = torch.from_numpy(h / np.sqrt(128.0))
    orig = x.shape
    return (x.reshape(-1, 128).double() @ h).reshape(orig)


@pytest.mark.parametrize("codebook", CODEBOOKS)
@pytest.mark.parametrize("k,n,side", [(1024, 1536, 1), (1024, 512, 2)])
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_fitq_h128_a8_fused_and_prequant_match_oracle_and_graph(codebook: str, k: int, n: int, side: int, srow_dtype):
    """Fused H128+A8 and split ingress+prequant (raw natural ``x``) match bit-identically, meet accuracy bounds, and
    graph-replay."""
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_input_a8_aot,
        compile_trellis_linear_a8_prequant_aot,
        compile_trellis_linear_h128_a8_aot,
    )

    max_rows = 512
    rng = np.random.default_rng(4477 + k + n + side)
    w = _FitqWeight(rng, k, n, side, codebook, srow_dtype)
    x_raw = torch.tensor(rng.normal(0.0, 0.25, (max_rows, k)), dtype=torch.bfloat16, device="cuda")
    suh = torch.tensor(rng.choice([-1.0, 1.0], k).astype(np.float16), dtype=torch.float16, device="cuda")

    fused = compile_trellis_linear_h128_a8_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook,
        fitq_srow_bytes=w.srow.element_size(),
        sharded_side=side, max_rows=max_rows, input_dtype="bf16",
    )
    ingress = compile_trellis_input_a8_aot(
        features=k, codebook=codebook, max_rows=max_rows,
    )
    preq = compile_trellis_linear_a8_prequant_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook,
        fitq_srow_bytes=w.srow.element_size(),
        sharded_side=side, max_rows=max_rows, input_dtype="bf16",
    )

    scratch_fused = torch.empty(fused.scratch["scratch"](max_rows), dtype=torch.uint8, device="cuda")
    scratch_ing = torch.empty(ingress.scratch["scratch"](max_rows), dtype=torch.uint8, device="cuda")
    out_fused = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")
    out_preq = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")
    cta_limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    x_rot_exact = _had128_cpu_double(x_raw.cpu().double() * suh.cpu().double()[None, :])
    ref_w = w.exact()

    for rows in (130, 512):
        out_fused.fill_(float("nan"))
        out_preq.fill_(float("nan"))
        fused.launch(x_raw, suh, w.payload, scratch_fused, out_fused[:rows].flatten(), scalars=(rows, cta_limit))
        ingress.launch(x_raw, suh, scratch_ing, scalars=(rows, cta_limit))
        preq.launch(w.payload, scratch_ing, out_preq[:rows].flatten(), scalars=(rows, cta_limit))
        torch.cuda.synchronize()

        assert torch.equal(out_fused[:rows].view(torch.int32), out_preq[:rows].view(torch.int32))
        got = out_fused[:rows].cpu()
        expected = (x_rot_exact[:rows] @ ref_w).float()
        assert torch.isfinite(got).all()
        rel_l2 = float(torch.linalg.norm(got - expected) / torch.linalg.norm(expected))
        cos = float(torch.nn.functional.cosine_similarity(got.flatten(), expected.flatten(), dim=0))
        scale_t = float(expected.std().clamp_min(1e-6))
        p = torch.softmax(expected / scale_t, dim=-1)
        q = torch.softmax(got / scale_t, dim=-1)
        kl = float((p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))).sum(dim=-1).mean())
        assert rel_l2 < 8e-3, f"{codebook} fused rows={rows}: rel_l2={rel_l2}"
        assert cos > 0.99995, f"{codebook} fused rows={rows}: cos={cos}"
        assert kl < 1e-3, f"{codebook} fused rows={rows}: kl={kl}"

    # Zero-allocation CUDA graph capture and replay
    g_out = torch.full((max_rows, n), -999.0, dtype=torch.float32, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused.launch(x_raw, suh, w.payload, scratch_fused, g_out.flatten(), scalars=(max_rows, cta_limit))
    g_out.fill_(-999.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out_fused)

