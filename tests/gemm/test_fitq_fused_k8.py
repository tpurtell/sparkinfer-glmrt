"""FITQ 2.0 ``fitq_plain8`` on the fused K8 program (ingress H128 + K8 decode + egress) and the GLM Flash K8 core.

The fused program must equal the unfused FITQ chain (``trellis_input(fitq2_order=True)`` ->
``FitqTrellisLinear`` core -> ``trellis_output``) bit for bit at every row 1..64, exact and live, for every output
dtype; its ingress must write the A16 producer order; and it must read the weights the independent FITQ 2.0 Torch
oracle (``tests/_reference/fitq2_trellis``) decodes. The GLM Flash K8 core (``GlmfK8Decode``) must read the oracle's
weight rows back bit for bit at every route.
"""
import numpy as np
import pytest
import torch

from tests._reference import fitq2_trellis as ref
from tests.gemm.test_fitq_trellis_linear import Weight, produce

CODEBOOK = "fitq_plain8"
OUTPUT_DTYPES = ("bf16", "f32", "raw_f32")
# The ten GLM 5.3 Flash standalone K8 projections (k, n, side).
GLMF_K8 = (
    (4096, 4096, 1), (4096, 4096, 2), (4096, 1536, 1), (4096, 512, 1), (1536, 8192, 1),
    (8192, 4096, 2), (4096, 1024, 1), (1024, 4096, 2), (4096, 6144, 1), (6144, 4096, 2),
)
# Generic shapes: narrow N16, both sides, wide N128 SMEM paths and the vocabulary-head split.
GENERIC = ((1152, 256, 1), (1152, 256, 2), (4096, 12288, 1), (1024, 65664, 1))
LIVE_BUCKETS = (1, 8, 9, 16, 17, 32, 33, 48, 49, 64)


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")


def _bits(tensor):
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


class Chain:
    """One FITQ operand with its unfused three-program chain and fused programs."""

    def __init__(self, k, n, side, max_rows=64, seed=465, srow_dtype=torch.float16):
        from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
        from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

        rng = np.random.default_rng(seed)
        self.k, self.n, self.side, self.max_rows = k, n, side, max_rows
        self.splits = (k + 1023) // 1024
        self.w = Weight(rng, k, n, side, CODEBOOK, srow_dtype)
        self.x = torch.tensor(rng.normal(0, 0.04, (max_rows, k)), device="cuda", dtype=torch.bfloat16)
        self.suh = torch.tensor(np.where(rng.random(k) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
        self.svh = torch.tensor(np.where(rng.random(n) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
        self.limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
        self.rotated = torch.empty((max_rows, k), device="cuda", dtype=torch.bfloat16)
        self.blocks = torch.empty(k // 128, device="cuda", dtype=torch.float16)
        self.pointers = torch.tensor([self.rotated.data_ptr()], device="cuda", dtype=torch.int64)
        self.partial = torch.empty((max_rows, self.splits, n), device="cuda", dtype=torch.float32)
        self.acc = torch.empty((max_rows, n), device="cuda", dtype=torch.float32)
        self.inp = compile_trellis_input_aot(features=k, input_dtype="bf16", max_rows=max_rows, output_dtype="bf16",
                                             fitq2_order=True)
        self.core = compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=8, codebook=CODEBOOK, sharded_side=side,
            fitq_srow_bytes=self.w.srow.element_size(), rotation_count=1, max_rows=max_rows, input_dtype="bf16")
        self.egress = {}

    def unfused(self, rows, output_dtype):
        from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot

        self.partial.fill_(float("nan"))
        self.acc.fill_(float("nan"))
        self.inp.launch(self.x, self.suh, self.rotated, self.blocks, scalars=(rows, self.limit))
        self.core.launch(self.pointers, self.w.payload, self.blocks, self.partial.flatten(),
                         self.acc.flatten(), scalars=(rows, 0, self.limit))
        if output_dtype == "raw_f32":
            return self.acc[:rows].clone()
        if output_dtype not in self.egress:
            self.egress[output_dtype] = compile_trellis_output_aot(
                features=self.n, output_dtype=output_dtype, max_rows=self.max_rows)
        out = torch.empty((self.max_rows, self.n), device="cuda",
                          dtype=torch.bfloat16 if output_dtype == "bf16" else torch.float32)
        self.egress[output_dtype].launch(self.acc, self.svh, out, scalars=(rows, self.limit))
        return out[:rows].clone()

    def fused(self, output_dtype, live_rows=False):
        return Fused(self, output_dtype, live_rows)


class Fused:
    def __init__(self, chain, output_dtype, live_rows):
        from b12x.gemm.trellis_linear._fused_k8 import fused_scratch_bytes
        from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot

        c = self.c = chain
        self.output_dtype, self.live = output_dtype, live_rows
        self.program = compile_trellis_linear_fused_aot(
            input_features=c.k, output_features=c.n, bits=8, codebook=CODEBOOK, sharded_side=c.side,
            fitq_srow_bytes=c.w.srow.element_size(), max_rows=c.max_rows, input_dtype="bf16",
            output_dtype=output_dtype, live_rows=live_rows)
        self.scratch = torch.empty(fused_scratch_bytes(c.max_rows, c.k, c.n), device="cuda", dtype=torch.uint8)
        self.out = torch.empty((c.max_rows, c.n), device="cuda",
                               dtype=torch.bfloat16 if output_dtype == "bf16" else torch.float32)
        self.live_rows = torch.zeros(1, device="cuda", dtype=torch.int32)

    def launch(self, rows, live=None, limit=None):
        c = self.c
        self.scratch.fill_(0xFF)
        self.out.fill_(float("nan"))
        tail = ()
        if self.live:
            self.live_rows.fill_(rows if live is None else live)
            tail = (self.live_rows,)
        svh = () if self.output_dtype == "raw_f32" else (c.svh,)
        self.program.launch(c.x, c.w.payload, c.suh, *svh, self.scratch, self.out.flatten(), *tail,
                            scalars=(rows, c.limit if limit is None else limit))
        return self.out

    def rotated(self, rows):
        """The fused ingress's BF16 rotated inputs (scratch tail, A16 producer order) of a ``rows`` launch."""
        c = self.c
        start = rows * c.splits * c.n * 4
        return self.scratch[start:start + rows * c.k * 2].view(torch.bfloat16).reshape(rows, c.k)


def _check_chain(chain):
    for output_dtype in OUTPUT_DTYPES:
        exact = chain.fused(output_dtype)
        live = chain.fused(output_dtype, live_rows=True)
        reference = {rows: chain.unfused(rows, output_dtype) for rows in range(1, 65)}
        for rows in range(1, 65):
            out = exact.launch(rows)
            assert torch.equal(_bits(out[:rows]), _bits(reference[rows])), (output_dtype, rows)
            assert torch.isnan(out[rows:]).all(), (output_dtype, rows)
            # The unfused chain itself is row invariant.
            assert torch.equal(_bits(reference[rows]), _bits(reference[64][:rows])), (output_dtype, rows)
        for bucket in LIVE_BUCKETS:
            for count in sorted({0, 1, bucket // 2, bucket - 1, bucket}):
                out = live.launch(bucket, live=count)
                assert torch.equal(_bits(out[:count]), _bits(reference[64][:count])), (output_dtype, bucket, count)
                assert torch.isnan(out[count:]).all(), (output_dtype, bucket, count)
        # A live count above the bucket is clamped to the bucket.
        out = live.launch(16, live=40)
        assert torch.equal(_bits(out[:16]), _bits(reference[64][:16]))
        assert torch.isnan(out[16:]).all()


@pytest.mark.parametrize("k,n,side", GLMF_K8)
def test_glmf_shapes_fused_equals_unfused_chain_bitwise(k, n, side):
    _check_chain(Chain(k, n, side))


@pytest.mark.parametrize("k,n,side", GENERIC)
def test_generic_shapes_fused_equals_unfused_chain_bitwise(k, n, side):
    _check_chain(Chain(k, n, side))


def test_rows_to_129_cta_limits_and_graph_replay():
    c = Chain(4096, 8192, 1, max_rows=129)
    for output_dtype in OUTPUT_DTYPES:
        fused = c.fused(output_dtype)
        expected = c.unfused(129, output_dtype)
        for rows in (1, 17, 64, 65, 100, 128, 129):
            for limit in (1, 48, c.limit):
                out = fused.launch(rows, limit=limit)
                assert torch.equal(_bits(out[:rows]), _bits(expected[:rows])), (output_dtype, rows, limit)
                assert torch.isnan(out[rows:]).all()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused.launch(33)
        for _ in range(3):
            fused.out.fill_(float("nan"))
            graph.replay()
            assert torch.equal(_bits(fused.out[:33]), _bits(expected[:33]))
            assert torch.isnan(fused.out[33:]).all()


def _hadamard64(x):
    y = x.double().clone().reshape(*x.shape[:-1], -1, 128)
    for width in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(*y.shape[:-1], -1, 2, width)
        a, b = z[..., 0, :].clone(), z[..., 1, :].clone()
        z[..., 0, :], z[..., 1, :] = a + b, a - b
    return (y / 128.**.5).reshape_as(x)


@pytest.mark.parametrize("k,n,side", ((4096, 1536, 1), (6144, 4096, 2), (1152, 256, 2)))
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_fused_reads_oracle_weights(k, n, side, srow_dtype):
    """Raw F32 against the oracle on the program's own rotated inputs; F32 against the composed W."""
    c = Chain(k, n, side, srow_dtype=srow_dtype)
    rows = 64
    # The oracle's rotated weight: Wr = fl32(s * (u - 128)), FP64 products (plain8 engine scale: s).
    assert torch.equal(ref.engine_scale(c.w.srow, ref.PLAIN8), c.w.srow.to(torch.float32))
    wr = c.w.fragments.double() * c.w.scale.double()[None, :]
    raw = c.fused("raw_f32")
    got = raw.launch(rows)[:rows].cpu().double()
    # Position j of the producer-ordered rotated rows holds physical input index[j].
    wr_rows = wr[ref.a16_perm_index(k)]
    exact = raw.rotated(rows).cpu().double() @ wr_rows
    error = (torch.linalg.vector_norm(got - exact) / torch.linalg.vector_norm(exact)).item()
    assert error <= 1e-5, error
    # Without the row scales the result is far off: the egress applies them.
    unscaled = raw.rotated(rows).cpu().double() @ c.w.fragments.double()[ref.a16_perm_index(k)]
    assert (torch.linalg.vector_norm(got - unscaled) / torch.linalg.vector_norm(unscaled)).item() > 0.1
    # Composed forward, layout section 1: W = diag(suh) H128 Wr H128 diag(svh).
    full = _hadamard64(wr.T).T
    full = full * c.suh.cpu().double()[:, None]
    full = _hadamard64(full) * c.svh.cpu().double()[None, :]
    got = c.fused("f32").launch(rows)[:rows].cpu().double()
    exact = c.x[:rows].cpu().double() @ full
    error = (torch.linalg.vector_norm(got - exact) / torch.linalg.vector_norm(exact)).item()
    assert error < 4e-3, error


@pytest.mark.parametrize("k,n,side", ((4096, 512, 1), (1024, 4096, 2), (6144, 4096, 2)))
def test_fused_ingress_writes_the_a16_producer_order(k, n, side):
    """The fused ingress stores each 16-wide chunk in m16n8k16 logical k order: the natural-order ``trellis_input``
    rows permuted by the oracle's ``A16_K_PERM``, bit for bit, and those of ``trellis_input(fitq2_order=True)``."""
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    c = Chain(k, n, side)
    natural = compile_trellis_input_aot(features=k, input_dtype="bf16", max_rows=c.max_rows, output_dtype="bf16")
    plain = torch.empty_like(c.rotated)
    fused = c.fused("bf16")
    for rows in (1, 9, 64):
        natural.launch(c.x, c.suh, plain, c.blocks, scalars=(rows, c.limit))
        c.inp.launch(c.x, c.suh, c.rotated, c.blocks, scalars=(rows, c.limit))
        fused.launch(rows)
        got = _bits(fused.rotated(rows))
        assert torch.equal(got, _bits(ref.a16_permute(plain[:rows]))), rows
        assert torch.equal(got, _bits(c.rotated[:rows])), rows


@pytest.mark.parametrize("k,n,side", GLMF_K8)
@pytest.mark.parametrize("srow_dtype", [torch.float16, torch.float32])
def test_glmf_k8_core_reads_oracle_weight_rows_bitwise(k, n, side, srow_dtype):
    """``GlmfK8Decode`` (rotation_count 1, every R <= 64 route): one-hot producer-ordered rows read the oracle's weight
    rows back as one FP32 product ``fragment * fl32(srow)``; random rows match the oracle to 1e-5."""
    from b12x.gemm.trellis_linear._glmf_k8 import is_glmf_k8_mcg
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot, geometry

    rng = np.random.default_rng(k + n + side)
    rows_cap = 64
    common = dict(sharded_side=side, bits=8, codebook=CODEBOOK, rotation_count=1, max_rows=rows_cap,
                  input_dtype="bf16")
    assert is_glmf_k8_mcg(geometry(k, n, **common))
    w = Weight(rng, k, n, side, CODEBOOK, srow_dtype)
    program = compile_trellis_linear_aot(input_features=k, output_features=n, fitq_srow_bytes=w.srow.element_size(),
                                         **common)
    xk = torch.empty((rows_cap, k), device="cuda", dtype=torch.bfloat16)
    inputs = torch.tensor([xk.data_ptr()], dtype=torch.int64, device="cuda")
    scales = torch.ones(k // 128, dtype=torch.float16, device="cuda")
    partial = torch.empty((rows_cap, (k + 1023) // 1024, n), dtype=torch.float32, device="cuda")
    output = torch.empty((rows_cap, n), dtype=torch.float32, device="cuda")
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    def run(x, rows):
        produce(x, xk)
        output.fill_(float("nan"))
        program.launch(inputs, w.payload, scales, partial.flatten(), output.flatten(), scalars=(rows, 0, limit))
        torch.cuda.synchronize()
        assert torch.isnan(output[rows:]).all(), rows
        return output[:rows].cpu()

    picks = torch.randperm(k, generator=torch.Generator().manual_seed(k + n))[:rows_cap]
    onehot = torch.zeros((rows_cap, k), device="cuda", dtype=torch.bfloat16)
    onehot[torch.arange(rows_cap), picks.cuda()] = 1.0
    expected = w.fragments[picks].to(torch.float32) * w.scale[None, :]
    x = torch.tensor(rng.normal(0, .1, (rows_cap, k)), device="cuda", dtype=torch.bfloat16)
    exact = x.cpu().double() @ w.exact()
    for rows in (1, 2, 7, 8, 9, 16, 17, 32, 33, 48, 49, 64):
        assert torch.equal(run(onehot, rows).view(torch.int32), expected[:rows].view(torch.int32)), rows
        got = run(x, rows).double()
        error = (torch.linalg.vector_norm(got - exact[:rows]) / torch.linalg.vector_norm(exact[:rows])).item()
        assert error <= 1e-5, (rows, error)
