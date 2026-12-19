"""Input rotations wider than 128 against a dense F64 oracle.

``tests._reference.wide_rotation`` builds ``H_R`` from bit parity and multiplies densely; the weights come from the
independent tile decoder ``tests._reference.fitq_trellis``. Nothing of the kernels' butterflies is in the oracle.
"""
import numpy as np
import pytest
import torch

from tests._reference import fitq_trellis as ref
from tests._reference import wide_rotation as wide
from tests.gemm.test_fitq_trellis_linear import Weight


def _sm12x_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in ((12, 0), (12, 1))


gpu = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")
MAX_ROWS = 4096
ROWS = (1, 2, 3, 4, 5, 63, 64, 130, 1000, 4095, 4096)
PREFILL_ROWS = (130, 512, 1000, 4096)
# (features, rotation) of the packages: Qwen4-35B-A3B, then GLM-5.3-Flash (q_b rotates 1536 inputs in three blocks).
WIDTHS = [pytest.param(*w, id=f"{model}-{w[0]}r{w[1]}") for model, w in (
    ("qwen", (2048, 2048)), ("glm", (4096, 4096)), ("glm", (1536, 512)))]
# Wide core projections (k, n, rotation), every one sharded side 1. Qwen4: shared gate / up and k / v, index q / k, z,
# qkv (the LM head has the same input step and a 248320-wide core). GLM: an attention or MLP input, q_b.
SHAPES = [pytest.param(*s, id=f"{model}-{s[0]}x{s[1]}r{s[2]}") for model, s in (
    ("qwen", (2048, 512, 2048)), ("qwen", (2048, 640, 2048)), ("qwen", (2048, 4096, 2048)),
    ("qwen", (2048, 8192, 2048)), ("glm", (4096, 4096, 4096)), ("glm", (1536, 16384, 512)))]
CODES = ("fitq_plain8", "fitq_q4k6", "fitq_q3k5")
KINDS = ("normal", "hot", "tails")


def _limit():
    return torch.cuda.get_device_properties(0).multi_processor_count * 4


def _signs(rng, features, magnitude=False):
    signs = np.where(rng.random(features) < 0.5, -1.0, 1.0)
    if magnitude:
        signs = signs * rng.uniform(0.05, 3.0, features)
    return torch.tensor(signs.astype(np.float16), device="cuda")


def _inputs(kind, features, seed=843):
    """BF16 rows: Gaussian, a few hot channels, heavy tails, or every unit vector (which reads out ``H_R`` itself)."""
    rng = np.random.default_rng(seed)
    if kind == "unit":
        return torch.eye(features, dtype=torch.bfloat16, device="cuda")
    x = rng.normal(0, 0.2, (MAX_ROWS, features))
    if kind == "hot":
        x[:, rng.choice(features, 3, replace=False)] *= 400.0
    elif kind == "tails":
        x = rng.standard_t(2.0, (MAX_ROWS, features)) * 0.05
    return torch.tensor(x, dtype=torch.float32, device="cuda").bfloat16()


def _assert_rounded(got, exact, mantissa_bits, label, min_exponent=-200):
    """Each value is ``exact`` rounded once, after F32 arithmetic whose error is far below the stored precision."""
    got = got.double()
    assert torch.isfinite(got).all(), label
    exponent = torch.floor(torch.log2(torch.maximum(got.abs(), exact.abs()).clamp_min(1e-300))).clamp_min(min_exponent)
    ulp = torch.exp2(exponent - mantissa_bits)
    norm = exact.norm(dim=-1, keepdim=True)
    excess = ((got - exact).abs() - 0.5 * ulp) / norm.clamp_min(1e-300)
    assert excess.max() < 5e-7, (label, float(excess.max()))


def _bits(tensor):
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _replay(launch, out, expected):
    """A CUDA graph of ``launch`` repeats the eager bits."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(expected))


def test_oracle_factors():
    """The oracle itself: orthonormal, symmetric, Sylvester, and ``H_R = H_m (x) H_128``."""
    for order in (4, 128, 512, 2048, 4096):
        h = wide.hadamard(order)
        # The definition entry by entry at sampled places, with Python integers.
        for i, j in np.random.default_rng(order).integers(0, order, (200, 2)).tolist():
            assert h[i, j] * np.sqrt(order) == pytest.approx((-1) ** (i & j).bit_count(), abs=1e-12)
        assert torch.allclose(h @ h, torch.eye(order, dtype=torch.float64), atol=1e-12)
        assert torch.equal(h, h.T)
        if order > 128:
            assert torch.allclose(h, torch.kron(wide.hadamard(order // 128), wide.hadamard(128)), atol=1e-15)
    x = torch.tensor(np.random.default_rng(1).normal(size=(3, 4096)))
    suh = torch.tensor(np.random.default_rng(2).choice([-1.0, 1.0], 4096))
    for rotation in (512, 2048, 4096):
        torch.testing.assert_close(wide.rotate(wide.mix(x, suh, rotation), None, 128), wide.rotate(x, suh, rotation),
                                   rtol=0, atol=1e-12)


@gpu
@pytest.mark.parametrize("features,rotation", WIDTHS)
@pytest.mark.parametrize("output_dtype", ["bf16", "f16"])
def test_rotated_rows_match_dense_oracle(features, rotation, output_dtype):
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    dtype, mantissa = (torch.bfloat16, 7) if output_dtype == "bf16" else (torch.float16, 10)
    program = compile_trellis_input_aot(features=features, max_rows=MAX_ROWS, output_dtype=output_dtype,
                                        rotation=rotation)
    rng = np.random.default_rng(features + rotation)
    for kind in ("unit", *KINDS):
        x, suh = _inputs(kind, features), _signs(rng, features, magnitude=kind == "tails")
        total, full = x.shape[0], None
        out = torch.empty((total, features), dtype=dtype, device="cuda")
        for rows in [total] + [r for r in ROWS if r < total]:
            for limit in (_limit(), 7):
                out.fill_(float("nan"))
                blocks = torch.full((features // 128,), float("nan"), dtype=torch.float16, device="cuda")
                program.launch(x, suh, out, blocks, scalars=(rows, limit))
                if full is None:
                    _assert_rounded(out, wide.rotate(x, suh, rotation), mantissa, kind,
                                    -14 if output_dtype == "f16" else -126)
                    full = out.clone()
                label = (kind, rows, limit)
                assert torch.equal(_bits(out[:rows]), _bits(full[:rows])), label
                assert torch.isnan(out[rows:]).all() and (blocks == 1).all(), label
        _replay(lambda: program.launch(x, suh, out, blocks, scalars=(total, _limit())), out, full)


class _Core:
    def __init__(self, k, n, rotation, codebook):
        self.rng = np.random.default_rng(k + 3 * n)
        self.k, self.n, self.rotation = k, n, rotation
        self.codebook, self.bits = codebook, ref.DENSE_PLANAR.get(codebook, ref.BITS[codebook])
        self.w = Weight(self.rng, k, n, 1, codebook)
        self.weight = self.w.exact().cuda()
        self.suh, self.svh = _signs(self.rng, k), _signs(self.rng, n)

    def inputs(self, kind):
        """The rows and their F64 rotation."""
        x = _inputs(kind, self.k)
        return x, wide.rotate(x, self.suh, self.rotation)

    def accumulation_bound(self):
        """Relative L2 error of a row computed in F32 from exact operands. One F32 rounding has an RMS error of
        ``2**-24 / sqrt(3)`` of its value. A partial sum of k of the K products is ``sqrt(k / K)`` of the final one in
        RMS, so a sequential sum collects ``sqrt(K / 2)`` of them; the row scale, the output H128 (7 stages), its
        normalization and the sign add about 12 more. Twice that; a split or tree sum only lowers it."""
        return 2 * 2.0 ** -24 / 3 ** 0.5 * (self.k / 2 + 12) ** 0.5

    def close(self, got, rotated, bound, total, label, egress=False):
        """Relative L2 against the dense F64 product: ``bound`` for the worst row, ``total`` over all rows."""
        want = rotated.double() @ self.weight
        if egress:
            want = wide.rotate(want, None, 128) * self.svh.double()
        assert torch.isfinite(got).all(), label
        error = got.double() - want
        worst, mean = (error.norm(dim=-1) / want.norm(dim=-1)).max(), error.norm() / want.norm()
        print(f"core {self.codebook} {self.k}x{self.n} {label}: worst row {float(worst):.2e}, all {float(mean):.2e}")
        assert worst < bound and mean < total, (label, float(worst), float(mean))


class _Chain:
    """``trellis_input`` (wide) -> core -> ``trellis_output``, the unfused exact path."""

    def __init__(self, c, cap):
        from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
        from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot, compile_trellis_output_aot

        self.c, self.cap = c, cap
        self.ingress = compile_trellis_input_aot(features=c.k, max_rows=cap, output_dtype="bf16",
                                                 rotation=c.rotation)
        self.core = compile_trellis_linear_aot(input_features=c.k, output_features=c.n, bits=c.bits,
                                               codebook=c.codebook, sharded_side=1, rotation_count=1, max_rows=cap,
                                               input_dtype="bf16")
        self.egress = {d: compile_trellis_output_aot(features=c.n, output_dtype=d, max_rows=cap)
                       for d in ("f32", "bf16")}
        self.rotated = torch.empty((cap, c.k), dtype=torch.bfloat16, device="cuda")
        self.blocks = torch.empty(c.k // 128, dtype=torch.float16, device="cuda")
        self.pointers = torch.tensor([self.rotated.data_ptr()], dtype=torch.int64, device="cuda")
        self.partial = torch.empty((cap, (c.k + 1023) // 1024, c.n), dtype=torch.float32, device="cuda")
        self.acc = torch.empty((cap, c.n), dtype=torch.float32, device="cuda")

    def run(self, x, rows):
        """Both output types of ``rows`` rows; rows past them stay NaN."""
        self.ingress.launch(x, self.c.suh, self.rotated, self.blocks, scalars=(rows, _limit()))
        self.core.launch(self.pointers, self.c.w.payload, self.blocks, self.partial.flatten(), self.acc.flatten(),
                         scalars=(rows, 0, _limit()))
        out = {}
        for name, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
            out[name] = torch.full((self.cap, self.c.n), float("nan"), dtype=dtype, device="cuda")
            self.egress[name].launch(self.acc, self.c.svh, out[name], scalars=(rows, _limit()))
        return out


@gpu
@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("k,n,rotation", SHAPES)
def test_core_exact_chain_matches_dense_oracle(k, n, rotation, codebook):
    """The exact path of K6, and of K8 above the fused rows: the dense product of the rotated rows, for every kind of
    input, both output types and every row count."""
    c = _Core(k, n, rotation, codebook)
    chain, bound = _Chain(c, MAX_ROWS), c.accumulation_bound()
    for kind in KINDS:
        x, rotated = c.inputs(kind)
        first = None
        for rows in reversed(ROWS):
            out = chain.run(x, rows)
            # The stored BF16 rows are the oracle's, correctly rounded (a value at a tie may go either way); from there
            # on the path is F32 accumulation only, so the dense product of those very rows leaves a tight bound.
            _assert_rounded(chain.rotated[:rows], rotated[:rows], 7, (kind, rows), -126)
            c.close(out["f32"][:rows], chain.rotated[:rows], bound, bound, (kind, rows), egress=True)
            assert torch.equal(_bits(out["bf16"][:rows]), _bits(out["f32"][:rows].bfloat16())), (kind, rows)
            assert torch.isnan(out["f32"][rows:]).all() and torch.isnan(out["bf16"][rows:]).all(), (kind, rows)
            first = out["f32"][0].clone() if first is None else first
            assert torch.equal(_bits(out["f32"][0]), _bits(first)), (kind, rows)


@gpu
@pytest.mark.parametrize("k,n,rotation", SHAPES)
def test_core_fused_k8_matches_chain_and_dense_oracle(k, n, rotation):
    """The fused K8 decode program with the wide ingress: the bits of the unfused chain, at every row count."""
    from b12x.gemm.trellis_linear._fused_k8 import fused_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot

    c, cap = _Core(k, n, rotation, "fitq_plain8"), 64
    chain = _Chain(c, cap)
    for output_dtype in ("f32", "bf16"):
        options = dict(input_features=k, output_features=n, bits=8, codebook="fitq_plain8", sharded_side=1,
                       max_rows=cap, output_dtype=output_dtype, rotation=rotation)
        fused = compile_trellis_linear_fused_aot(**options)
        live = compile_trellis_linear_fused_aot(**options, live_rows=True)
        scratch = torch.empty(fused_scratch_bytes(cap, k, n), dtype=torch.uint8, device="cuda")
        for kind in KINDS:
            x, rotated = (value[:cap] for value in c.inputs(kind))
            want = chain.run(x, cap)[output_dtype]
            out, count = torch.empty_like(want), torch.zeros(1, dtype=torch.int32, device="cuda")
            for rows in range(1, cap + 1):
                scratch.fill_(0xFF)
                out.fill_(float("nan"))
                fused.launch(x, c.w.payload, c.suh, c.svh, scratch, out.flatten(), scalars=(rows, _limit()))
                assert torch.equal(_bits(out[:rows]), _bits(want[:rows])), (output_dtype, kind, rows)
                assert torch.isnan(out[rows:]).all(), (output_dtype, kind, rows)
            for rows in (1, 7, 33, 64):
                out.fill_(float("nan"))
                count.fill_(rows)
                live.launch(x, c.w.payload, c.suh, c.svh, scratch, out.flatten(), count, scalars=(cap, _limit()))
                assert torch.equal(_bits(out[:rows]), _bits(want[:rows])) and torch.isnan(out[rows:]).all(), rows
            if output_dtype == "f32":
                _assert_rounded(chain.rotated, rotated, 7, (kind, "fused"), -126)
                c.close(want, chain.rotated, c.accumulation_bound(), c.accumulation_bound(), (kind, "fused"),
                        egress=True)
            _replay(lambda: fused.launch(x, c.w.payload, c.suh, c.svh, scratch, out.flatten(),
                                         scalars=(cap, _limit())), out, want)


@gpu
@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("k,n,rotation", SHAPES)
def test_core_int8_prefill_matches_dense_oracle(k, n, rotation, codebook):
    """The INT8 prefill program with the wide ingress against the dense product of the oracle's own INT8 rows."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_h128_a8_aot

    c = _Core(k, n, rotation, codebook)
    program = compile_trellis_linear_h128_a8_aot(input_features=k, output_features=n, bits=c.bits, codebook=codebook,
                                                 sharded_side=1, max_rows=MAX_ROWS, rotation=rotation)
    scratch = torch.empty(program.scratch["scratch"](MAX_ROWS), dtype=torch.uint8, device="cuda")
    out = torch.empty((MAX_ROWS, n), dtype=torch.float32, device="cuda")
    for kind in KINDS:
        x, rotated = c.inputs(kind)
        codes, scale = wide.int8_blocks(rotated)
        quantized = (codes.reshape(MAX_ROWS, -1, 128) * scale[..., None]).reshape(MAX_ROWS, k)
        for rows in PREFILL_ROWS:
            out.fill_(float("nan"))
            program.launch(x, c.suh, c.w.payload, scratch, out.flatten(), scalars=(rows, _limit()))
            # What is left over the oracle's INT8 rows: F32 accumulation and the few codes at a rounding tie.
            c.close(out[:rows], quantized[:rows], 2.5e-3, 3e-4, (kind, rows, "int8"))
            assert torch.isnan(out[rows:]).all(), (kind, rows)
        want = out.clone()
        _replay(lambda: program.launch(x, c.suh, c.w.payload, scratch, out.flatten(), scalars=(MAX_ROWS, _limit())),
                out, want)


@gpu
@pytest.mark.parametrize("features,rotation", WIDTHS)
def test_mix_matches_dense_oracle(features, rotation):
    """The routed experts' pre-mix: one BF16 rounding of the cross-block factor, at every row count."""
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_mix_aot

    program = compile_trellis_input_mix_aot(features=features, rotation=rotation, max_rows=MAX_ROWS)
    rng = np.random.default_rng(features * 3 + rotation)
    for kind in ("unit", "normal", "hot", "tails"):
        x, suh = _inputs(kind, features), _signs(rng, features)
        total, out = x.shape[0], torch.empty_like(x)
        program.launch(x, suh, out, scalars=(total, _limit()))
        _assert_rounded(out, wide.mix(x, suh, rotation), 7, kind, -126)
        full = out.clone()
        for rows in [r for r in ROWS if r < total]:
            out.fill_(float("nan"))
            program.launch(x, suh, out, scalars=(rows, _limit()))
            assert torch.equal(_bits(out[:rows]), _bits(full[:rows])) and torch.isnan(out[rows:]).all(), (kind, rows)
        _replay(lambda: program.launch(x, suh, out, scalars=(total, _limit())), out, full)


def _natural(stored):
    """IMMA order [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15] of every K16 chunk back to natural order."""
    order = torch.tensor([0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15], device=stored.device)
    out = torch.empty_like(stored)
    out.reshape(-1, 16)[:, order] = stored.reshape(-1, 16)
    return out


@gpu
@pytest.mark.parametrize("codebook", CODES)
@pytest.mark.parametrize("features,rotation", WIDTHS)
def test_int8_rows_match_dense_oracle(features, rotation, codebook):
    """INT8 codes, block scales and the ``fitq_q3k5`` row bias of the F64 rotated rows, at every row count."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_input_a8_aot

    program = compile_trellis_input_a8_aot(features=features, codebook=codebook, max_rows=MAX_ROWS, rotation=rotation)
    scratch = torch.empty(program.scratch["scratch"](MAX_ROWS), dtype=torch.uint8, device="cuda")
    align = lambda n: (n + 255) // 256 * 256
    scale_at = align(MAX_ROWS * features)
    bias_at = scale_at + align(MAX_ROWS * (features // 128) * 4)
    rng = np.random.default_rng(features * 5 + rotation)
    for kind in ("unit", "normal", "hot", "tails"):
        x, suh = _inputs(kind, features), _signs(rng, features, magnitude=kind == "tails")
        total = x.shape[0]
        codes, scale = wide.int8_blocks(wide.rotate(x, suh, rotation))
        first = None
        for rows in [total] + [r for r in ROWS if r < total]:
            scratch.fill_(0xA5)
            program.launch(x, suh, scratch, scalars=(rows, _limit()))
            label = (kind, rows)
            got = _natural(scratch[:rows * features].view(torch.int8).reshape(rows, features))
            stored = scratch[scale_at:scale_at + rows * (features // 128) * 4].view(torch.float32).reshape(-1, rows).T
            bias = scratch[bias_at:bias_at + rows * 4].view(torch.float32)
            assert (scratch[rows * features:scale_at] == 0xA5).all(), label
            if first is None:
                first = got.clone(), stored.clone(), bias.clone()
                factor = 2.0 if codebook == "fitq_q3k5" else 1.0
                torch.testing.assert_close(stored.double(), scale * factor, rtol=3e-6, atol=1e-30)
                off = (got.double() - codes).abs()
                # A code may differ only where the exact quotient is a rounding tie to F32 precision.
                assert off.max() <= 1 and (kind == "unit" or (off > 0).double().mean() < 1e-4), label
                if codebook == "fitq_q3k5":
                    sums = got.reshape(rows, -1, 128).double().sum(-1)
                    torch.testing.assert_close(bias.double(), -(sums * scale).sum(-1), rtol=0,
                                               atol=1e-5 * float((sums * scale).abs().sum(-1).max()))
            else:
                assert torch.equal(got, first[0][:rows]) and torch.equal(stored, first[1][:rows]), label
                if codebook == "fitq_q3k5":
                    assert torch.equal(bias, first[2][:rows]), label


@gpu
def test_rotated_rows_live_count():
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    x, suh = _inputs("normal", 2048)[:64], _signs(np.random.default_rng(3), 2048)
    live = compile_trellis_input_aot(features=2048, max_rows=64, output_dtype="bf16", rotation=2048, live_rows=True)
    blocks = torch.empty(16, dtype=torch.float16, device="cuda")
    out, count = torch.empty_like(x), torch.zeros(1, dtype=torch.int32, device="cuda")
    exact = wide.rotate(x, suh, 2048)
    for rows in (0, 1, 5, 33, 64, 90):
        out.fill_(float("nan"))
        count.fill_(rows)
        live.launch(x, suh, out, blocks, count, scalars=(64, _limit()))
        kept = min(rows, 64)
        assert torch.isnan(out[kept:]).all(), rows
        if kept:
            _assert_rounded(out[:kept], exact[:kept], 7, rows, -126)


@pytest.mark.parametrize("features,rotation", [(2048, 4096), (2048, 64), (2048, 8192), (2048, 768), (2048, 2048.0),
                                               (768, 512), (2048, True)])
def test_refuses_unsupported_rotations(features, rotation):
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_input_a8_aot, compile_trellis_linear_fused_aot, compile_trellis_linear_h128_a8_aot)
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot, compile_trellis_input_mix_aot

    shape = dict(input_features=features, output_features=512, codebook="fitq_plain8")
    for call in (lambda: compile_trellis_input_aot(features=features, rotation=rotation),
                 lambda: compile_trellis_input_mix_aot(features=features, rotation=rotation),
                 lambda: compile_trellis_input_a8_aot(features=features, rotation=rotation),
                 lambda: compile_trellis_linear_fused_aot(**shape, rotation=rotation),
                 lambda: compile_trellis_linear_h128_a8_aot(**shape, rotation=rotation)):
        with pytest.raises(ValueError, match="input rotation is a power of two"):
            call()


def _export_rotation(root):
    """Default, explicit-128 and wide exports of each program that takes ``rotation``, in the offline child."""
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_input_a8_aot, compile_trellis_linear_fused_aot, compile_trellis_linear_h128_a8_aot)
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    shape = dict(input_features=2048, output_features=512, codebook="fitq_plain8")
    cases = {"input": (compile_trellis_input_aot, dict(features=2048, output_dtype="bf16")),
             "input_a8": (compile_trellis_input_a8_aot, dict(features=2048)),
             "fused": (compile_trellis_linear_fused_aot, shape), "h128_a8": (compile_trellis_linear_h128_a8_aot, shape)}
    geometry = {}
    with exportable_compilation():
        for name, (build, options) in cases.items():
            for variant, extra in (("default", {}), ("explicit", {"rotation": 128}), ("wide", {"rotation": 2048})):
                program = build(**options, **extra)
                folder = root / name / variant
                folder.mkdir(parents=True)
                program.export_to_c(str(folder), "program", "program")
                geometry[name, variant] = dict(program.geometry)
    return geometry


def test_rotation_128_is_the_existing_program(tmp_path):
    pytest.importorskip("cutlass")
    from tests._lib.offline_child import described_target_process

    with described_target_process("sm120") as offline:
        geometry = offline.submit(_export_rotation, tmp_path).result()
    for name in ("input", "input_a8", "fused", "h128_a8"):
        read = {v: (tmp_path / name / v / "program.o").read_bytes() for v in ("default", "explicit", "wide")}
        assert read["default"] == read["explicit"] != read["wide"], name
        assert geometry[name, "default"] == geometry[name, "explicit"] and "rotation" not in geometry[name, "default"]
        assert geometry[name, "wide"]["rotation"] == 2048
