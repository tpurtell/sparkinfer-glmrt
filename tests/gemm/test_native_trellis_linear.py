"""Shared operand gates against the independent E1 trellis oracle."""
import numpy as np
import pytest
import torch
from tests.conftest import require_b12x


def reference(codebook="e4m3"):
    from tests._reference.native_trellis import Reference
    return Reference(codebook)


class Case:
    def __init__(self, k=1152, n=256, side=1, bits=4, rows=4096, codebook="e4m3", input_dtype="f16"):
        from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
        rng = np.random.default_rng(408)
        raw = rng.integers(0, 256, k*n*bits//8, dtype=np.uint8)
        ref = reference(codebook)
        if side == 1:
            weight = np.concatenate([ref.decode_unit(chunk.tobytes(), bits, "gate", k)
                                     for chunk in raw.reshape(n//128, -1)], axis=1)
        else:
            weight = np.concatenate([ref.decode_unit(chunk.tobytes(), bits, "down", n)
                                     for chunk in raw.reshape(k//128, -1)], axis=0)
        dtype = torch.bfloat16 if input_dtype == "bf16" else torch.float16
        self.x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=dtype)
        self.other_x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=dtype)
        self.inputs = torch.tensor([self.other_x.data_ptr(), self.x.data_ptr()], dtype=torch.int64, device="cuda")
        self.payload = torch.tensor(raw, dtype=torch.uint8, device="cuda")
        self.scales = torch.tensor(rng.uniform(.5, 2, k//128), dtype=torch.float16, device="cuda")
        self.weight = torch.tensor(weight, device="cuda") * self.scales.float().repeat_interleave(128)[:, None]
        self.partial = torch.empty((rows, (k+1023)//1024, n), dtype=torch.float32, device="cuda")
        self.output = torch.empty((rows, n), dtype=torch.float32, device="cuda")
        self.program = compile_trellis_linear_aot(input_features=k, output_features=n,
                           sharded_side=side, bits=bits, codebook=codebook, rotation_count=2, max_rows=rows, input_dtype=input_dtype)

    def launch(self, rows, limit=188*4, rotation=1):
        self.program.launch(self.inputs, self.payload, self.scales,
                            self.partial.flatten(), self.output.flatten(),
                            scalars=(rows, rotation, limit))


@pytest.mark.parametrize("side,bits,codebook", [(1, 4, "e4m3"), (2, 4, "e4m3"), (1, 2, "e4m3"), (2, 3, "e4m3"), (1, 4, "f16"), (2, 3, "f16"), *[(side, bits, cb) for side in (1, 2) for bits in range(1, 9) for cb in ("mcg", "mul1")]])
@pytest.mark.parametrize("input_dtype", ["f16", "bf16"])
def test_accuracy_rows_and_cta_invariance(side, bits, codebook, input_dtype):
    require_b12x()
    c = Case(side=side, bits=bits, codebook=codebook, input_dtype=input_dtype)
    c.launch(64, rotation=0)
    other_expected = c.output[:64].clone()
    other_ref = c.other_x[:64].double() @ c.weight.double()
    other_baseline = (c.other_x[:64].bfloat16() @ c.weight.bfloat16()).double()
    assert torch.linalg.vector_norm(other_expected.double()-other_ref) <= 1.01*torch.linalg.vector_norm(other_baseline-other_ref)
    c.launch(64)
    expected = c.output[:64].clone()
    assert not torch.equal(other_expected, expected)
    ref = c.x[:64].double() @ c.weight.double()
    baseline = (c.x[:64].bfloat16() @ c.weight.bfloat16()).double()
    error = torch.linalg.vector_norm(expected.double()-ref)
    bound = torch.linalg.vector_norm(baseline-ref)
    assert error <= 1.01 * bound, (error.item(), bound.item())
    for rows in (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 36, 63, 64):
        for limit in (1, 48, 170*4, 188*4):
            c.partial.fill_(float("nan"))
            c.output.fill_(float("nan"))
            c.launch(rows, limit, rotation=rows % 2)
            selected = expected if rows % 2 else other_expected
            assert torch.equal(c.output[:rows].view(torch.int32), selected[:rows].view(torch.int32))
            assert torch.isnan(c.output[rows:]).all()
    c.launch(4096)
    ref = c.x.double() @ c.weight.double()
    baseline = (c.x.bfloat16() @ c.weight.bfloat16()).double()
    assert torch.linalg.vector_norm(c.output.double()-ref) <= 1.01*torch.linalg.vector_norm(baseline-ref)
    assert torch.equal(c.output[:64].view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("k", [128, 1152, 2048, 16384])
def test_folded_decode_all_widths_and_cta_budgets(side, k):
    # A partial final K split and a one-CTA grid exercise both loops. Freeze
    # against the unchanged prefill arithmetic, not the candidate's C64 route.
    require_b12x()
    c = Case(k=k, n=128, side=side, rows=80)
    c.launch(80)
    expected = c.output[:64].clone()
    for count in range(1, 65):
        c.output.fill_(float("nan"))
        c.launch(count, limit=1 if count % 2 else 7)
        assert torch.equal(c.output[:count].view(torch.int32), expected[:count].view(torch.int32))
        assert torch.isnan(c.output[count:]).all()


def test_graph_replay_and_invalid_launch():
    require_b12x()
    c = Case(k=128, n=128, rows=64)
    c.launch(17)
    expected = c.output[:17].clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        c.launch(17)
    for _ in range(3):
        c.partial.fill_(float("nan"))
        c.output.fill_(float("nan"))
        graph.replay()
        assert torch.equal(c.output[:17].view(torch.int32), expected.view(torch.int32))
        assert torch.isnan(c.output[17:]).all()
    for rows, rotation, limit in ((0, 0, 1), (65, 0, 1), (1, -1, 1), (1, 2, 1), (1, 0, 0)):
        c.output.fill_(float("nan"))
        c.launch(rows, limit, rotation)
        assert torch.isnan(c.output).all()


@pytest.mark.parametrize("bits", list(range(1, 9)))
@pytest.mark.parametrize("codebook", ["e4m3", "f16", "mcg", "mul1"])
def test_bit_exact_decode(bits, codebook):
    require_b12x()
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import from_dlpack
    from cuda.bindings import driver as cuda
    from b12x.gemm.trellis_linear._native import decode_tile

    @cute.kernel
    def decode(payload: cute.Tensor, output: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        values = decode_tile(Int64(payload.iterator.toint()), Int32(tile), Int32(lane), bits, codebook == "e4m3", codebook == "mul1")
        for j in cutlass.range_constexpr(4):
            output[tile*128+lane*4+j] = values[j]

    @cute.jit
    def probe(payload: cute.Tensor, output: cute.Tensor, stream):
        decode(payload, output).launch(grid=(8192, 1, 1), block=(32, 1, 1), stream=stream)

    raw = np.random.default_rng(408).integers(0, 256, 8192*32*bits, dtype=np.uint8)
    p = torch.tensor(raw, device="cuda")
    out = torch.empty(8192*128, dtype=torch.uint32, device="cuda")
    pv, ov = from_dlpack(p), from_dlpack(out)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    program = cute.compile(probe, pv, ov, stream)
    program(pv, ov, stream)
    ref = reference(codebook)
    assert np.unique(ref.codewords(raw.tobytes(), bits)).size == 65536
    expected = ref.decode_tiles(raw.tobytes(), bits)
    values = out.view(torch.float16).cpu().numpy().reshape(8192, 32, 8)
    for lane in range(32):
        r, c = 2*(lane % 4), lane//4
        positions = ((r,c),(r+1,c),(r+8,c),(r+9,c),(r,c+8),(r+1,c+8),(r+8,c+8),(r+9,c+8))
        for j, (r, c) in enumerate(positions):
            np.testing.assert_array_equal(values[:, lane, j], expected[:, r, c])


GLM_TP2_SHAPES = (
    (2048, 16384, 1), (16384, 6144, 2),
    (6144, 12288, 1), (12288, 6144, 2),
)


@pytest.mark.parametrize("full_k,full_n,side", GLM_TP2_SHAPES)
@pytest.mark.skipif(__import__("os").environ.get("NATIVE_GLM_TP2_SHAPES") != "1",
                    reason="opt-in full GLM TP2 geometry gate")
def test_glm_tp2_native_slices(full_k, full_n, side):
    """Both checkpoint-unit slices, bounded F64 oracle and frozen ABI-v1 replay."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rng = np.random.default_rng(408)
    rows, bits = 4096, 4
    k, n = (full_k, full_n // 2) if side == 1 else (full_k // 2, full_n)
    full_raw = rng.integers(0, 256, full_k * full_n // 2, dtype=np.uint8)
    full_x = rng.normal(0, .05, (rows, full_k)).astype(np.float16)
    full_scales = rng.uniform(.5, 2., full_k // 128).astype(np.float16)
    program = compile_trellis_linear_aot(input_features=k, output_features=n,
        sharded_side=side, bits=bits, codebook="e4m3", rotation_count=4, max_rows=rows)
    limit = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * 4
    partial = torch.empty((rows, (k + 1023) // 1024, n), device="cuda")
    output = torch.empty((rows, n), device="cuda")
    ref = reference()
    blocks = sorted({0, n // 256, n // 128 - 1})
    cols = torch.tensor([nb * 128 + i for nb in blocks for i in range(128)], device="cuda")
    sample_rows = [0, 1, 7, 15, 63, 1023, rows - 1]

    for rank in range(2):
        units = full_raw.reshape((full_n if side == 1 else full_k) // 128, -1)
        count = (n if side == 1 else k) // 128
        raw = units[rank * count:(rank + 1) * count].copy()
        start = rank * k if side == 2 else 0
        x = torch.tensor(full_x[:, start:start + k].copy(), device="cuda")
        scales = torch.tensor(full_scales[start // 128:(start + k) // 128].copy(), device="cuda")
        payload = torch.tensor(raw.flatten(), device="cuda")
        rotations = (torch.zeros_like(x), x, -x, x * 2)
        inputs = torch.tensor([v.data_ptr() for v in rotations], device="cuda", dtype=torch.int64)
        immutable = [v.clone() for v in (*rotations, payload, scales, inputs)]
        pointers = [v.data_ptr() for v in (*rotations, payload, scales, inputs, partial, output)]
        weights = []
        for nb in blocks:
            if side == 1:
                w = ref.decode_unit(raw[nb].tobytes(), bits, "gate", k)
            else:
                pieces = raw.reshape(k // 128, n // 128, 64 * 32 * bits)[:, nb]
                w = np.concatenate([ref.decode_unit(u.tobytes(), bits, "down", 128)
                                    for u in pieces])
            weights.append(torch.tensor(w, device="cuda"))
        weight = torch.cat(weights, dim=1) * scales.float().repeat_interleave(128)[:, None]

        def launch(live, rotation=1, ctas=limit):
            program.launch(inputs, payload, scales, partial.flatten(), output.flatten(),
                           scalars=(live, rotation, ctas))

        partial.fill_(float("nan"))
        output.fill_(float("nan"))
        launch(rows)
        assert torch.isfinite(output).all() and torch.count_nonzero(output) > 0
        saved = output[:64].clone()
        torch.testing.assert_close(output[sample_rows][:, cols].double(),
            x[sample_rows].double() @ weight.double(), rtol=2e-4, atol=2e-5)
        torch.cuda.synchronize()
        with kernel_resolution_guard("GLM TP2 trellis is precompiled"):
            for live in (*range(1, 65), 127, 128, 129, 256, 1024, 4096):
                output.fill_(float("nan"))
                partial.fill_(float("nan"))
                launch(live, ctas=1 if live % 2 else limit)
                prefix = min(live, 64)
                assert torch.equal(output[:prefix].view(torch.int32), saved[:prefix].view(torch.int32))
                assert torch.isnan(output[live:]).all()
            for rotation in range(4):
                launch(17, rotation)
                torch.testing.assert_close(output[:17, cols].double(),
                    rotations[rotation][:17].double() @ weight.double(), rtol=2e-4, atol=2e-5)
            launch(17)
            graph_expected = output[:17].clone()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(17)
            for _ in range(3):
                output.fill_(float("nan"))
                partial.fill_(float("nan"))
                graph.replay()
                assert torch.equal(output[:17].view(torch.int32), graph_expected.view(torch.int32))
                assert torch.isnan(output[17:]).all()
        for value, before in zip((*rotations, payload, scales, inputs), immutable):
            assert torch.equal(value, before)
        assert [v.data_ptr() for v in (*rotations, payload, scales, inputs, partial, output)] == pointers
        del graph


# Whole matrices and actual TP2 shards; kv_a's stored N640 is trimmed to 576.
# Latent projections and the vocabulary head stay whole on their owner GPU.
KIMI_SHAPES = sorted({
    (7168, 12288), (7168, 6144), (12288, 7168), (6144, 7168),
    (7168, 3072), (3072, 7168), (7168, 3584), (3584, 7168),
    (7168, 1536), (1536, 18432), (1536, 9216),
    (7168, 640), (7168, 163840),
})


@pytest.mark.parametrize("bits", [5, 6, 8])
@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("k,n", KIMI_SHAPES)
@pytest.mark.skipif(__import__("os").environ.get("NATIVE_TRELLIS_FULL_SHAPES") != "1",
                    reason="opt-in full Kimi geometry gate")
def test_kimi_shapes(k, n, side, bits, codebook):
    """Full native launch; bounded independent F64 rows/columns, never BF16 math."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
    rng = np.random.default_rng(273)
    rows = 64 if n >= 81920 else 4096
    raw = rng.integers(0, 256, k*n*bits//8, dtype=np.uint8)
    x = torch.tensor(rng.normal(0, .05, (rows, k)), device="cuda", dtype=torch.float16)
    inputs = torch.tensor([x.data_ptr()], device="cuda", dtype=torch.int64)
    payload = torch.tensor(raw, device="cuda")
    scales = torch.tensor(rng.uniform(.5, 2., k//128), device="cuda", dtype=torch.float16)
    partial = torch.empty((rows, (k+1023)//1024, n), device="cuda", dtype=torch.float32)
    output = torch.empty((rows, n), device="cuda", dtype=torch.float32)
    program = compile_trellis_linear_aot(input_features=k, output_features=n,
        sharded_side=side, bits=bits, codebook=codebook, rotation_count=1, max_rows=rows)
    # Sample the first, middle and final N128 units, including the final ring.
    blocks = sorted({0, n//256, n//128-1})
    ref = reference(codebook)
    weights = []
    for nb in blocks:
        if side == 1:
            unit = raw.reshape(n//128, -1)[nb]
            w = ref.decode_unit(unit.tobytes(), bits, "gate", k)
        else:
            unit = raw.reshape(k//128, n//128, 64*32*bits)[:, nb]
            w = np.concatenate([ref.decode_unit(u.tobytes(), bits, "down", 128) for u in unit])
        weights.append(torch.tensor(w, device="cuda"))
    weight = torch.cat(weights, dim=1) * scales.float().repeat_interleave(128)[:, None]
    cols = torch.tensor([nb*128+i for nb in blocks for i in range(128)], device="cuda")
    sample_rows = sorted({0, 1, 7, 15, 31, rows-1})
    expected = x[sample_rows].double() @ weight.double()
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    program.launch(inputs, payload, scales, partial.flatten(), output.flatten(), scalars=(rows, 0, limit))
    saved = output[:64].clone()
    assert torch.isfinite(output).all() and torch.count_nonzero(output) > 0
    actual = output[sample_rows][:, cols].double()
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    for live in ((1, 8, 16, 36, 64) if rows == 64 else (1, 8, 16, 36, 64, 256, 1024, 4096)):
        output.fill_(float("nan"))
        program.launch(inputs, payload, scales, partial.flatten(), output.flatten(), scalars=(live, 0, limit))
        assert torch.equal(output[:min(64, live)].view(torch.int32), saved[:min(64, live)].view(torch.int32))
        assert torch.isnan(output[live:]).all()
        chosen = [r for r in sample_rows if r < live]
        torch.testing.assert_close(output[chosen][:, cols].double(),
                                   x[chosen].double() @ weight.double(), rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("bits", list(range(1, 9)))
@pytest.mark.parametrize("codebook", ["e4m3", "f16", "mcg", "mul1"])
def test_geometry_codebooks(bits, codebook):
    from b12x.integration.cuteafd.trellis_linear import geometry
    g = geometry(7168, 12288, bits=bits, codebook=codebook)
    assert g["abi_version"] == 1 and g["splits"] == 7
    assert (g["bits"], g["codebook"]) == (bits, codebook)


# K1--K8 are all valid for every codebook (test_geometry_codebooks); K0/K9 are not.
@pytest.mark.parametrize("bits,codebook", [(0, "mcg"), (9, "mcg"), (6., "mcg"),
    (True, "mcg"), (6, "sqg_fp16"), (4, "sqg_e4m3"), (6, "3inst"), (6, "unknown")])
def test_geometry_fails_closed(bits, codebook):
    from b12x.integration.cuteafd.trellis_linear import geometry
    with pytest.raises(ValueError, match="trellis requires"):
        geometry(7168, 12288, bits=bits, codebook=codebook)


@pytest.mark.parametrize("bits", [5, 6])
@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
def test_high_rate_graph_replay_and_frozen_resolution(bits, codebook):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    c = Case(k=128, n=128, rows=64, bits=bits, codebook=codebook)
    c.launch(64)
    expected = c.output.clone()
    torch.cuda.synchronize()
    with kernel_resolution_guard("native high-rate trellis is precompiled"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            c.launch(64)
        for _ in range(3):
            c.output.fill_(float("nan"))
            graph.replay()
            assert torch.equal(c.output.view(torch.int32), expected.view(torch.int32))
        for rows in (1, 8, 16, 36, 64):
            c.launch(rows)
            assert torch.equal(c.output[:rows].view(torch.int32), expected[:rows].view(torch.int32))


def baseline_native_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cuda.bindings import driver as cuda
    from b12x.gemm.trellis_linear import _native
    from b12x.integration.cuteafd import exportable_compilation
    from b12x._lib.runtime_control import kernel_resolution_guard

    class Base(_native.NativeTrellisLinear):
        @cute.jit
        def __call__(self, inputs: cute.Tensor, payload: cute.Tensor,
                     scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                     rows: Int32, rotation_id: Int32, cta_limit: Int32,
                     stream: cuda.CUstream):
            tiles = Int32(self.n // 128 * self.splits)
            self.multiply(inputs, payload, scales, partial, rows, rotation_id, False).launch(
                grid=(min(((rows + Int32(15)) // Int32(16)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
            self.reduce(partial, output, rows).launch(
                grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)

    return Base


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("bits", [5, 6])
@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
def test_wide_vs_base_bitwise_equality(side, bits, codebook, monkeypatch):
    require_b12x()
    Base = baseline_native_type()
    from b12x.gemm.trellis_linear import _native
    from b12x.integration.cuteafd import exportable_compilation
    from b12x._lib.runtime_control import kernel_resolution_guard

    # Compile the shipping base schedule only as a test oracle, not a runtime toggle.
    with exportable_compilation(), monkeypatch.context() as patch:
        patch.setattr(_native, "NativeTrellisLinear", Base)
        base = Case(k=1152, n=256, side=side, bits=bits, rows=129, codebook=codebook)
    wide = Case(k=1152, n=256, side=side, bits=bits, rows=129, codebook=codebook)
    for rows in (1, 8, 16, 17, 32, 33, 36, 48, 49, 63, 64, 65, 127, 128, 129):
        base.partial.fill_(float("nan"))
        base.output.fill_(float("nan"))
        wide.partial.fill_(float("nan"))
        wide.output.fill_(float("nan"))
        with kernel_resolution_guard("row dispatch uses precompiled kernels"):
            base.launch(rows)
            wide.launch(rows)
        assert torch.equal(wide.output[:rows].view(torch.int32), base.output[:rows].view(torch.int32))
        assert torch.equal(wide.partial[:rows].view(torch.int32), base.partial[:rows].view(torch.int32))
        assert torch.isnan(wide.output[rows:]).all()
        assert torch.isnan(wide.partial[rows:]).all()


@pytest.mark.parametrize("k", [1024, 1152, 4096, 6144, 8192])
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("input_dtype", ["f16", "bf16"])
@pytest.mark.parametrize("codebook", ["mcg", "e4m3"])
def test_k6_pair_vs_base_bitwise_equality(k, side, input_dtype, codebook, monkeypatch):
    require_b12x()
    from b12x.gemm.trellis_linear import _native
    from b12x.integration.cuteafd import exportable_compilation
    from b12x._lib.runtime_control import kernel_resolution_guard

    with exportable_compilation(), monkeypatch.context() as patch:
        patch.setattr(_native, "NativeTrellisLinear", baseline_native_type())
        base = Case(k=k, side=side, bits=6, rows=16,
                    codebook=codebook, input_dtype=input_dtype)
    pair = Case(k=k, side=side, bits=6, rows=16,
                codebook=codebook, input_dtype=input_dtype)
    for rows in (1, 2, 3, 4, 5, 6, 7, 8, 16):
        base.partial.fill_(float("nan"))
        base.output.fill_(float("nan"))
        pair.partial.fill_(float("nan"))
        pair.output.fill_(float("nan"))
        with kernel_resolution_guard("pair oracle uses precompiled kernels"):
            base.launch(rows)
            pair.launch(rows)
        assert torch.equal(pair.output[:rows].view(torch.int32), base.output[:rows].view(torch.int32))
        assert torch.equal(pair.partial[:rows].view(torch.int32), base.partial[:rows].view(torch.int32))
        assert torch.isnan(pair.output[rows:]).all()
        assert torch.isnan(pair.partial[rows:]).all()


@pytest.mark.parametrize("k", [1152, 6144, 7168])
def test_k6_ragged_k_avoids_pair_route(k, monkeypatch):
    require_b12x()
    from b12x.gemm.trellis_linear import _native
    from b12x.integration.cuteafd import exportable_compilation

    def forbidden_pair(*args, **kwargs):
        raise AssertionError("non-power-of-two K must not compile the pair route")

    with exportable_compilation(), monkeypatch.context() as patch:
        patch.setattr(_native.NativeTrellisLinear, "multiply_k6_pair", forbidden_pair)
        c = Case(k=k, bits=6, rows=16, codebook="mcg", input_dtype="bf16")
    for rows in (1, 8, 16):
        c.output.fill_(float("nan"))
        c.launch(rows)
        assert torch.isfinite(c.output[:rows]).all()
        assert torch.isnan(c.output[rows:]).all()


@pytest.mark.parametrize("groups,rotation_count", [(0, 4), (2, 4), (3, 4), (True, 4), (4, 1), (4, 3)])
def test_grouped_geometry_fails_closed(groups, rotation_count):
    from b12x.integration.cuteafd.trellis_linear import geometry
    with pytest.raises(ValueError, match="trellis requires"):
        geometry(7168, 6144, bits=6, codebook="mcg", rotation_count=rotation_count, groups=groups)


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("bits", [5, 6, 8])
@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@pytest.mark.parametrize("input_dtype", ["f16", "bf16"])
@pytest.mark.parametrize("k,n", [(1152, 256), pytest.param(7168, 6144,
    marks=pytest.mark.skipif(__import__("os").environ.get("NATIVE_TRELLIS_FULL_SHAPES") != "1",
                             reason="opt-in full Kimi grouped geometry gate"))])
def test_grouped_qkvg_bitwise_equality_and_graph_replay(side, bits, codebook, input_dtype, k, n):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rng = np.random.default_rng(273)
    max_rows = 512
    splits = (k + 1023) // 1024
    dtype = torch.bfloat16 if input_dtype == "bf16" else torch.float16
    rotations = [torch.tensor(rng.normal(0, 0.1, (max_rows, k)), device="cuda", dtype=dtype) for _ in range(4)]
    inputs = torch.tensor([t.data_ptr() for t in rotations], device="cuda", dtype=torch.int64)
    payloads = [torch.tensor(rng.integers(0, 256, k * n * bits // 8, dtype=np.uint8), device="cuda") for _ in range(4)]
    scales = [torch.tensor(rng.uniform(0.5, 2.0, k // 128), device="cuda", dtype=torch.float16) for _ in range(4)]
    standalone_partial = torch.empty((max_rows, splits, n), device="cuda", dtype=torch.float32)
    standalone_outputs = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(4)]
    grouped_partial = torch.empty((4, max_rows, splits, n), device="cuda", dtype=torch.float32)
    grouped_outputs = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(4)]

    standalone = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook,
        sharded_side=side, rotation_count=4, max_rows=max_rows, groups=1,
        input_dtype=input_dtype,
    )
    grouped = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook,
        sharded_side=side, rotation_count=4, max_rows=max_rows, groups=4,
        input_dtype=input_dtype,
    )

    def run_standalone(rows, limit):
        for i in range(4):
            standalone.launch(
                inputs, payloads[i], scales[i],
                standalone_partial.flatten(), standalone_outputs[i].flatten(),
                scalars=(rows, i, limit),
            )

    def run_grouped(rows, limit, rotation_id=0):
        grouped.launch(
            inputs, *payloads, *scales, grouped_partial.flatten(),
            *(out.flatten() for out in grouped_outputs),
            scalars=(rows, rotation_id, limit),
        )

    with kernel_resolution_guard("grouped trellis linear uses precompiled kernels"):
        for rows in (1, 8, 16, 17, 32, 33, 36, 48, 49, 63, 64, 129, 130, 255, 256, 257, 512):
            for limit in (48, 170 * 4, 188 * 4):
                for out in standalone_outputs + grouped_outputs:
                    out.fill_(float("nan"))
                standalone_partial.fill_(float("nan"))
                grouped_partial.fill_(float("nan"))
                run_standalone(rows, limit)
                run_grouped(rows, limit)
                for i in range(4):
                    assert torch.equal(
                        grouped_outputs[i][:rows].view(torch.int32),
                        standalone_outputs[i][:rows].view(torch.int32),
                    )
                    assert torch.isnan(grouped_outputs[i][rows:]).all()
        for graph_rows in (8, 36, 130, 257):
            run_standalone(graph_rows, 188 * 4)
            expected = [out[:graph_rows].clone() for out in standalone_outputs]
            run_grouped(graph_rows, 188 * 4)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_grouped(graph_rows, 188 * 4)
            for _ in range(3):
                grouped_partial.fill_(float("nan"))
                for out in grouped_outputs:
                    out.fill_(float("nan"))
                graph.replay()
                for i in range(4):
                    assert torch.equal(grouped_outputs[i][:graph_rows].view(torch.int32), expected[i].view(torch.int32))
                    assert torch.isnan(grouped_outputs[i][graph_rows:]).all()
        for bad_rows, bad_rot, bad_limit in ((0, 0, 1), (max_rows + 1, 0, 1), (1, -1, 1), (1, 1, 1), (1, 0, 0)):
            for out in grouped_outputs:
                out.fill_(float("nan"))
            run_grouped(bad_rows, bad_limit, bad_rot)
            for out in grouped_outputs:
                assert torch.isnan(out).all()


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("bits,codebook", [(4, "e4m3"), (6, "mcg"), (6, "mul1")])
def test_prefill_vs_base_bitwise_and_row_invariance(side, bits, codebook, monkeypatch):
    require_b12x()
    import cutlass.cute as cute
    from cutlass import Int32
    from cuda.bindings import driver as cuda
    from b12x.gemm.trellis_linear import _native
    from b12x.integration.cuteafd import exportable_compilation
    from b12x._lib.runtime_control import kernel_resolution_guard

    class Base(_native.NativeTrellisLinear):
        @cute.jit
        def __call__(self, inputs: cute.Tensor, payload: cute.Tensor,
                     scales: cute.Tensor, partial: cute.Tensor, output: cute.Tensor,
                     rows: Int32, rotation_id: Int32, cta_limit: Int32,
                     stream: cuda.CUstream):
            tiles = Int32(self.n // 128 * self.splits)
            self.multiply(inputs, payload, scales, partial, rows, rotation_id, False).launch(
                grid=(min(((rows + Int32(15)) // Int32(16)) * tiles, cta_limit), 1, 1),
                block=(128, 1, 1), min_blocks_per_mp=self.min_blocks_per_mp, stream=stream)
            self.reduce(partial, output, rows).launch(
                grid=(min(rows * Int32(self.n // 128), cta_limit), 1, 1),
                block=(128, 1, 1), stream=stream)

    max_rows = 512
    with exportable_compilation(), monkeypatch.context() as patch:
        patch.setattr(_native, "NativeTrellisLinear", Base)
        base = Case(k=1152, n=256, side=side, bits=bits, rows=max_rows, codebook=codebook)
    prefill = Case(k=1152, n=256, side=side, bits=bits, rows=max_rows, codebook=codebook)
    base.launch(max_rows)
    full_expected = base.output.clone()
    for rows in (1, 16, 17, 32, 33, 48, 49, 64, 65, 80, 127, 128, 129, 130, 192, 255, 256, 257, 512):
        for limit in (4, 188 * 4):
            prefill.partial.fill_(float("nan"))
            prefill.output.fill_(float("nan"))
            with kernel_resolution_guard("prefill row dispatch uses precompiled kernels"):
                prefill.launch(rows, limit=limit)
            assert torch.equal(prefill.output[:rows].view(torch.int32), full_expected[:rows].view(torch.int32))
            assert torch.isnan(prefill.output[rows:]).all()
            if rows >= 130:
                assert torch.isnan(prefill.partial).all()


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("bits,codebook", [(4, "e4m3")])
@pytest.mark.parametrize("input_dtype", ["f16", "bf16"])
def test_prefill_ws_bitwise_and_row_invariance(side, bits, codebook, input_dtype):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    c = Case(k=1152, n=256, side=side, bits=bits, rows=512, codebook=codebook, input_dtype=input_dtype)
    c.output.fill_(float("nan"))
    c.launch(64)
    expected_64 = c.output[:64].clone()
    c.output.fill_(float("nan"))
    c.launch(512)
    expected_512 = c.output[:512].clone()
    assert torch.equal(expected_512[:64].view(torch.int32), expected_64.view(torch.int32))
    with kernel_resolution_guard("prefill_ws uses precompiled kernels"):
        for rows in (65, 80, 127, 128, 129, 130, 191, 192, 193, 255, 256, 257, 384, 512):
            for limit in (48, 170 * 4, 188 * 4):
                c.output.fill_(float("nan"))
                c.launch(rows, limit)
                assert torch.equal(c.output[:rows].view(torch.int32), expected_512[:rows].view(torch.int32))
                assert torch.isnan(c.output[rows:]).all()
        for rows in (65, 129, 256):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                c.launch(rows)
            for _ in range(3):
                c.output.fill_(float("nan"))
                graph.replay()
                assert torch.equal(c.output[:rows].view(torch.int32), expected_512[:rows].view(torch.int32))
                assert torch.isnan(c.output[rows:]).all()


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("codebook,bits", [
    ("e4m3", 4),
    ("mcg", 4),
    ("mul1", 4),
    ("mcg", 5),
    ("mul1", 5),
    ("mcg", 6),
    ("mul1", 6),
])
def test_bf16_input_fp64_oracle_and_range(side, codebook, bits):
    require_b12x()
    c = Case(k=1152, n=128, side=side, bits=bits, rows=256,
             codebook=codebook, input_dtype="bf16")
    # Include BF16 mantissas not representable in E4M3 and rows outside F16 range.
    c.x[1::2].mul_(2**22)
    c.launch(256)
    expected = c.output.clone()
    weight = c.weight.double()
    ref = c.x.double() @ weight
    baseline = (c.x @ c.weight.bfloat16()).double()
    error = torch.linalg.vector_norm(expected.double() - ref)
    bound = torch.linalg.vector_norm(baseline - ref)
    assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
    assert error <= 1.01 * bound, (error.item(), bound.item())
    for rows in (1, 16, 64, 65, 80, 127, 128, 129, 130, 256):
        c.output.fill_(float("nan"))
        c.launch(rows)
        assert torch.equal(c.output[:rows].view(torch.int32), expected[:rows].view(torch.int32))
        assert torch.isnan(c.output[rows:]).all()


@pytest.mark.parametrize("bits", [6, 8])
@pytest.mark.skipif(__import__("os").environ.get("NATIVE_INKLING_HEAD_SHARDS") != "1",
                    reason="opt-in full Inkling head sharding gate")
def test_inkling_head_output_shards_byte_exact(bits):
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    k, n, capacity = 4608, 201088, 130
    limit = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * 4
    rng = torch.Generator(device="cuda").manual_seed(408)
    x = torch.randn((capacity, k), device="cuda", dtype=torch.bfloat16, generator=rng)
    inputs = torch.tensor([x.data_ptr()], device="cuda", dtype=torch.int64)
    scales = torch.rand(k // 128, device="cuda", dtype=torch.float16, generator=rng) + 0.5
    payload = torch.randint(256, (k * n * bits // 8,), device="cuda", dtype=torch.uint8, generator=rng)

    def bind(start, width, *, shard):
        kernel = compile_trellis_linear_aot(input_features=k, output_features=width,
            bits=bits, codebook="mcg", rotation_count=1, max_rows=capacity,
            input_dtype="bf16", compact_head_shard=shard)
        offset, length = start * k * bits // 8, width * k * bits // 8
        weight = payload.narrow(0, offset, length)
        partial = torch.empty((capacity * ((k + 1023) // 1024) * width,), device="cuda")
        output = torch.empty((capacity, width), device="cuda")

        def launch(rows):
            kernel.launch(inputs, weight, scales, partial, output.view(-1), scalars=(rows, 0, limit))
            return output[:rows]

        return launch

    full = bind(0, n, shard=False)
    # Split into complete H128 output units. The production vocabulary has an
    # odd number of units. Also test equal shards and a highly uneven split.
    for total, cut in [(n, 100608), (n - 128, 100480), (n, 128)]:
        left, right = bind(0, cut, shard=True), bind(cut, total - cut, shard=True)
        for rows in (1, 2, 4, 8, 16, 17, 32, 33, 48, 49, 56, 57, 64, 65, 129, 130):
            expected = full(rows)[:, :total]
            actual = torch.cat((left(rows), right(rows)), dim=1)
            assert torch.isfinite(expected).all(), (bits, cut, rows)
            assert torch.equal(expected.view(torch.int32), actual.view(torch.int32)), (bits, cut, rows)


@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@pytest.mark.parametrize("bits", [4, 5, 6, 8])
@pytest.mark.parametrize("k,n,side", [
    (4096, 4096, 1),
    (6144, 4096, 2),
    (3072, 6912, 1),
    (4096, 3072, 2),
])
def test_prefill_128_body_bitwise_equality(codebook, bits, k, n, side, monkeypatch):
    require_b12x()
    from b12x.gemm.trellis_linear import _native
    from b12x.integration.cuteafd import exportable_compilation
    from b12x._lib.runtime_control import kernel_resolution_guard

    orig_init = _native.NativeTrellisLinear.__init__

    def no_128_init(self, g):
        orig_init(self, g)
        self.prefill_128_body = False

    cap = 4096
    with exportable_compilation(), monkeypatch.context() as patch:
        patch.setattr(_native.NativeTrellisLinear, "__init__", no_128_init)
        base = Case(k=k, n=n, side=side, bits=bits, rows=cap, codebook=codebook, input_dtype="bf16")
    with exportable_compilation():
        cand = Case(k=k, n=n, side=side, bits=bits, rows=cap, codebook=codebook, input_dtype="bf16")
    base.launch(cap)
    ref_full = base.output.clone()
    with kernel_resolution_guard("prefill_128_body uses precompiled kernels"):
        for rows in (1, 16, 64, 129, 130, 256, 2048, 2088, 2752, 4056, 4096):
            cand.partial.fill_(float("nan"))
            cand.output.fill_(float("nan"))
            cand.launch(rows)
            assert torch.equal(cand.output[:rows].view(torch.int32), ref_full[:rows].view(torch.int32)), (codebook, bits, k, n, side, rows)
            assert torch.isnan(cand.output[rows:]).all()


@pytest.mark.parametrize("k,n,side", [
    (4096, 4096, 1),
    (4096, 4096, 2),
    (4096, 6144, 1),
    (6144, 4096, 2),
    (8192, 4096, 2),
    (4096, 512, 1),
    (4096, 1024, 1),
    (4096, 1536, 1),
])
def test_glmf_k8_decode_mul1_bitwise_equality(k, n, side):
    require_b12x()
    from b12x.gemm.trellis_linear._glmf_k8 import is_glmf_k8_mcg
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
    from b12x._lib.runtime_control import kernel_resolution_guard

    # The stock program reads x from slot 1. The specialized route requires
    # one rotation, so bind the same x in its only slot.
    with exportable_compilation():
        case = Case(k=k, n=n, side=side, bits=8, rows=64, codebook="mul1", input_dtype="bf16")
        cand = compile_trellis_linear_aot(
            input_features=k, output_features=n, sharded_side=side, bits=8,
            codebook="mul1", rotation_count=1, max_rows=64, input_dtype="bf16",
        )
    assert not is_glmf_k8_mcg(case.program.geometry)
    assert is_glmf_k8_mcg(cand.geometry)
    case.launch(64)
    ref_64 = case.output.clone()
    assert torch.isfinite(ref_64).all()
    assert (torch.count_nonzero(ref_64, dim=1) > 0).all()
    inputs = case.inputs[1:].clone()
    with kernel_resolution_guard("glmf_k8 mul1 decode uses precompiled kernels"):
        for rows in (1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64):
            for limit in (1, 752):
                context = (k, n, side, rows, limit)
                case.partial.fill_(float("nan"))
                case.output.fill_(float("nan"))
                cand.launch(inputs, case.payload, case.scales, case.partial.flatten(),
                            case.output.flatten(), scalars=(rows, 0, limit))
                live = case.output[:rows]
                assert torch.isfinite(live).all(), context
                assert (torch.count_nonzero(live, dim=1) > 0).all(), context
                assert torch.equal(live.view(torch.int32), ref_64[:rows].view(torch.int32)), context
                assert torch.isnan(case.output[rows:]).all(), context


@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
def test_bf16_k4_live_payload_above_2gib(codebook):
    """The last 128-column unit starts exactly at the signed int32 byte limit."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    device = require_b12x()
    k, n = 8192, 524416
    unit_bytes = k * 128 // 2
    assert k * n // 2 - unit_bytes == 2**31
    wide = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=4, codebook=codebook, input_dtype="bf16",
        rotation_count=1, max_rows=1, live_rows=True,
    )
    tail = compile_trellis_linear_aot(
        input_features=k, output_features=128, bits=4, codebook=codebook, input_dtype="bf16",
        rotation_count=1, max_rows=1,
    )
    payload = torch.randint(256, (k * n // 2,), device=device, dtype=torch.uint8)
    x = torch.randn(1, k, device=device, dtype=torch.bfloat16)
    table = torch.tensor([x.data_ptr()], device=device, dtype=torch.int64)
    scales = torch.rand(k // 128, device=device, dtype=torch.float16) + 0.5
    partial = torch.empty(8 * n, device=device)
    out = torch.full((n,), float("nan"), device=device)
    ref = torch.empty(128, device=device)
    live = torch.ones(1, device=device, dtype=torch.int32)
    limit = torch.cuda.get_device_properties(device).multi_processor_count * 4
    with kernel_resolution_guard("K4 signed byte boundary"):
        wide.launch(table, payload, scales, partial, out, live, scalars=(1, 0, limit))
        tail.launch(table, payload[-unit_bytes:], scales, partial[:8 * 128], ref, scalars=(1, 0, 1))
        assert torch.isfinite(ref).all() and torch.count_nonzero(ref)
        assert torch.equal(out[-128:].view(torch.int32), ref.view(torch.int32))


# Mirrors CuteAFD's `dense_trellis::TRELLIS_PARTIAL_ROWS` / `splits_every_row` contract:
# - MCG/MUL1 (and non-FITQ) allocate at most 129 partial rows (`min(rows, 129) * splits * N * 4`).
# - FITQ (including planar codes) allocates all `rows` only when `splits > 1`.
_CUTEAFD_TRELLIS_PARTIAL_ROWS = 129
_CUTEAFD_FITQ_BITS = {
    "fitq_t4": 4, "fitq_q4k6": 6, "fitq_plain8": 8,
    "fitq_fq0p5": 20050, "fitq_fq0p75": 20075, "fitq_fq1": 20100,
    "fitq_fq1p25": 20125, "fitq_fq1p5": 20150, "fitq_fq1p75": 20175,
    "fitq_fq2": 2020, "fitq_q3k2p5": 10325, "fitq_fq3": 2030, "fitq_q2k3p5": 10235,
    "fitq_q3k4p5": 10345, "fitq_q3k5": 1035, "fitq_q3k5p5": 10355,
}


def _cuteafd_splits_every_row(codebook: str, bits: int, k: int) -> bool:
    return _CUTEAFD_FITQ_BITS.get(codebook) == bits and ((k + 1023) // 1024) > 1


def _cuteafd_partial_rows(codebook: str, bits: int, k: int, rows: int) -> int:
    if _cuteafd_splits_every_row(codebook, bits, k):
        return rows
    return min(rows, _CUTEAFD_TRELLIS_PARTIAL_ROWS)


def _decode_col_unit(
    raw: torch.Tensor, codebook: str, bits: int, k: int, n: int, side: int, nb: int,
) -> torch.Tensor:
    tiles_raw = raw[:-4 * n] if codebook in _CUTEAFD_FITQ_BITS else raw
    if side == 1:
        unit = tiles_raw.reshape(n // 128, -1)[nb]
    else:
        unit = tiles_raw.reshape(k // 128, n // 128, -1)[:, nb].contiguous()
    data = unit.cpu().numpy().tobytes()
    if codebook.startswith("fitq"):
        from tests._reference import fitq2_trellis as f2

        tiles = f2.dense_engine_tiles(f2.dense_payload_codes(data, codebook), codebook)
        row_scales = raw[-4 * n :].cpu().view(torch.float32)[nb * 128 : (nb + 1) * 128]
        scale = f2.engine_scale(row_scales, f2.DENSE_CODE[codebook]).double()
        return (f2.unit_matrix(tiles, "gate", k).double() * scale).to(raw.device)
    return torch.from_numpy(reference(codebook).decode_unit(data, bits, "gate", k)).to(
        device=raw.device, dtype=torch.float64,
    )


def test_partial_rows_contract_cpu():
    """CPU AST contract: MCG/MUL1 prefill never uses split-K partials at rows >= 130; FITQ guards by splits > 1."""
    import ast
    from pathlib import Path

    from b12x.gemm.trellis_linear._native import _PREFILL_MIN_ROWS

    from b12x.gemm.trellis_linear._fitq import FITQ_BITS

    assert _CUTEAFD_FITQ_BITS == FITQ_BITS
    assert _PREFILL_MIN_ROWS == _CUTEAFD_TRELLIS_PARTIAL_ROWS + 1
    pkg_dir = Path(__file__).resolve().parents[2] / "b12x" / "gemm" / "trellis_linear"
    assert not (pkg_dir / "_sm120_prefill.py").exists()

    def _find_method(path: Path, cls_name: str, fn_name: str) -> ast.FunctionDef:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == fn_name:
                        return item
        raise AssertionError(f"missing {cls_name}.{fn_name} in {path}")

    generic_call = _find_method(pkg_dir / "_native.py", "NativeTrellisLinear", "_generic_call")
    prefill_if = None
    for node in ast.walk(generic_call):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "rows < Int32(_PREFILL_MIN_ROWS)":
            prefill_if = node
            break
    assert prefill_if is not None, "expected rows < Int32(_PREFILL_MIN_ROWS) split in _generic_call"

    # In the rows >= 130 else-branch of MCG/MUL1 prefill, mode=4 / tail_mode=4 and `partial` are forbidden.
    for stmt in prefill_if.orelse:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                val = ast.unparse(node.value)
                targets = [ast.unparse(t) for t in node.targets]
                assert not (val == "Int32(4)" and any(t in ("mode", "tail_mode") for t in targets)), (
                    f"MCG/MUL1 rows >= 130 must not select split-K: {ast.unparse(node)}"
                )
            if isinstance(node, ast.Name):
                assert node.id != "partial", f"MCG/MUL1 rows >= 130 must not touch partial: {ast.unparse(stmt)}"

    # Nowhere in NativeTrellisLinear._generic_call may tail_mode == 4 or sm120_tail_sk exist.
    for node in ast.walk(generic_call):
        if isinstance(node, ast.Assign) and ast.unparse(node.value) == "Int32(4)":
            assert all(ast.unparse(t) != "tail_mode" for t in node.targets), ast.unparse(node)
        if isinstance(node, ast.Attribute):
            assert node.attr != "sm120_tail_sk"

    # In FitqTrellisLinear._fitq_wide_prefill, every split-K launch (at any row count) and every
    # rows >= 130 split-K route assignment must sit under a `self.splits > 1` / `>= 4` guard,
    # matching CuteAFD's `splits_every_row = fitq_codebook(cb, bits) && ceil(K/1024) > 1`.
    fitq_wide = _find_method(pkg_dir / "_fitq_linear.py", "FitqTrellisLinear", "_fitq_wide_prefill")

    def _check_fitq_guards(stmts, splits_guarded: bool, below_prefill_min: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                test_src = ast.unparse(stmt.test)
                branch_splits = splits_guarded or (
                    "self.splits > 1" in test_src or "self.splits >= 4" in test_src
                )
                is_below = test_src == "rows < Int32(_PREFILL_MIN_ROWS)"
                _check_fitq_guards(stmt.body, branch_splits, below_prefill_min or is_below)
                _check_fitq_guards(stmt.orelse, splits_guarded, below_prefill_min)
                continue
            for node in ast.walk(stmt):
                if isinstance(node, ast.Assign):
                    val = ast.unparse(node.value)
                    targets = [ast.unparse(t) for t in node.targets]
                    if val == "Int32(1)" and "use_splitk" in targets:
                        assert splits_guarded, f"FITQ use_splitk missing self.splits guard: {ast.unparse(node)}"
                    if val == "Int32(4)" and any(t in ("mode", "tail_mode") for t in targets):
                        assert splits_guarded or below_prefill_min, (
                            f"FITQ rows >= 130 split-K route missing self.splits guard: {ast.unparse(node)}"
                        )
                if isinstance(node, ast.Call):
                    fn_src = ast.unparse(node.func)
                    if any(
                        tok in fn_src
                        for tok in ("prefill_64_splitk", "reduce_64_splitk_tail", "launch_reduce")
                    ):
                        assert splits_guarded, f"FITQ split-K launch missing self.splits guard: {ast.unparse(node)}"

    _check_fitq_guards(fitq_wide.body, False, False)

    # Guard against dead tail_from_128 path returning to _sm120_a8.py.
    a8_src = (pkg_dir / "_sm120_a8.py").read_text()
    assert "tail_from_128" not in a8_src and "_tail_64x128_coord" not in a8_src


CUTEAFD_PARTIAL_GUARD_CASES = (
    # Review #2665 table shapes (MCG / MUL1: 129-row partial cap at all rows >= 130)
    ("glm53_tp2_down_k6_mcg", 8192, 6144, 2, 6, "mcg"),
    ("glm53_tp2_gu_k6_mcg", 6144, 6144, 1, 6, "mcg"),
    ("glm53_tp1_down_k6_mcg", 16384, 6144, 1, 6, "mcg"),
    ("glmf_tp1_k8_mul1_12k", 4096, 12288, 1, 8, "mul1"),
    ("glmf_tp1_k8_mul1_1536", 4096, 1536, 1, 8, "mul1"),
    ("kimi_tp2_k6_mcg", 7168, 6144, 1, 6, "mcg"),
    ("ernie_k6_mul1", 4096, 14336, 1, 6, "mul1"),
    # Qwen4 MCG / MUL1 K4 shapes (narrow N <= 1536 and splits >= 4)
    ("qwen4_o_k4_mcg", 4096, 2048, 1, 4, "mcg"),
    ("qwen4_sgu_k4_mul1", 2048, 1024, 1, 4, "mul1"),
    # FITQ shapes: splits > 1 allocates full-row partial (native split-K mode=4 & tail_mode=4);
    # splits == 1 allocates at most 129 partial rows and must never touch partial at rows >= 130.
    ("qwen4_o_fitq_t4", 4096, 2048, 1, 4, "fitq_t4"),
    ("wide6k_fitq_q4k6", 6144, 6144, 1, 6, "fitq_q4k6"),
    ("qwen4_sgu_fitq_plain8", 2048, 1024, 1, 8, "fitq_plain8"),
    ("fitq_planar_k5", 2048, 512, 1, 1035, "fitq_q3k5"),
    ("fitq_single_split_plain8", 1024, 1536, 1, 8, "fitq_plain8"),
)


@pytest.mark.parametrize(
    "label,k,n,side,bits,codebook",
    CUTEAFD_PARTIAL_GUARD_CASES,
    ids=[c[0] for c in CUTEAFD_PARTIAL_GUARD_CASES],
)
def test_cuteafd_partial_bytes_guard_band(label, k, n, side, bits, codebook):
    """Exact CuteAFD partial_bytes + 0xCD guard band at 129/130/256/512/4096 rows (memcheck-clean)."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    device = require_b12x()
    max_rows = 4096
    splits = (k + 1023) // 1024
    splits_every_row = _cuteafd_splits_every_row(codebook, bits, k)
    fitq = codebook.startswith("fitq")

    prog = compile_trellis_linear_aot(
        input_features=k,
        output_features=n,
        sharded_side=side,
        bits=bits,
        codebook=codebook,
        rotation_count=1,
        max_rows=max_rows,
        input_dtype="bf16",
    )

    gen = torch.Generator(device=device).manual_seed(2665 + k * 13 + n * 7 + bits * 3)
    x = torch.randn((max_rows, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.1
    if fitq:
        from tests._reference.fitq2_trellis import a16_perm_index

        # FITQ 2.0 A16 consumers read activations in the producer's order; the oracle uses natural x.
        xk = x.index_select(-1, a16_perm_index(k).to(device))
    inputs = torch.tensor([(xk if fitq else x).data_ptr()], device=device, dtype=torch.int64)
    from tests._reference.fitq2_trellis import dense_tile_words

    payload_bytes = k * n // 256 * 4 * dense_tile_words(codebook) + 4 * n if fitq else k * n * bits // 8
    payload = torch.randint(0, 256, (payload_bytes,), device=device, dtype=torch.uint8, generator=gen)
    if fitq:
        payload[-4 * n :].view(torch.float32).uniform_(0.2, 1.0, generator=gen)
    scales = torch.rand((k // 128,), device=device, dtype=torch.float16, generator=gen) + 0.25

    scale_k = scales.double().repeat_interleave(128)[:, None]
    wt_first = _decode_col_unit(payload, codebook, bits, k, n, side, 0) * scale_k
    wt_last = _decode_col_unit(payload, codebook, bits, k, n, side, n // 128 - 1) * scale_k

    # Always exercise the 188-SM RTX PRO 6000 routing schedule (including tail_mode & split-K).
    cta_limit = 188 * 4
    guard_bytes = 4 * 1024 * 1024
    poison_byte = 0xCD
    out = torch.empty((max_rows, n), device=device, dtype=torch.float32)
    out_exact = torch.empty((max_rows, n), device=device, dtype=torch.float32)

    for rows in (129, 130, 256, 512, 4096):
        partial_rows = _cuteafd_partial_rows(codebook, bits, k, rows)
        partial_bytes = partial_rows * splits * n * 4

        # 1. Guarded partial: exact CuteAFD partial_bytes followed by a 4 MiB 0xCD guard band.
        guarded = torch.full((partial_bytes + guard_bytes,), poison_byte, device=device, dtype=torch.uint8)
        partial_view = guarded[:partial_bytes].view(torch.float32)
        out.fill_(float("nan"))
        prog.launch(inputs, payload, scales, partial_view, out.flatten(), scalars=(rows, 0, cta_limit))
        torch.cuda.synchronize()

        guard_tail = guarded[partial_bytes:]
        corrupted = int((guard_tail != poison_byte).sum().item())
        assert corrupted == 0, f"{label} rows={rows}: overwrote {corrupted} guard-band bytes past {partial_bytes}"
        if not splits_every_row and rows >= 130:
            touched = int((guarded != poison_byte).sum().item())
            assert touched == 0, f"{label} rows={rows}: touched {touched} partial bytes at rows >= 130"
        del guarded, partial_view

        # Verify numerical oracle on both leading and trailing 128-column units across all rows.
        got = out[:rows]
        assert torch.isfinite(got).all() and torch.count_nonzero(got) > 0, (label, rows)
        if rows < max_rows:
            assert torch.isnan(out[rows:]).all(), (label, rows)
        for col_slice, wt in ((slice(0, 128), wt_first), (slice(n - 128, n), wt_last)):
            ref = x[:rows].double() @ wt
            err = float(torch.linalg.vector_norm(got[:, col_slice].double() - ref).item())
            if fitq:
                bound = max(1e-7, float(torch.linalg.vector_norm(ref).item()) * 1e-5)
            else:
                bf16_ref = (x[:rows].bfloat16() @ wt.bfloat16()).double()
                bound = max(1e-6, float(torch.linalg.vector_norm(bf16_ref - ref).item()) * 1.01)
            assert err <= bound, f"{label} rows={rows} oracle fail: err={err:.6e} > bound={bound:.6e}"

        # 2. Exact-size partial (zero slack bytes) so compute-sanitizer memcheck catches any OOB read or write.
        partial_exact = torch.empty((partial_bytes // 4,), device=device, dtype=torch.float32)
        out_exact.fill_(float("nan"))
        prog.launch(inputs, payload, scales, partial_exact, out_exact.flatten(), scalars=(rows, 0, cta_limit))
        torch.cuda.synchronize()
        assert torch.equal(out_exact[:rows].view(torch.int32), got.view(torch.int32)), (label, rows)
        del partial_exact

    del x, inputs, payload, scales, wt_first, wt_last, out, out_exact
    torch.cuda.empty_cache()
