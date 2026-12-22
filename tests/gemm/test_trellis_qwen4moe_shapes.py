"""Dense trellis gates at the Qwen4-35B-A3B MC compact-core shapes (#610).

The seven side-1 whole shapes of CuteAFD's QWEN4MOE_SHAPES, including the K=512 shared down,
the N=512/640 projections and the N=248320 vocabulary head no earlier family ships. Gates are the
established dense trellis ones: the FP64 reference within 1.01x a BF16 GEMM's error (MCG/MUL1,
``test_native_trellis_linear``) or 1e-5 relative (FITQ, ``test_fitq_trellis_linear``), bitwise
row-count and CTA-budget invariance, and fused K8 bitwise equal to the unfused three programs.

Every 128-feature output shard of a weight repeats one random payload chunk, so the CPU reference
decodes one chunk however wide the shape is (the kernels read every shard).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from tests.conftest import require_b12x

# (name, K, N): QWEN4MOE_SHAPES in CuteAFD's export_b12x_dense_trellis_k6_aot.py.
SHAPES = (
    ("qwen4moe_qkv", 2048, 8192),
    ("qwen4moe_gdn_z", 2048, 4096),
    ("qwen4moe_o", 4096, 2048),
    ("qwen4moe_kv_shared_gate_up", 2048, 512),
    ("qwen4moe_index_qk", 2048, 640),
    ("qwen4moe_shared_down", 512, 2048),
    ("qwen4moe_lm_head", 2048, 248320),
)
F32_OUTPUTS = {248320}


def _module(name):
    path = Path(__file__).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(n):
    return 16 if n > 100_000 else 64


def _payload(rng, k, n, bits):
    chunk = rng.integers(0, 256, k * 128 * bits // 8, dtype=np.uint8)
    return chunk, np.tile(chunk, n // 128)


def _check_rows_and_ctas(launch, output, partial, expected, rows_cap):
    for rows in (1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 48, 63, 64):
        if rows > rows_cap:
            break
        for limit in (1, 48, 188 * 4):
            partial.fill_(float("nan"))
            output.fill_(float("nan"))
            launch(rows, limit)
            assert torch.equal(output[:rows].view(torch.int32), expected[:rows].view(torch.int32)), (rows, limit)
            assert torch.isnan(output[rows:]).all()


@pytest.mark.parametrize("bits", [6, 8])
@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@pytest.mark.parametrize("name,k,n", SHAPES)
def test_mcg_mul1_accuracy_rows_and_ctas(name, k, n, codebook, bits):
    require_b12x()
    from tests._reference.native_trellis import Reference
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rows = _rows(n)
    rng = np.random.default_rng(610 + k + n)
    chunk, raw = _payload(rng, k, n, bits)
    unit = torch.tensor(Reference(codebook).decode_unit(chunk.tobytes(), bits, "gate", k))
    x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=torch.bfloat16)
    inputs = torch.tensor([x.data_ptr()], dtype=torch.int64, device="cuda")
    payload = torch.tensor(raw, dtype=torch.uint8, device="cuda")
    scales = torch.tensor(rng.uniform(.5, 2, k // 128), dtype=torch.float16, device="cuda")
    weight = unit.double() * scales.cpu().double().repeat_interleave(128)[:, None]
    partial = torch.empty((rows, (k + 1023) // 1024, n), dtype=torch.float32, device="cuda")
    output = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    program = compile_trellis_linear_aot(input_features=k, output_features=n, sharded_side=1, bits=bits,
                                         codebook=codebook, rotation_count=1, max_rows=rows, input_dtype="bf16")
    launch = lambda r, limit: program.launch(inputs, payload, scales, partial.flatten(), output.flatten(),  # noqa: E731
                                             scalars=(r, 0, limit))
    launch(rows, 188 * 4)
    expected = output.clone()
    exact = x.cpu().double() @ weight
    # The established bound: a BF16 GEMM over the BF16-rounded weight, BF16 output.
    baseline = (x @ weight.bfloat16().cuda()).double().cpu()
    got = expected.cpu().double().view(rows, n // 128, 128)
    for shard in (0, n // 256, n // 128 - 1):
        error = torch.linalg.vector_norm(got[:, shard] - exact)
        bound = torch.linalg.vector_norm(baseline - exact)
        assert error <= 1.01 * bound, (shard, error.item(), bound.item())
    # The shards repeat one chunk: every shard's output is the same.
    assert torch.equal(got[:, 0], got[:, -1])
    _check_rows_and_ctas(launch, output, partial, expected, rows)


@pytest.mark.parametrize("codebook", ["fitq_q4k6", "fitq_plain8"])
@pytest.mark.parametrize("name,k,n", SHAPES)
def test_fitq_accuracy_rows_and_ctas(name, k, n, codebook):
    require_b12x()
    from tests._reference import fitq2_trellis as ref
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    bits = ref.DENSE_BITS[codebook]
    rows = _rows(n)
    rng = np.random.default_rng(611 + k + n)
    chunk, q = ref.dense_tiles(rng, k * 128 // 256, codebook)
    raw = np.tile(np.frombuffer(chunk, dtype=np.uint8), n // 128)
    srow = torch.tensor(rng.uniform(0.25, 4.0, n), dtype=torch.float32)
    tail = np.frombuffer(srow.numpy().tobytes(), dtype=np.uint8)
    payload = torch.tensor(np.concatenate([raw, tail]), dtype=torch.uint8, device="cuda")
    fragments = ref.dense_matrix(q, codebook, k, 128, 1).double()
    scale = ref.engine_scale(srow, ref.DENSE_CODE[codebook]).double()
    x = torch.tensor(rng.normal(0, .1, (rows, k)), device="cuda", dtype=torch.bfloat16)
    # FITQ 2.0 A16 consumers read activations in the producer's order.
    xk = x.index_select(-1, ref.a16_perm_index(k).cuda())
    inputs = torch.tensor([xk.data_ptr()], dtype=torch.int64, device="cuda")
    blocks = torch.tensor(rng.uniform(.5, 2, k // 128), dtype=torch.float16, device="cuda")
    partial = torch.empty((rows, (k + 1023) // 1024, n), dtype=torch.float32, device="cuda")
    output = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    program = compile_trellis_linear_aot(input_features=k, output_features=n, sharded_side=1, bits=bits,
                                         codebook=codebook, rotation_count=1, max_rows=rows, input_dtype="bf16")
    launch = lambda r, limit: program.launch(inputs, payload, blocks, partial.flatten(), output.flatten(),  # noqa: E731
                                             scalars=(r, 0, limit))
    launch(rows, 188 * 4)
    expected = output.clone()
    rowsum = x.cpu().double() @ (fragments * blocks.cpu().double().repeat_interleave(128)[:, None])
    for shard in (0, n // 256, n // 128 - 1):
        cols = slice(shard * 128, shard * 128 + 128)
        exact = rowsum * scale[cols][None, :]
        error = torch.linalg.vector_norm(expected[:, cols].cpu().double() - exact) / torch.linalg.vector_norm(exact)
        assert error <= 1e-5, (shard, error.item())
    _check_rows_and_ctas(launch, output, partial, expected, rows)


@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@pytest.mark.parametrize("name,k,n", SHAPES)
def test_fused_k8_bitwise_equals_unfused(name, k, n, codebook):
    require_b12x()
    fused = _module("test_native_trellis_fused_k8")
    fused.test_fused_k8_all_families_bitwise_oracle(
        "qwen4moe", name, k, n, 1, codebook, "f32" if n in F32_OUTPUTS else "bf16")
