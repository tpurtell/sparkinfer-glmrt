"""SM12x GPU oracle, invariance, graph, big-offset, real-checkpoint, and bandwidth tests for ``nvfp4_w4a16_linear``.

Covers:
- Exact-reference oracle vs FP32 dequantized matmul across all 7 Muse-Glimmer
  DFlash2 shapes (TP1 & TP2), ``M in (1, 4, 15, 16, 17, 32, 64, 128)``, both
  ``bf16`` and ``f32`` outputs, ``multiplier`` and ``reciprocal`` scale kinds,
  edge ``N`` / ``K`` shapes, and direct ``out_stride > n`` slice writes
- Strict bitwise row-count invariance across ``m16_g1``, ``m32_g2``, ``m64_g2``
  (``M = 1, 4, 15, 16, 17, 32, 33, 64, 65, 128``) and ``rows == 0`` no-op
- CUDA graph capture/replay with ``live_rows_ptr`` mutation, poison-tail
  preservation, frozen kernel resolution, and zero replay allocations
- 64-bit addressing (``Int64``) big-offset test past the ``2^31``-byte boundary
- Real ``meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`` tensor parity test
  against both the FP32 dequantized matmul oracle and ``b12x.gemm.blockscaled.w4a16``
- Warmed effective-bandwidth benchmark at ``M = 16, 32, 64`` across all 7 shapes.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.integration.cuteafd import (
    compile_nvfp4_w4a16_linear_aot,
    dequantize_nvfp4_w4a16_reference,
)
from ._cuteafd import assert_bitwise, cosine


def _has_sm12x_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(
    not _has_sm12x_gpu(),
    reason="requires an SM120 or SM121 CUDA GPU",
)

MUSE_GLIMMER_ASSISTANT_SNAPSHOT = Path(
    os.environ.get(
        "CUTEAFD_MUSE_GLIMMER_DFLASH_SNAPSHOT",
        "/mnt/sparknest/hf-home/hub/"
        "models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/"
        "snapshots/29586efd3008f8df8f0c6fd573ec283e3cd85e43",
    )
)

# All 7 distinct Muse-Glimmer DFlash2 linear roles (TP1 and TP2):
#   1. fc       2. q_proj / qkv   3. k_proj / kv   4. v_proj
#   5. o_proj   6. gate_proj / gate_up   7. down_proj
MUSE_GLIMMER_SHAPES_TP1 = (
    ("tp1_fc", 33280, 6656),
    ("tp1_qkv", 6656, 6144),
    ("tp1_kv", 6656, 2048),
    ("tp1_o_proj", 4096, 6656),
    ("tp1_gate_up", 6656, 39936),
    ("tp1_down_proj", 19968, 6656),
    ("tp1_q_proj", 6656, 4096),
)

MUSE_GLIMMER_SHAPES_TP2 = (
    ("tp2_fc", 33280, 6656),
    ("tp2_qkv", 6656, 3072),
    ("tp2_kv", 6656, 1024),
    ("tp2_o_proj", 2048, 6656),
    ("tp2_gate_up", 6656, 19968),
    ("tp2_down_proj", 9984, 6656),  # non-512-multiple K (78 * 128)
    ("tp2_k_proj", 6656, 512),
)

ROW_COUNTS = (1, 4, 15, 16, 17, 32, 64, 128)


def _make_nvfp4_weights(
    n: int,
    k: int,
    *,
    seed: int = 1098,
    scale_2: float = 0.00021,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic finite ModelOpt W4A16_NVFP4 row-major weights on GPU."""
    gen = torch.Generator(device=device).manual_seed(seed)
    weight = torch.randint(0, 256, (n, k // 2), generator=gen, device=device, dtype=torch.uint8)
    # Positive finite E4M3FN encodings in [0x20, 0x67] (~0.0625 .. 112.0), matching ModelOpt scales.
    weight_scale = torch.randint(
        0x20, 0x68, (n, k // 16), generator=gen, device=device, dtype=torch.uint8
    )
    weight_scale_2 = torch.tensor([scale_2], device=device, dtype=torch.float32)
    return weight, weight_scale, weight_scale_2


def _reference_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    *,
    global_scale_kind: str = "multiplier",
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    w_deq = dequantize_nvfp4_w4a16_reference(
        weight,
        weight_scale,
        weight_scale_2,
        global_scale_kind=global_scale_kind,
        dtype=torch.float32,
    )
    y = x.float() @ w_deq.T
    return y.to(out_dtype)


def _assert_oracle_close(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert torch.isfinite(actual).all(), f"{label}: non-finite output"
    assert torch.count_nonzero(actual) > 0, f"{label}: all-zero output"
    cos = cosine(actual, expected)
    assert cos > 0.99999, f"{label}: cosine={cos:.8f}"
    if actual.dtype == torch.bfloat16:
        atol = 3e-2
        rtol = 1.6e-2
    else:
        atol = 5e-4
        rtol = 5e-4
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.fixture(scope="module")
def programs():
    return {
        "bf16": compile_nvfp4_w4a16_linear_aot(output="bf16", live_rows=False),
        "bf16_live": compile_nvfp4_w4a16_linear_aot(output="bf16", live_rows=True),
        "f32": compile_nvfp4_w4a16_linear_aot(output="f32", live_rows=False),
        "f32_live": compile_nvfp4_w4a16_linear_aot(output="f32", live_rows=True),
        "bf16_reciprocal": compile_nvfp4_w4a16_linear_aot(
            output="bf16", global_scale_kind="reciprocal", live_rows=False
        ),
    }


@pytest.mark.parametrize("shape_spec", [*MUSE_GLIMMER_SHAPES_TP1, *MUSE_GLIMMER_SHAPES_TP2])
@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_muse_glimmer_all_shapes_and_row_counts_oracle(programs, shape_spec, output):
    """Exact-reference oracle across all 7 Muse-Glimmer TP1 & TP2 shapes and M=1..128."""
    label, k, n = shape_spec
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]

    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=hash(label) & 0xFFFF)
    gen = torch.Generator(device="cuda").manual_seed(42)
    x_full = torch.randn((max(ROW_COUNTS), k), generator=gen, device="cuda", dtype=torch.bfloat16)

    # Dequantize once in chunks if very large to keep GPU memory tidy while checking all M.
    w_deq = dequantize_nvfp4_w4a16_reference(
        weight, weight_scale, weight_scale_2, dtype=torch.float32
    )
    expected_full = (x_full.float() @ w_deq.T).to(out_dtype)
    del w_deq

    with kernel_resolution_guard(f"nvfp4_w4a16_oracle_{label}_{output}"):
        for m in ROW_COUNTS:
            out = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
            prog.launch(
                x_full[:m].contiguous(),
                weight,
                weight_scale,
                weight_scale_2,
                out,
                scalars=(m, k, n, n),
            )
            torch.cuda.synchronize()
            _assert_oracle_close(out, expected_full[:m], f"{label} {output} M={m}")


@pytest.mark.parametrize("k", [128, 256, 384, 512, 640])
@pytest.mark.parametrize("n", [1, 7, 8, 13, 16, 135, 136])
@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_edge_shapes_odd_n_and_short_k(programs, k, n, output):
    """Cover non-16-aligned/odd N and short K (< 4*128 where some warps have 0 K-blocks)."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=k * 31 + n)
    gen = torch.Generator(device="cuda").manual_seed(k * 17 + n)
    for m in (1, 16, 17, 32, 33, 64):
        x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
        out = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
        prog.launch(x, weight, weight_scale, weight_scale_2, out, scalars=(m, k, n, n))
        torch.cuda.synchronize()
        expected = _reference_matmul(x, weight, weight_scale, weight_scale_2, out_dtype=out_dtype)
        _assert_oracle_close(out, expected, f"edge K={k} N={n} M={m} {output}")


def test_reciprocal_scale_convention(programs):
    k, n, m = 2048, 1024, 32
    # Exact power-of-two scale (2^-12 vs 2^12) so multiplier and reciprocal match bitwise.
    weight, weight_scale, s2_mul = _make_nvfp4_weights(n, k, seed=777, scale_2=1.0 / 4096.0)
    s2_rec = torch.tensor([4096.0], device="cuda", dtype=torch.float32)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    out_mul = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    out_rec = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    programs["bf16"].launch(x, weight, weight_scale, s2_mul, out_mul, scalars=(m, k, n, n))
    programs["bf16_reciprocal"].launch(x, weight, weight_scale, s2_rec, out_rec, scalars=(m, k, n, n))
    torch.cuda.synchronize()
    expected = _reference_matmul(
        x, weight, weight_scale, s2_rec, global_scale_kind="reciprocal", out_dtype=torch.bfloat16
    )
    _assert_oracle_close(out_rec, expected, "reciprocal")
    assert_bitwise(out_rec, out_mul, "reciprocal vs multiplier exact power-of-2 scale 2^-12")


@pytest.mark.parametrize("output", ["bf16", "f32"])
def test_out_stride_direct_qkv_slice_writes(programs, output):
    """Write separate Q, K, V projections directly into one [M, N_q+N_k+N_v] buffer via out_stride."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]
    k = 6656
    widths = (2048, 512, 512)
    total_n = sum(widths)
    m = 32

    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    parts = [
        _make_nvfp4_weights(w, k, seed=100 + idx, scale_2=0.00017 + 1e-5 * idx)
        for idx, w in enumerate(widths)
    ]

    # Pre-fill with NaN sentinel to verify every column is written cleanly with no clobber.
    fused_out = torch.full((m, total_n), float("nan"), device="cuda", dtype=out_dtype)
    expected_parts = []
    col_offset = 0
    for (w_t, s_t, s2_t), width in zip(parts, widths):
        # Pass base pointer at element offset col_offset with row pitch total_n
        # (16B aligned since widths are multiples of 512).
        dst_ptr_tensor = fused_out.reshape(-1)[col_offset:]
        prog.launch(x, w_t, s_t, s2_t, dst_ptr_tensor, scalars=(m, k, width, total_n))
        expected_parts.append(_reference_matmul(x, w_t, s_t, s2_t, out_dtype=out_dtype))
        col_offset += width
    torch.cuda.synchronize()

    expected = torch.cat(expected_parts, dim=1)
    _assert_oracle_close(fused_out, expected, f"out_stride_qkv_{output}")


@pytest.mark.parametrize("output", ["bf16", "f32"])
@pytest.mark.parametrize("k,n", [(6656, 6144), (9984, 6656), (6656, 1024)])
def test_strict_bitwise_row_count_invariance_and_zero_rows_noop(programs, output, k, n):
    """Bit-identical outputs per row across M=1,4,15,16,17,32,33,64,65,128 (all 3 tile kernels)."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    prog = programs[output]
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=2026)

    sweep = (1, 4, 15, 16, 17, 32, 33, 64, 65, 128)
    gen = torch.Generator(device="cuda").manual_seed(99)
    x_full = torch.randn((max(sweep), k), generator=gen, device="cuda", dtype=torch.bfloat16)

    # Zero-row no-op must leave poisoned output untouched.
    poison = torch.full((4, n), 123.5, device="cuda", dtype=out_dtype)
    poison_saved = poison.clone()
    prog.launch(x_full[:1], weight, weight_scale, weight_scale_2, poison, scalars=(0, k, n, n))
    torch.cuda.synchronize()
    assert_bitwise(poison, poison_saved, f"rows=0 noop {output}")

    outputs = {}
    with kernel_resolution_guard(f"nvfp4_invariance_{output}_{k}_{n}"):
        for m in sweep:
            out = torch.full((m, n), float("nan"), device="cuda", dtype=out_dtype)
            prog.launch(
                x_full[:m].contiguous(),
                weight,
                weight_scale,
                weight_scale_2,
                out,
                scalars=(m, k, n, n),
            )
            torch.cuda.synchronize()
            outputs[m] = out

    ref_full = outputs[max(sweep)]
    for m in sweep:
        assert_bitwise(outputs[m], ref_full[:m], f"invariance {output} K={k} N={n} M={m} vs M=128")


@pytest.mark.parametrize("output", ["bf16", "f32"])
@pytest.mark.parametrize("bucket_rows", [16, 32, 64, 128])
def test_cuda_graph_live_rows_replay_poison_tail_and_zero_alloc(
    programs, output, bucket_rows, monkeypatch
):
    """Bucketed CUDA graph capture/replay with live_rows mutation, poison tail, and bitwise parity."""
    out_dtype = torch.bfloat16 if output == "bf16" else torch.float32
    base_prog = programs[output]
    live_prog = programs[f"{output}_live"]
    k, n = 6656, 3072
    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=31415)

    gen = torch.Generator(device="cuda").manual_seed(2718)
    x_buf = torch.randn((bucket_rows, k), generator=gen, device="cuda", dtype=torch.bfloat16)
    out_buf = torch.empty((bucket_rows, n), device="cuda", dtype=out_dtype)
    live_hdr = torch.tensor([bucket_rows], device="cuda", dtype=torch.int32)

    # Pre-warm before capture.
    live_prog.launch(
        x_buf, weight, weight_scale, weight_scale_2, out_buf, live_hdr,
        scalars=(bucket_rows, k, n, n),
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard(f"nvfp4_graph_capture_{output}_b{bucket_rows}"):
        with torch.cuda.graph(graph):
            live_prog.launch(
                x_buf, weight, weight_scale, weight_scale_2, out_buf, live_hdr,
                scalars=(bucket_rows, k, n, n),
            )

    poison_val = torch.tensor(float(-7.25), device="cuda", dtype=out_dtype)
    live_seq = [0, 1, 4, 15, 16, 17, 32, 48, 64, bucket_rows, bucket_rows + 17]
    # Keep unique values <= bucket_rows plus one overflow clamp check.
    seen = set()
    test_lives = []
    for lv in live_seq:
        if lv <= bucket_rows or lv == bucket_rows + 17:
            if lv not in seen:
                seen.add(lv)
                test_lives.append(lv)

    for lv in test_lives:
        x_buf.normal_()
        out_buf.fill_(poison_val)
        live_hdr.fill_(lv)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("unexpected allocation in replay"))
            with kernel_resolution_guard(f"nvfp4_graph_replay_{output}_b{bucket_rows}_l{lv}"):
                graph.replay()
        torch.cuda.synchronize()

        eff = min(max(lv, 0), bucket_rows)
        if eff > 0:
            eager = torch.full((eff, n), float("nan"), device="cuda", dtype=out_dtype)
            base_prog.launch(
                x_buf[:eff].contiguous(),
                weight,
                weight_scale,
                weight_scale_2,
                eager,
                scalars=(eff, k, n, n),
            )
            torch.cuda.synchronize()
            assert_bitwise(out_buf[:eff], eager, f"graph live={lv} bucket={bucket_rows} {output}")
        if eff < bucket_rows:
            expected_tail = torch.full((bucket_rows - eff, n), poison_val, device="cuda", dtype=out_dtype)
            assert_bitwise(
                out_buf[eff:], expected_tail, f"poison tail live={lv} bucket={bucket_rows} {output}"
            )
    graph.reset()


def test_int64_big_offset_addressing_past_2gb(programs):
    """Verify Int64 row/output byte addressing does not overflow past 2^31 bytes."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < (4 << 30):
        pytest.skip(f"need >= 4 GiB free VRAM for 2 GiB big-offset test, got {free_bytes / (1<<30):.2f} GiB")

    # Allocate a >2 GiB output buffer via large out_stride so the tail rows cross 2^31 bytes:
    # rows=128, out_stride=8_388_608 (16 MiB/row in BF16) => 128 * 16 MiB = 2.0 GiB;
    # use rows=136 => 2.125 GiB (> 2^31 bytes!).
    k, n = 256, 128
    rows = 136
    out_stride = 8 * 1024 * 1024  # 16 MiB/row -> row 135 starts at byte 2,264,924,160 (> 2^31)
    assert (rows - 1) * out_stride * 2 > (1 << 31)

    weight, weight_scale, weight_scale_2 = _make_nvfp4_weights(n, k, seed=6464)
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16)
    big_out = torch.empty((rows, out_stride), device="cuda", dtype=torch.bfloat16)
    # Poison the last 16 rows' active columns before launch.
    big_out[rows - 16 :, :n] = float("nan")

    programs["bf16"].launch(
        x, weight, weight_scale, weight_scale_2, big_out, scalars=(rows, k, n, out_stride)
    )
    torch.cuda.synchronize()

    expected = _reference_matmul(x, weight, weight_scale, weight_scale_2, out_dtype=torch.bfloat16)
    _assert_oracle_close(big_out[:, :n].contiguous(), expected, "int64_big_offset_out_gt_2gb")


@pytest.mark.skipif(
    not (MUSE_GLIMMER_ASSISTANT_SNAPSHOT / "model.safetensors").is_file(),
    reason="local Muse-Glimmer-1.5-30B-NVFP4-assistant snapshot not mounted",
)
def test_real_muse_glimmer_assistant_checkpoint_gpu_parity(programs):
    """Run real tensors from Muse-Glimmer-1.5-30B-NVFP4-assistant on GPU vs FP32 oracle & blockscaled.w4a16."""
    from b12x._lib.intrinsics import swizzle_block_scale
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall, prepare_default

    st_path = MUSE_GLIMMER_ASSISTANT_SNAPSHOT / "model.safetensors"
    with st_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
        header.pop("__metadata__", None)

        def load_tensor(name: str) -> torch.Tensor:
            info = header[name]
            s, e = info["data_offsets"]
            f.seek(data_start + s)
            buf = bytearray(f.read(e - s))
            dt = {"U8": torch.uint8, "F8_E4M3": torch.uint8, "F32": torch.float32}[info["dtype"]]
            t = torch.frombuffer(buf, dtype=dt)
            if info["shape"]:
                t = t.reshape(info["shape"])
            else:
                t = t.reshape(1)
            return t.to(device="cuda", copy=True)

        stems = (
            "fc",
            "layers.0.self_attn.q_proj",
            "layers.0.self_attn.k_proj",
            "layers.0.self_attn.v_proj",
            "layers.0.self_attn.o_proj",
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.0.mlp.down_proj",
        )
        gen = torch.Generator(device="cuda").manual_seed(1098)
        for stem in stems:
            w = load_tensor(f"{stem}.weight")
            ws = load_tensor(f"{stem}.weight_scale")
            s2 = load_tensor(f"{stem}.weight_scale_2")
            n, k_half = map(int, w.shape)
            k = k_half * 2

            for m in (1, 16, 32, 64):
                x = torch.randn((m, k), generator=gen, device="cuda", dtype=torch.bfloat16)
                out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                programs["bf16"].launch(x, w, ws, s2, out, scalars=(m, k, n, n))
                torch.cuda.synchronize()
                expected = _reference_matmul(x, w, ws, s2, out_dtype=torch.bfloat16)
                _assert_oracle_close(out, expected, f"real:{stem} M={m}")

            # Also cross-check against b12x.gemm.blockscaled.w4a16 on layers.0.self_attn.o_proj.
            if stem == "layers.0.self_attn.o_proj":
                x16 = torch.randn((16, k), generator=gen, device="cuda", dtype=torch.bfloat16)
                out_aot = torch.empty((16, n), device="cuda", dtype=torch.bfloat16)
                programs["bf16"].launch(x16, w, ws, s2, out_aot, scalars=(16, k, n, n))
                swizzled = swizzle_block_scale(ws.view(torch.float8_e4m3fn)).contiguous()
                packed = blockscaled.pack_weight(
                    w, swizzled, recipe="nvfp4", global_scale=s2, global_scale_kind="multiplier"
                )
                plan = blockscaled.plan(
                    blockscaled.query_from_call(x16, packed, activation_mode="a16")
                )
                prepare_default(plan.request(name="w4a16-crosscheck", prepare_call=lambda s: PreparedCall(run=lambda: None)))
                out_b12x = blockscaled.w4a16(
                    x16, w, swizzled, s2, global_scale_kind="multiplier", plan=plan
                )
                torch.cuda.synchronize()
                _assert_oracle_close(out_aot, out_b12x, f"real:{stem} vs blockscaled.w4a16")


@pytest.mark.skipif(
    os.environ.get("B12X_RUN_NVFP4_BENCH", "0") != "1",
    reason="set B12X_RUN_NVFP4_BENCH=1 to run the warmed bandwidth benchmark",
)
def test_warmed_bandwidth_benchmark_muse_glimmer_shapes(programs):
    """Measure warmed latency and effective weight bandwidth at M=16, 32, 64."""
    prog = programs["bf16"]
    warmup, iters = 10, 50
    for label, k, n in MUSE_GLIMMER_SHAPES_TP1:
        w, ws, s2 = _make_nvfp4_weights(n, k, seed=4096)
        weight_bytes = n * (k // 2) + n * (k // 16) + 4
        for m in (16, 32, 64):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            for _ in range(warmup):
                prog.launch(x, w, ws, s2, out, scalars=(m, k, n, n))
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                prog.launch(x, w, ws, s2, out, scalars=(m, k, n, n))
            end.record()
            torch.cuda.synchronize()
            ms = start.elapsed_time(end) / iters
            total_bytes = weight_bytes + (m * k + m * n) * 2
            gbps = (total_bytes / 1e9) / (ms / 1e3)
            print(
                f"BENCH {label:16s} K={k:5d} N={n:5d} M={m:2d}: "
                f"{ms * 1000:7.1f} us  eff_bw={gbps:7.1f} GB/s  w_MB={weight_bytes / 1e6:5.1f}"
            )
