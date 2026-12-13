"""Zero-waste ``live_rows`` programs shared by several CuteAFD families.

- Non-fused K4/K6/K8 trellis cores (``compile_trellis_linear_aot``).
- Native block-128 FP8 projections (``compile_native_fp8_projection_aot``).
- Ordered-K16 BF16 projections (``compile_bf16_projection_aot``).

CPU tests compile and export offline for SM120 and SM121. GPU oracles check
that a CUDA graph captured at a bucket replays every live count with the bits
of an exact-row launch and stores no padded row.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]

# (label, K, N, bits, codebook, sharded_side): one geometry per decode route family.
TRELLIS_CASES = (
    ("k6_low_route_wide_verify", 7168, 3072, 6, "mcg", 1),
    ("k6_folded_parallel_k128", 3072, 7168, 6, "mul1", 2),
    ("k6_wide_one", 1536, 18432, 6, "mcg", 1),
    ("k6_verify_folded", 7168, 1536, 6, "mul1", 1),
    ("k6_pair", 16384, 6144, 6, "mcg", 1),
    ("k6_vocab_head", 7168, 163840, 6, "mcg", 1),
    ("k8_mult", 4096, 12288, 8, "mul1", 1),
    ("k8_opt_split1", 1024, 8192, 8, "mul1", 1),
    ("k8_wide", 16384, 6144, 8, "mcg", 1),
    ("k4_legacy", 4096, 4096, 4, "mul1", 1),
    ("k4_qkv", 2048, 9216, 4, "mcg", 1),
    ("k4_tp2_input_units", 6144, 4096, 4, "mul1", 2),
)
# Kernel census subset: every live kernel family without the vocabulary head's compile time.
CENSUS_CASES = ("k6_low_route_wide_verify", "k6_folded_parallel_k128", "k6_verify_folded",
                "k6_pair", "k8_mult", "k8_opt_split1", "k8_wide", "k4_legacy", "k4_qkv", "k4_tp2_input_units")
FP8_CASES = ((4096, 16384, "bf16"), (8192, 1536, "bf16"), (6144, 2048, "f32"))
BF16_CASES = ((4096, 4096, "bf16"), (2048, 6144, "f32"))


def _run_py(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_shared_live_rows_aot_export_and_backwards_compat(tmp_path: Path, arch: str):
    """Live programs append ``live_rows_ptr`` to an unchanged ABI and export valid C headers."""
    code = f"""
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.native_projection import (
    compile_bf16_projection_aot,
    compile_native_fp8_projection_aot,
)
from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

describe_target({arch!r})
assert not torch.cuda.is_initialized()

cases = [
    (f"trellis_{{label}}", lambda live, k=k, n=n, bits=bits, book=book, side=side: compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=book, sharded_side=side,
        rotation_count=1, max_rows=64, input_dtype="bf16", live_rows=live))
    for label, k, n, bits, book, side in {TRELLIS_CASES!r}
]
cases += [
    (f"native_attention_n{{n}}_k{{k}}_m{{rows}}_{{out}}", lambda live, n=n, k=k, rows=rows, out=out:
        compile_native_fp8_projection_aot(input_features=k, output_features=n, max_rows=rows,
                                          output=out, live_rows=live))
    for n, k, out in {FP8_CASES!r} for rows in (64, 4096)
]
cases += [
    (f"draft_bf16_k{{k}}_n{{n}}_{{out}}", lambda live, n=n, k=k, out=out:
        compile_bf16_projection_aot(input_features=k, output_features=n, output=out, live_rows=live))
    for n, k, out in {BF16_CASES!r}
]

out_dir = Path({str(tmp_path)!r}) / {arch!r}
out_dir.mkdir(parents=True, exist_ok=True)
with exportable_compilation():
    for label, build in cases:
        base = build(False)
        live = build(True)
        assert "live_rows_ptr" not in [o.name for o in base.operands], label
        assert not base.geometry.get("live_rows"), label
        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].role == "in" and live.operands[-1].align == 4, label
        assert live.scalars == base.scalars, label
        assert live.geometry["live_rows"] is True, label
        assert {{key: v for key, v in live.geometry.items() if key != "live_rows"}} == base.geometry, label
        assert live.scratch.keys() == base.scratch.keys(), label
        assert all(live.scratch[name](64) == base.scratch[name](64) for name in base.scratch), label
        sym = f"{{label}}_live"
        live.export_to_c(str(out_dir), sym, sym)
        validate_exported_header(live, out_dir / f"{{sym}}.h", sym)

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def test_trellis_linear_live_rows_rejects_unsupported_geometry():
    """Live trellis cores exist only for 1..64-row MCG/MUL1 decode geometries."""
    from b12x.gemm.trellis_linear._native import LIVE_DECODE_MAX_ROWS, live_rows_unsupported
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot, geometry

    assert LIVE_DECODE_MAX_ROWS == 64

    def g(**kw):
        args = dict(bits=6, codebook="mcg", sharded_side=1, rotation_count=1, max_rows=64, input_dtype="bf16")
        args.update(kw)
        k = args.pop("k", 7168)
        n = args.pop("n", 3072)
        return geometry(k, n, **args)

    assert live_rows_unsupported(g()) is None
    assert live_rows_unsupported(g(bits=4, codebook="mul1", k=4096, n=4096)) is None
    assert live_rows_unsupported(g(bits=8, codebook="mul1", k=4096, n=12288)) is None
    assert live_rows_unsupported(g(groups=4, rotation_count=4, k=7168, n=6144)) is None
    assert live_rows_unsupported(g(bits=8, codebook="mul1", groups=4, rotation_count=4, k=7168, n=6144)) is None
    assert "max_rows" in live_rows_unsupported(g(max_rows=65))
    assert "max_rows" in live_rows_unsupported(g(max_rows=4096))
    assert "max_rows" in live_rows_unsupported(g(groups=4, rotation_count=4, max_rows=65))
    assert "codebook" in live_rows_unsupported(g(bits=4, codebook="e4m3", input_dtype="f16"))
    assert "codebook" in live_rows_unsupported(g(bits=6, codebook="e4m3", groups=4, rotation_count=4))
    assert "sharded_side" in live_rows_unsupported(g(groups=4, rotation_count=4, sharded_side=2))
    assert "compact" in live_rows_unsupported(g(k=4608, n=201088))
    assert "compact" in live_rows_unsupported(g(k=4608, n=100608, compact_head_shard=True))
    assert "fused K8" in live_rows_unsupported(g(bits=8, k=4096, n=4096))

    for kwargs in (
        dict(input_features=7168, output_features=3072, bits=6, codebook="mcg", max_rows=4096),
        dict(input_features=7168, output_features=6144, bits=6, codebook="mcg", max_rows=65,
             groups=4, rotation_count=4),
        dict(input_features=7168, output_features=6144, bits=6, codebook="mcg", max_rows=64,
             groups=4, rotation_count=4, sharded_side=2),
        dict(input_features=4096, output_features=4096, bits=8, codebook="mcg", max_rows=64),
    ):
        kwargs.setdefault("rotation_count", 1)
        with pytest.raises(ValueError, match="live_rows"):
            compile_trellis_linear_aot(input_dtype="bf16", live_rows=True, **kwargs)

    from b12x.integration.cuteafd.native_projection import compile_native_fp8_projection_aot
    with pytest.raises(ValueError, match="capacity"):
        compile_native_fp8_projection_aot(input_features=4096, output_features=4096, max_rows=128, live_rows=True)


@pytest.mark.parametrize("live", [False, True])
def test_native_fp8_projection_scale_extent_rounds_up(live):
    """N off a 128 multiple (2112) still declares every scale row the kernels read."""
    import torch

    from b12x.integration.cuteafd._fp8_weights import fp8_scale_shape
    from b12x.integration.cuteafd.native_projection import native_fp8_projection_operands

    for n, k, rows in ((2112, 2048, 17), (4096, 16384, 32)):
        ops = {o.name: o for o in native_fp8_projection_operands(n, k, torch.bfloat16, live)}
        assert ops["scales"].shape == f"[{rows},{k // 128}]"
        assert fp8_scale_shape(n, k) == (rows, k // 128)
        assert ops["weight"].shape == f"[{n},{k}]"
        assert ("live_rows_ptr" in ops) is live


def test_live_rows_ptr_threaded_through_trellis_decode():
    """Every decode dispatcher and kernel accepts ``live_rows_ptr`` defaulting to ``None``."""
    import inspect

    from b12x.gemm.trellis_linear._native import NativeTrellisLinear

    names = (
        "__call__", "_generic_call", "_decode", "_gemini_decode", "_decode_existing", "_legacy",
        "call_grouped", "_generic_grouped", "multiply_grouped", "multiply_wide_grouped", "reduce_grouped",
        "_launch_k8_opt", "_launch_k8_mult", "_decode_k8", "_launch_parallel_k128", "_launch_k6_opt",
        "_launch_k6_pair", "_launch_k6_wide_one", "_decode_k6", "_decode_k6_astra",
        "reduce_gemini", "reduce_nc_128", "multiply_narrow", "multiply_gemini", "multiply_wide_gemini",
        "multiply_folded", "multiply_k6_folded", "multiply", "multiply_wide", "reduce",
        "multiply_k6_pair", "multiply_k6_wide", "multiply_k8_wide", "multiply_k8_opt_narrow",
        "multiply_k8_opt_16", "multiply_k6_opt_narrow", "multiply_k6_opt_16",
    )
    for name in names:
        fn = getattr(NativeTrellisLinear, name)
        fn = getattr(fn, "__wrapped__", fn)
        sig = inspect.signature(fn)
        assert "live_rows_ptr" in sig.parameters, name
        assert sig.parameters["live_rows_ptr"].default is None, name


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_shared_live_rows_kernel_census(tmp_path: Path, arch: str):
    """Live programs emit the exact programs' kernels and add no spilling kernel."""
    code = f"""
import subprocess
from pathlib import Path
import cutlass
import cutlass.cute as cute
import torch
from b12x._lib.aot_target import describe_target
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.integration.cuteafd._common import exportable_compilation
from b12x.integration.cuteafd import trellis_linear as tl
from b12x.integration.cuteafd.native_projection import _Bf16LaunchLive, _Fp8Launch, _Fp8LaunchLive
from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection, decode_tma_tiles

describe_target({arch!r})
assert not torch.cuda.is_initialized()
out_dir = Path({str(tmp_path)!r})
stream = current_cuda_stream()

def ptr(dt, align=16):
    return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=align)

def census(d):
    kernels = []
    for f in sorted(d.glob("*.cubin")):
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(f)], text=True)
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                kernels.append({{}})
            elif s.startswith("REG:"):
                kernels[-1] = {{t.split(":")[0]: int(t.split(":")[1]) for t in s.split()
                               if ":" in t and t.split(":")[1].isdigit()}}
    return kernels

def compile_pair(label, exact, live, args, live_at):
    found = []
    for variant, launch, extra in (("exact", exact, ()), ("live", live, (ptr(cutlass.Uint32, 4),))):
        d = out_dir / f"{{label}}_{{variant}}"
        d.mkdir()
        call = list(args)
        call[live_at:live_at] = extra
        cute.compile(launch, *call, options=f"--keep-cubin --dump-dir={{d}}")
        found.append(census(d))
    ex, lv = found
    assert len(lv) == len(ex) and ex, (label, len(ex), len(lv))
    for a, b in zip(ex, lv):
        assert b["LOCAL"] == 0, (label, a, b)
        if a["STACK"] == 0:
            assert b["STACK"] == 0, (label, a, b)

with exportable_compilation():
    for label, k, n, bits, book, side in {TRELLIS_CASES!r}:
        if label not in {CENSUS_CASES!r}:
            continue
        g = tl.geometry(k, n, bits=bits, codebook=book, sharded_side=side, rotation_count=1,
                        max_rows=64, input_dtype="bf16")
        args = [ptr(cutlass.Int64), ptr(cutlass.Uint8), ptr(cutlass.Float16), ptr(cutlass.Float32),
                ptr(cutlass.Float32), cutlass.Int32(1), cutlass.Int32(0), cutlass.Int32(1), stream]
        compile_pair(label, tl._Pointers(g), tl._PointersLive(g), args, 5)
    for n, k, out in {FP8_CASES!r}:
        dt = cutlass.BFloat16 if out == "bf16" else cutlass.Float32
        args = [ptr(cutlass.BFloat16), ptr(cutlass.Uint8), ptr(cutlass.Float32, 4), ptr(dt), ptr(cutlass.Uint8),
                cutlass.Int32(1), stream]
        compile_pair(f"fp8_{{n}}_{{k}}", _Fp8Launch(n, k, dt), _Fp8LaunchLive(n, k, dt), args, 5)
    for n, k, out in {BF16_CASES!r}:
        dt = cutlass.BFloat16 if out == "bf16" else cutlass.Float32
        proj = TmaBf16Projection(n, k, out_dtype=dt, tiles_by_rows=decode_tma_tiles(n, k))
        args = [ptr(cutlass.BFloat16), ptr(cutlass.BFloat16), ptr(dt), cutlass.Int32(1), stream]
        compile_pair(f"bf16_{{n}}_{{k}}", proj, _Bf16LaunchLive(proj), args, 3)

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _launch_null_live(prog, *tensors, scalars):
    """Launch a live program with a null ``live_rows_ptr`` (the exact-row fallback)."""
    import cutlass.cute as cute

    from b12x._lib.utils import current_cuda_stream, make_ptr

    ptrs = [
        make_ptr(op.cute_dtype, 0 if t is None else int(t.data_ptr()), cute.AddressSpace.gmem,
                 assumed_align=op.align)
        for op, t in zip(prog.operands, tensors)
    ]
    prog.compiled(*ptrs, *[s.value(v) for s, v in zip(prog.scalars, scalars)], current_cuda_stream())


def _replay_oracle(label, launch_live, launch_exact, d_live, outputs, buckets, bands, cap,
                   bucket_route_min=1):
    """Capture ``launch_live`` per bucket; check every live count against exact launches.

    ``outputs`` are the tensors whose rows ``>= live`` must stay untouched (NaN).
    ``bands[bucket]`` is the lowest live count that shares the bucket's route:
    live counts inside the band must equal the exact launch at their own rows.
    Live counts from ``bucket_route_min`` up run the bucket's own route and must
    also equal the exact launch at the bucket's rows. A program that switches
    routes on the live count inside a bucket (the FP8 GEMV/W8A16 edge) passes a
    ``bucket_route_min`` above that edge.
    """
    import torch

    view = {torch.bfloat16: torch.uint16, torch.float32: torch.uint32}
    out = outputs[-1]
    ref = torch.empty_like(out)
    for bucket, lives in buckets:
        d_live.fill_(bucket)
        launch_live(bucket)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch_live(bucket)
        ref.fill_(float("nan"))
        launch_exact(bucket, ref)
        torch.cuda.synchronize()
        at_bucket = ref.clone()
        for live in lives:
            for t in outputs:
                t.fill_(float("nan"))
            d_live.fill_(live)
            graph.replay()
            torch.cuda.synchronize()
            for t in outputs:
                assert torch.isnan(t.view(cap, -1)[live:]).all(), f"{label}: padded rows written bucket={bucket} live={live}"
            if live == 0:
                continue
            got = out[:live].view(view[out.dtype])
            if live >= bucket_route_min:
                assert torch.equal(got, at_bucket[:live].view(view[out.dtype])), \
                    f"{label}: live != exact(bucket) bucket={bucket} live={live}"
            assert torch.isfinite(out[:live]).all() and torch.count_nonzero(out[:live]) > 0
            if live >= bands[bucket]:
                ref.fill_(float("nan"))
                launch_exact(live, ref)
                torch.cuda.synchronize()
                assert torch.equal(got, ref[:live].view(view[out.dtype])), \
                    f"{label}: live != exact(live) bucket={bucket} live={live}"
        del graph


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("case", TRELLIS_CASES, ids=[c[0] for c in TRELLIS_CASES])
def test_trellis_linear_live_rows_bitwise_graph(case):
    """GPU oracle: non-fused trellis core live rows replay exact-row bits; padded rows stay untouched."""
    import torch

    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    label, k, n, bits, book, side = case
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(4242)
    cap = 64
    common = dict(input_features=k, output_features=n, bits=bits, codebook=book, sharded_side=side,
                  rotation_count=1, max_rows=cap, input_dtype="bf16")
    exact = compile_trellis_linear_aot(**common, live_rows=False)
    live_prog = compile_trellis_linear_aot(**common, live_rows=True)
    edges = list(exact.geometry["decode_route_thresholds"])
    assert live_prog.geometry["decode_route_thresholds"] == edges
    splits = exact.geometry["splits"]
    cta_limit = torch.cuda.get_device_properties(dev).multi_processor_count * 4

    rotated = torch.randn((cap, k), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5
    table = torch.tensor([rotated.data_ptr()], dtype=torch.int64, device=dev)
    payload = torch.randint(0, 256, (k * n * bits // 8,), dtype=torch.uint8, device=dev, generator=gen)
    scales = (torch.rand((k // 128,), device=dev, generator=gen) + 0.5).to(torch.float16)
    partial = torch.empty((cap, splits, n), dtype=torch.float32, device=dev)
    out = torch.empty((cap, n), dtype=torch.float32, device=dev)
    ref_partial = torch.empty_like(partial)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def launch_live(rows):
        live_prog.launch(table, payload, scales, partial, out, d_live, scalars=(rows, 0, cta_limit))

    def launch_exact(rows, dst):
        exact.launch(table, payload, scales, ref_partial, dst, scalars=(rows, 0, cta_limit))

    # Buckets on every route edge and 64; the band of a bucket starts above the previous edge.
    rungs = sorted(set(edges) | {cap})
    buckets, bands, prev = [], {}, 0
    for bucket in rungs:
        lives = sorted({0, 1, prev, prev + 1, (prev + bucket) // 2, bucket - 1, bucket} - {-1})
        buckets.append((bucket, [v for v in lives if 0 <= v <= bucket]))
        bands[bucket] = prev + 1
        prev = bucket
    _replay_oracle(label, launch_live, launch_exact, d_live, (partial, out), buckets, bands, cap)

    # Null live_rows_ptr falls back to the bucket rows.
    out.fill_(float("nan"))
    ref = torch.full_like(out, float("nan"))
    _launch_null_live(live_prog, table, payload, scales, partial, out, None, scalars=(48, 0, cta_limit))
    launch_exact(48, ref)
    torch.cuda.synchronize()
    assert torch.equal(out[:48].view(torch.uint32), ref[:48].view(torch.uint32))
    assert torch.isnan(out[48:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("case", FP8_CASES, ids=[f"n{c[0]}_k{c[1]}_{c[2]}" for c in FP8_CASES])
def test_native_fp8_projection_live_rows_bitwise_graph(case):
    """GPU oracle: native FP8 projections keep exact-row bits through the 64-row GEMV edge."""
    import torch

    from b12x.integration.cuteafd.native_projection import compile_native_fp8_projection_aot

    n, k, output = case
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(777)
    dtype = torch.bfloat16 if output == "bf16" else torch.float32
    x = torch.randn((128, k), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    w = (torch.randn((n, k), dtype=torch.float32, device=dev, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    w = w.view(torch.uint8)
    scales = torch.rand((n // 128, k // 128), dtype=torch.float32, device=dev, generator=gen) + 0.25
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # Buckets above 64 rows launch the GEMV for live counts up to 64 and W8A16 above,
    # behind device-side live bounds: every live count keeps its own exact-row route.
    for capacity, buckets, bands, bucket_route_min in (
        (64, ((16, (0, 1, 8, 15, 16)), (32, (0, 1, 15, 16, 17, 32)), (64, (0, 1, 16, 17, 33, 63, 64))),
         {16: 1, 32: 1, 64: 1}, 1),
        (4096, ((96, (0, 1, 64, 65, 96)), (128, (0, 1, 17, 64, 65, 97, 128))), {96: 1, 128: 1}, 65),
    ):
        exact = compile_native_fp8_projection_aot(input_features=k, output_features=n, max_rows=capacity,
                                                  output=output, live_rows=False)
        live_prog = compile_native_fp8_projection_aot(input_features=k, output_features=n, max_rows=capacity,
                                                      output=output, live_rows=True)
        rows = max(b for b, _ in buckets)
        out = torch.empty((rows, n), dtype=dtype, device=dev)
        scratch = torch.empty((exact.scratch["scratch"](rows),), dtype=torch.uint8, device=dev)

        def launch_live(r):
            live_prog.launch(x, w, scales, out, scratch, d_live, scalars=(r,))

        def launch_exact(r, dst):
            exact.launch(x, w, scales, dst, scratch, scalars=(r,))

        _replay_oracle(f"fp8 n{n} k{k} m{capacity}", launch_live, launch_exact, d_live, (out,),
                       buckets, bands, rows, bucket_route_min)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("case", BF16_CASES, ids=[f"n{c[0]}_k{c[1]}_{c[2]}" for c in BF16_CASES])
def test_bf16_projection_live_rows_bitwise_graph(case):
    """GPU oracle: BF16 row-tiled projections keep exact-row bits for every live count."""
    import torch

    from b12x.integration.cuteafd.native_projection import compile_bf16_projection_aot

    n, k, output = case
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(99)
    dtype = torch.bfloat16 if output == "bf16" else torch.float32
    exact = compile_bf16_projection_aot(input_features=k, output_features=n, output=output, live_rows=False)
    live_prog = compile_bf16_projection_aot(input_features=k, output_features=n, output=output, live_rows=True)
    limits = [entry[0] for entry in exact.geometry["tiles_by_rows"]]
    rows = 128
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    w = torch.randn((n, k), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
    out = torch.empty((rows, n), dtype=dtype, device=dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    rungs = sorted({r for r in limits if r <= rows} | {16, 32, 48, 64, 96, rows})
    buckets = [(b, sorted({0, 1, b // 2, b - 1, b})) for b in rungs]
    # Each tiles_by_rows entry retiles one ordered-K16 accumulation, so every live count
    # is expected to match its own exact-row launch.
    bands = {b: 1 for b in rungs}

    def launch_live(r):
        live_prog.launch(x, w, out, d_live, scalars=(r,))

    def launch_exact(r, dst):
        exact.launch(x, w, dst, scalars=(r,))

    _replay_oracle(f"bf16 n{n} k{k}", launch_live, launch_exact, d_live, (out,), buckets, bands, rows)


def test_sm120_no_runtime_decode_dispatch():
    """Live-row pointer must never steer host dispatch or inner compute loops on SM120."""
    import ast

    allowed_bucket_tests = {
        "rows <= Int32(8)",
        "rows <= Int32(16)",
        "rows <= Int32(32)",
        "rows <= Int32(48)",
    }

    def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == name:
                return node
        raise AssertionError(f"missing class {name}")

    def _find_method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
        for node in cls.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
        raise AssertionError(f"missing method {cls.name}.{name}")

    decode_tree = ast.parse((ROOT / "b12x/gemm/trellis_linear/_sm120_decode.py").read_text())
    decode_cls = _find_class(decode_tree, "Sm120Decode")
    for name in ("__call__", "_launch_bucket", "launch_reduce", "_n16_par_m8_loop", "_n16_par_m16_tiled_loop"):
        fn = _find_method(decode_cls, name)
        for node in ast.walk(fn):
            if isinstance(node, (ast.If, ast.IfExp)):
                names = {v.id for v in ast.walk(node.test) if isinstance(v, ast.Name)}
                assert "live_rows_ptr" not in names, (name, ast.unparse(node.test))
                if name == "__call__":
                    if "rows" in names:
                        assert ast.unparse(node.test) in allowed_bucket_tests, ast.unparse(node.test)
                else:
                    assert "rows" not in names, (name, ast.unparse(node.test))

    decode_smem_fn = _find_method(decode_cls, "decode_smem")
    for loop in ast.walk(decode_smem_fn):
        if isinstance(loop, (ast.For, ast.While)):
            for node in ast.walk(loop):
                if isinstance(node, (ast.If, ast.IfExp)):
                    names = {v.id for v in ast.walk(node.test) if isinstance(v, ast.Name)}
                    assert not (names & {"rows", "live_rows_ptr"}), ast.unparse(node.test)

    a8_tree = ast.parse((ROOT / "b12x/gemm/trellis_linear/_sm120_a8.py").read_text())
    a8_cls = _find_class(a8_tree, "Sm120PrefillA8")
    for name in ("launch_quantize", "launch_h128_quantize", "launch_gemm"):
        fn = _find_method(a8_cls, name)
        for node in ast.walk(fn):
            if isinstance(node, (ast.If, ast.IfExp)):
                names = {v.id for v in ast.walk(node.test) if isinstance(v, ast.Name)}
                assert not (names & {"rows", "live_rows_ptr"}), (name, ast.unparse(node.test))
