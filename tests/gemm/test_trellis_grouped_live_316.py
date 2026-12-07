"""CPU offline AOT + SM12x GPU verification for #316 GroupedTrellis ``_g4_live`` (*d_live_rows).

Covers:
- ``b12x.integration.cuteafd.trellis_transform``:
  - ``compile_trellis_input_aot(..., groups=4, live_rows=True)``
  - ``compile_trellis_output_aot(..., groups=4, live_rows=True)``
- ``b12x.integration.cuteafd.trellis_linear`` + ``b12x.gemm.trellis_linear._native``:
  - ``compile_trellis_linear_aot(..., groups=4, live_rows=True)``
  - K6 (Kimi K3 KDA ``N=6144, K=7168``, ``mcg`` / ``mul1``)
  - K8 (Kimi K3.1 KDA ``N=6144, K=7168``, ``mcg`` / ``mul1``)
  - K4 grouped (`multiply_grouped`)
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

KIMI_GROUPED_CASES = (
    ("k6_mcg", 7168, 6144, 6, "mcg", 1),
    ("k6_mul1", 7168, 6144, 6, "mul1", 1),
    ("k8_mcg", 7168, 6144, 8, "mcg", 1),
    ("k8_mul1", 7168, 6144, 8, "mul1", 1),
)

ALL_BUCKETS = (1, 4, 8, 16, 32, 48, 64)
BUCKET64_LIVES = (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64)
GRAPH_REPLAY_SEQ = (64, 1, 16, 17, 32, 5, 0, 48, 63, 64)


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _run_cpu_py(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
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
        timeout=900,
    )


def _launch_with_optional_live(prog, *tensors, scalars):
    """Launch an AOT program, mapping ``None`` operands to a null device pointer (0)."""
    import cutlass.cute as cute

    from b12x._lib.utils import current_cuda_stream, make_ptr

    ptrs = [
        make_ptr(
            op.cute_dtype,
            0 if t is None else int(t.data_ptr()),
            cute.AddressSpace.gmem,
            assumed_align=op.align,
        )
        for op, t in zip(prog.operands, tensors)
    ]
    prog.compiled(*ptrs, *[s.value(v) for s, v in zip(prog.scalars, scalars)], current_cuda_stream())


def test_grouped_live_signatures_and_non_live_untouched():
    """Grouped non-live AOT entrypoints keep unchanged signatures; internal kernels default live_rows_ptr=None."""
    import inspect

    from b12x.gemm.trellis_linear._native import NativeTrellisLinear
    from b12x.integration.cuteafd.trellis_linear import _GroupedPointers, _GroupedPointersLive
    from b12x.integration.cuteafd.trellis_transform import (
        _GroupedInput,
        _GroupedInputLive,
        _GroupedOutput,
        _GroupedOutputLive,
        _GroupedTransform,
    )

    for cls in (_GroupedPointers, _GroupedInput, _GroupedOutput):
        assert "live_rows_ptr" not in inspect.signature(cls.__call__).parameters

    for cls in (_GroupedPointersLive, _GroupedInputLive, _GroupedOutputLive):
        sig = inspect.signature(cls.__call__)
        assert "live_rows_ptr" in sig.parameters
        assert sig.parameters["live_rows_ptr"].default is inspect.Parameter.empty

    for obj, name in (
        (_GroupedTransform, "__call__"),
        (_GroupedTransform, "kernel"),
        (NativeTrellisLinear, "call_grouped"),
        (NativeTrellisLinear, "_generic_grouped"),
        (NativeTrellisLinear, "multiply_grouped"),
        (NativeTrellisLinear, "multiply_wide_grouped"),
        (NativeTrellisLinear, "reduce_grouped"),
    ):
        fn = getattr(obj, name)
        fn = getattr(fn, "__wrapped__", fn)
        sig = inspect.signature(fn)
        assert "live_rows_ptr" in sig.parameters, f"{obj.__name__}.{name}"
        assert sig.parameters["live_rows_ptr"].default is None, f"{obj.__name__}.{name}"


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_grouped_live_aot_export_abi_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/C-header contract, and LOCAL=0/STACK=0 register census."""
    code = rf"""
import re
import struct
import subprocess
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
from b12x.integration.cuteafd.trellis_transform import (
    compile_trellis_input_aot,
    compile_trellis_output_aot,
)

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = bytes((0x7F, 0x45, 0x4C, 0x46))
    elf64_le = bytes((0x7F, 0x45, 0x4C, 0x46, 0x02, 0x01))
    images = []
    offset = 0
    while (offset := blob.find(elf_magic, offset)) != -1:
        start = offset
        offset += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != elf64_le or struct.unpack_from("<H", view, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx_s in range(shcount):
            entry = shoff + idx_s * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx_p in range(phcount):
            entry = phoff + idx_p * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images

def audit_res(obj_path: Path, scratch: Path):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no cubins in {{obj_path}}"
    rows = []
    for ci, cubin in enumerate(cubins):
        p = scratch / f"{{obj_path.stem}}_{{ci}}.cubin"
        p.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(p)], text=True)
        cur_fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((
                    cur_fn,
                    int(vals["REG"]),
                    int(vals.get("STACK", "0")),
                    int(vals.get("SHARED", "0")),
                    int(vals.get("LOCAL", "0")),
                ))
                cur_fn = None
    assert rows
    return rows

def wrapper_params(header_path: Path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{{re.escape(sym)}}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, header_path
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

describe_target({arch!r})
assert not torch.cuda.is_initialized()

cases = [
    ("input_k7168_bf16_g4", 17, lambda live: compile_trellis_input_aot(
        features=7168, input_dtype="bf16", output_dtype="bf16", max_rows=4096, groups=4, live_rows=live)),
    ("input_k7168_f16_g4", 17, lambda live: compile_trellis_input_aot(
        features=7168, input_dtype="bf16", output_dtype="f16", max_rows=64, groups=4, live_rows=live)),
    ("output_n6144_bf16_g4", 16, lambda live: compile_trellis_output_aot(
        features=6144, output_dtype="bf16", max_rows=4096, groups=4, live_rows=live)),
    ("output_n6144_f32_g4", 16, lambda live: compile_trellis_output_aot(
        features=6144, output_dtype="f32", max_rows=64, groups=4, live_rows=live)),
    ("core_k6_mcg_g4", 19, lambda live: compile_trellis_linear_aot(
        input_features=7168, output_features=6144, bits=6, codebook="mcg", sharded_side=1,
        rotation_count=4, max_rows=64, groups=4, input_dtype="bf16", live_rows=live)),
    ("core_k6_mul1_g4", 19, lambda live: compile_trellis_linear_aot(
        input_features=7168, output_features=6144, bits=6, codebook="mul1", sharded_side=1,
        rotation_count=4, max_rows=64, groups=4, input_dtype="bf16", live_rows=live)),
    ("core_k8_mcg_g4", 19, lambda live: compile_trellis_linear_aot(
        input_features=7168, output_features=6144, bits=8, codebook="mcg", sharded_side=1,
        rotation_count=4, max_rows=64, groups=4, input_dtype="bf16", live_rows=live)),
    ("core_k8_mul1_g4", 19, lambda live: compile_trellis_linear_aot(
        input_features=7168, output_features=6144, bits=8, codebook="mul1", sharded_side=1,
        rotation_count=4, max_rows=64, groups=4, input_dtype="bf16", live_rows=live)),
    ("core_k4_mul1_g4", 19, lambda live: compile_trellis_linear_aot(
        input_features=1152, output_features=256, bits=4, codebook="mul1", sharded_side=1,
        rotation_count=4, max_rows=64, groups=4, input_dtype="bf16", live_rows=live)),
]

out_dir = Path({str(tmp_path)!r}) / {arch!r}
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

with exportable_compilation():
    for label, expected_live_args, build in cases:
        base = build(False)
        live = build(True)
        assert "live_rows_ptr" not in [o.name for o in base.operands], label
        assert "live_rows" not in base.geometry, label
        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].role == "in" and live.operands[-1].align == 4, label
        assert live.operands[-1].dtype == torch.int32, label
        assert live.scalars == base.scalars, label
        assert live.geometry.get("live_rows") is True, label
        assert {{k: v for k, v in live.geometry.items() if k != "live_rows"}} == base.geometry, label
        assert live.scratch.keys() == base.scratch.keys(), label
        assert all(live.scratch[k](64) == base.scratch[k](64) for k in base.scratch), label

        sym_b, sym_l = f"{{label}}_base", f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_b, sym_b)
        live.export_to_c(str(out_dir), sym_l, sym_l)
        checked_b = validate_exported_header(base, out_dir / f"{{sym_b}}.h", sym_b)
        checked_l = validate_exported_header(live, out_dir / f"{{sym_l}}.h", sym_l)
        assert checked_l["argument_count"] == expected_live_args, (label, checked_l)
        assert checked_l["argument_count"] == checked_b["argument_count"] + 1, label

        bp = wrapper_params(out_dir / f"{{sym_b}}.h", sym_b)
        lp = wrapper_params(out_dir / f"{{sym_l}}.h", sym_l)
        n_ops = len(base.operands)
        assert len(lp) == len(bp) + 1, (label, bp, lp)
        assert bp[1 : 1 + n_ops] == lp[1 : 1 + n_ops], label
        assert bp[1 + n_ops :] == lp[2 + n_ops :], label
        assert "*" in lp[1 + n_ops], (label, lp[1 + n_ops])

        bres = audit_res(out_dir / f"{{sym_b}}.o", cubin_dir)
        lres = audit_res(out_dir / f"{{sym_l}}.o", cubin_dir)
        assert len(lres) == len(bres), (label, len(bres), len(lres))
        for (bfn, breg, bstack, bshm, bloc), (lfn, lreg, lstack, lshm, lloc) in zip(bres, lres):
            assert lloc == 0, f"{arch} {{label}} {{lfn}}: LOCAL={{lloc}} (base {{bloc}})"
            if bstack == 0:
                assert lstack == 0, f"{arch} {{label}} {{lfn}}: STACK={{lstack}} (base {{bstack}})"
        print(
            f"AUDIT {arch} {{label}}: kernels={{len(lres)}} "
            f"base_regs={{[r[1] for r in bres]}} live_regs={{[r[1] for r in lres]}} STACK=0 LOCAL=0"
        )

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("case", KIMI_GROUPED_CASES, ids=[c[0] for c in KIMI_GROUPED_CASES])
def test_grouped_trellis_live_bitwise_invariance_poison_and_graph(case):
    """SM12x oracle for K6/K8 Kimi KDA `_g4_live`:
    1. Exact bitwise `spec == decode` & cross-bucket invariance across `1..=64` and
       buckets `{1, 4, 8, 16, 32, 48, 64}` vs exact `_g4` (`live_rows=False`) and
       exact standalone references.
    2. Poison/sentinel checks on input & output padded rows `live..bucket` proving
       ZERO writes past `*live_rows_ptr` and no NaN leakage into live rows
       (zero reads of uninitialized tail rows are proved by `compute-sanitizer --tool initcheck`).
    3. Frozen kernel resolution (`kernel_resolution_guard`) + CUDA graph capture/replay
       bitwise == eager across varying `*d_live_rows` with ZERO allocations.
    """
    import torch

    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
    from b12x.integration.cuteafd.trellis_transform import (
        compile_trellis_input_aot,
        compile_trellis_output_aot,
    )

    label, k, n, bits, codebook, side = case
    dev = torch.device("cuda")
    cap = 64
    splits = (k + 1023) // 1024
    cta_limit = torch.cuda.get_device_properties(dev).multi_processor_count * 4
    gen = torch.Generator(device=dev).manual_seed(31600 + bits * 10 + (1 if codebook == "mul1" else 0))

    # Build full composed 3-stage `_g4` exact & `_g4_live` programs.
    inp_exact = compile_trellis_input_aot(
        features=k, input_dtype="bf16", output_dtype="bf16", max_rows=cap, groups=4, live_rows=False
    )
    core_exact = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=4, max_rows=cap, groups=4, input_dtype="bf16", live_rows=False,
    )
    out_exact = compile_trellis_output_aot(
        features=n, output_dtype="bf16", max_rows=cap, groups=4, live_rows=False
    )

    inp_live = compile_trellis_input_aot(
        features=k, input_dtype="bf16", output_dtype="bf16", max_rows=cap, groups=4, live_rows=True
    )
    core_live = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=4, max_rows=cap, groups=4, input_dtype="bf16", live_rows=True,
    )
    out_live = compile_trellis_output_aot(
        features=n, output_dtype="bf16", max_rows=cap, groups=4, live_rows=True
    )

    assert core_live.geometry["decode_route_thresholds"] == core_exact.geometry["decode_route_thresholds"]

    # Real non-zero inputs and weights.
    x_clean = torch.randn((cap, k), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    x_buf = x_clean.clone()
    suh = [torch.randn((k,), dtype=torch.float16, device=dev, generator=gen) * 0.5 for _ in range(4)]
    svh = [torch.randn((n,), dtype=torch.float16, device=dev, generator=gen) * 0.5 for _ in range(4)]
    payloads = [torch.randint(0, 256, (k * n * bits // 8,), dtype=torch.uint8, device=dev, generator=gen) for _ in range(4)]

    rot = [torch.empty((cap, k), dtype=torch.bfloat16, device=dev) for _ in range(4)]
    blk = [torch.empty((k // 128,), dtype=torch.float16, device=dev) for _ in range(4)]
    ptr_tbl = torch.tensor([t.data_ptr() for t in rot], dtype=torch.int64, device=dev)
    partial = torch.empty((4, cap, splits, n), dtype=torch.float32, device=dev)
    acc = [torch.empty((cap, n), dtype=torch.float32, device=dev) for _ in range(4)]
    out = [torch.empty((cap, n), dtype=torch.bfloat16, device=dev) for _ in range(4)]
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    ref_rot = [torch.empty((cap, k), dtype=torch.bfloat16, device=dev) for _ in range(4)]
    ref_blk = [torch.empty((k // 128,), dtype=torch.float16, device=dev) for _ in range(4)]
    ref_ptr_tbl = torch.tensor([t.data_ptr() for t in ref_rot], dtype=torch.int64, device=dev)
    ref_partial = torch.empty((4, cap, splits, n), dtype=torch.float32, device=dev)
    ref_acc = [torch.empty((cap, n), dtype=torch.float32, device=dev) for _ in range(4)]
    ref_out = [torch.empty((cap, n), dtype=torch.bfloat16, device=dev) for _ in range(4)]

    def run_exact(rows: int):
        inp_exact.launch(x_clean, *suh, *ref_rot, *ref_blk, scalars=(rows, cta_limit))
        core_exact.launch(
            ref_ptr_tbl, *payloads, *ref_blk, ref_partial.flatten(),
            *(a.flatten() for a in ref_acc), scalars=(rows, 0, cta_limit),
        )
        out_exact.launch(*ref_acc, *svh, *ref_out, scalars=(rows, cta_limit))

    def run_live(bucket: int):
        inp_live.launch(x_buf, *suh, *rot, *blk, d_live, scalars=(bucket, cta_limit))
        core_live.launch(
            ptr_tbl, *payloads, *blk, partial.flatten(),
            *(a.flatten() for a in acc), d_live, scalars=(bucket, 0, cta_limit),
        )
        out_live.launch(*acc, *svh, *out, d_live, scalars=(bucket, cta_limit))

    def poison_all(live: int):
        x_buf.copy_(x_clean)
        if live < cap:
            x_buf[live:].fill_(float("nan"))
        for t in rot + blk + acc + out:
            t.fill_(float("nan"))
        partial.fill_(float("nan"))

    def assert_matches_and_unpoisoned(bucket: int, live: int, exp_acc, exp_out):
        if live == 0:
            for i in range(4):
                assert torch.isnan(rot[i]).all(), f"{label} live=0 wrote rot[{i}]"
                assert torch.isnan(blk[i]).all(), f"{label} live=0 wrote blk[{i}]"
                assert torch.isnan(acc[i]).all(), f"{label} live=0 wrote acc[{i}]"
                assert torch.isnan(out[i]).all(), f"{label} live=0 wrote out[{i}]"
            assert torch.isnan(partial).all(), f"{label} live=0 wrote partial"
            return

        # Partial plane layout is [4, bucket, splits, n]; padded rows in every plane must stay NaN.
        p_used = partial.flatten()[: 4 * bucket * splits * n].view(4, bucket, splits, n)
        if live < bucket:
            assert torch.isnan(p_used[:, live:, :, :]).all(), (
                f"{label} bucket={bucket} live={live}: wrote padded partial rows"
            )
        if 4 * bucket * splits * n < partial.numel():
            assert torch.isnan(partial.flatten()[4 * bucket * splits * n :]).all(), (
                f"{label} bucket={bucket} live={live}: wrote past bucket partial extent"
            )

        for i in range(4):
            assert torch.isfinite(acc[i][:live]).all() and torch.count_nonzero(acc[i][:live]) > 0
            assert torch.isfinite(out[i][:live]).all() and torch.count_nonzero(out[i][:live]) > 0
            assert torch.equal(acc[i][:live].view(torch.uint32), exp_acc[i][:live].view(torch.uint32)), (
                f"{label} bucket={bucket} live={live} proj={i}: core acc mismatch"
            )
            assert torch.equal(out[i][:live].view(torch.uint16), exp_out[i][:live].view(torch.uint16)), (
                f"{label} bucket={bucket} live={live} proj={i}: egress out mismatch"
            )
            if live < cap:
                assert torch.isnan(rot[i][live:]).all(), f"{label} bucket={bucket} live={live}: wrote rot[{i}][live:]"
                assert torch.isnan(acc[i][live:]).all(), f"{label} bucket={bucket} live={live}: wrote acc[{i}][live:]"
                assert torch.isnan(out[i][live:]).all(), f"{label} bucket={bucket} live={live}: wrote out[{i}][live:]"

    with kernel_resolution_guard("grouped trellis _g4_live uses precompiled kernels"):
        # Compute canonical exact reference at rows=64, and prove exact `_g4` is itself
        # strictly row-count invariant across all 1..=64 decode/verify widths.
        run_exact(cap)
        torch.cuda.synchronize()
        canonical_acc = [a.clone() for a in ref_acc]
        canonical_out = [o.clone() for o in ref_out]

        for exact_rows in (1, 4, 8, 16, 17, 32, 33, 48, 63):
            for t in ref_acc + ref_out:
                t.fill_(float("nan"))
            run_exact(exact_rows)
            torch.cuda.synchronize()
            for i in range(4):
                assert torch.equal(ref_acc[i][:exact_rows].view(torch.uint32), canonical_acc[i][:exact_rows].view(torch.uint32))
                assert torch.equal(ref_out[i][:exact_rows].view(torch.uint16), canonical_out[i][:exact_rows].view(torch.uint16))

        # 1) Full sweep of live counts inside bucket=64 (with NaN-poisoned input & output tails).
        for live in BUCKET64_LIVES:
            poison_all(live)
            d_live.fill_(live)
            run_live(64)
            torch.cuda.synchronize()
            assert_matches_and_unpoisoned(64, live, canonical_acc, canonical_out)

        # 2) Cross-bucket invariance across ALL buckets {1, 4, 8, 16, 32, 48, 64}.
        for bucket in ALL_BUCKETS:
            lives = sorted({0, 1, max(1, bucket // 2), max(1, bucket - 1), bucket})
            for live in lives:
                poison_all(live)
                d_live.fill_(live)
                run_live(bucket)
                torch.cuda.synchronize()
                assert_matches_and_unpoisoned(bucket, live, canonical_acc, canonical_out)

        # 3) Clamping & null live_rows_ptr runtime fallback.
        poison_all(16)
        d_live.fill_(99)  # > bucket=16 -> clamps to 16
        run_live(16)
        torch.cuda.synchronize()
        assert_matches_and_unpoisoned(16, 16, canonical_acc, canonical_out)

        poison_all(0)
        d_live.fill_(0xFFFFFFFF)  # negative as Int32 -> clamps to 0
        run_live(16)
        torch.cuda.synchronize()
        assert_matches_and_unpoisoned(16, 0, canonical_acc, canonical_out)

        poison_all(32)
        _launch_with_optional_live(inp_live, x_buf, *suh, *rot, *blk, None, scalars=(32, cta_limit))
        _launch_with_optional_live(
            core_live, ptr_tbl, *payloads, *blk, partial.flatten(),
            *(a.flatten() for a in acc), None, scalars=(32, 0, cta_limit),
        )
        _launch_with_optional_live(out_live, *acc, *svh, *out, None, scalars=(32, cta_limit))
        torch.cuda.synchronize()
        assert_matches_and_unpoisoned(32, 32, canonical_acc, canonical_out)

        # 4) CUDA graph capture/replay bitwise == eager with ZERO allocations across varying *d_live_rows.
        for bucket in (16, 32, 64):
            d_live.fill_(bucket)
            poison_all(bucket)
            run_live(bucket)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_live(bucket)
            torch.cuda.synchronize()

            seq = [v for v in GRAPH_REPLAY_SEQ if v <= bucket]
            mem_before = torch.cuda.memory_allocated(dev)
            for live in seq:
                poison_all(live)
                d_live.fill_(live)
                graph.replay()
                torch.cuda.synchronize()
                assert_matches_and_unpoisoned(bucket, live, canonical_acc, canonical_out)
            mem_after = torch.cuda.memory_allocated(dev)
            assert mem_after == mem_before, f"{label} bucket={bucket}: CUDA graph replay allocated {mem_after - mem_before} bytes"
            del graph


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_grouped_k4_multiply_grouped_live_bitwise_and_poison():
    """Verify `multiply_grouped` (`bits < 5`, K4 MUL1) live_rows path & idle M-tile skipping."""
    import torch

    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    dev = torch.device("cuda")
    k, n, bits, cap = 1152, 256, 4, 64
    splits = (k + 1023) // 1024
    cta_limit = torch.cuda.get_device_properties(dev).multi_processor_count * 4
    gen = torch.Generator(device=dev).manual_seed(31604)

    exact = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook="mul1", sharded_side=1,
        rotation_count=4, max_rows=cap, groups=4, input_dtype="bf16", live_rows=False,
    )
    live_prog = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook="mul1", sharded_side=1,
        rotation_count=4, max_rows=cap, groups=4, input_dtype="bf16", live_rows=True,
    )

    rot_clean = [torch.randn((cap, k), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25 for _ in range(4)]
    rot = [r.clone() for r in rot_clean]
    ptr_tbl = torch.tensor([t.data_ptr() for t in rot], dtype=torch.int64, device=dev)
    ref_ptr_tbl = torch.tensor([t.data_ptr() for t in rot_clean], dtype=torch.int64, device=dev)
    payloads = [torch.randint(0, 256, (k * n * bits // 8,), dtype=torch.uint8, device=dev, generator=gen) for _ in range(4)]
    scales = [(torch.rand((k // 128,), device=dev, generator=gen) + 0.5).to(torch.float16) for _ in range(4)]

    ref_partial = torch.empty((4, cap, splits, n), dtype=torch.float32, device=dev)
    ref_out = [torch.empty((cap, n), dtype=torch.float32, device=dev) for _ in range(4)]
    partial = torch.empty((4, cap, splits, n), dtype=torch.float32, device=dev)
    out = [torch.empty((cap, n), dtype=torch.float32, device=dev) for _ in range(4)]
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    with kernel_resolution_guard("grouped K4 live uses precompiled kernels"):
        exact.launch(
            ref_ptr_tbl, *payloads, *scales, ref_partial.flatten(),
            *(o.flatten() for o in ref_out), scalars=(cap, 0, cta_limit),
        )
        torch.cuda.synchronize()

        for bucket in (16, 32, 64):
            for live in (0, 1, 8, 16, 17, 32, 33, 64):
                if live > bucket:
                    continue
                for i in range(4):
                    rot[i].copy_(rot_clean[i])
                    if live < cap:
                        rot[i][live:].fill_(float("nan"))
                    out[i].fill_(float("nan"))
                partial.fill_(float("nan"))
                d_live.fill_(live)
                live_prog.launch(
                    ptr_tbl, *payloads, *scales, partial.flatten(),
                    *(o.flatten() for o in out), d_live, scalars=(bucket, 0, cta_limit),
                )
                torch.cuda.synchronize()
                p_used = partial.flatten()[: 4 * bucket * splits * n].view(4, bucket, splits, n)
                if live < bucket:
                    assert torch.isnan(p_used[:, live:, :, :]).all()
                for i in range(4):
                    if live > 0:
                        assert torch.equal(out[i][:live].view(torch.uint32), ref_out[i][:live].view(torch.uint32))
                    if live < cap:
                        assert torch.isnan(out[i][live:]).all()
