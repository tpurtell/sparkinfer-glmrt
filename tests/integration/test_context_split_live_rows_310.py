"""CPU offline AOT + SM12x GPU verification for #310 live_rows support:

- ``b12x.integration.cuteafd.context_split``: ``dsa_candidate_merge`` and ``lse_combine2``
- ``b12x.integration.cuteafd.kimi_split``: ``compile_kimi_kda_core_aot`` passthrough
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
        timeout=300,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_context_split_and_kimi_kda_live_rows_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header compatibility, and zero-spill cubin audit."""
    code = rf"""
import inspect
import re
import struct
import subprocess
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd._kda_contract import KDAGeometry
from b12x.integration.cuteafd.context_split import (
    _CandidateMerge,
    _Combine,
    compile_dsa_candidate_merge_aot,
    compile_lse_combine2_aot,
)
from b12x.integration.cuteafd.kimi_split import compile_kimi_kda_core_aot

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# Signature check on internal launchers and kernels.
for cls, method in (
    (_CandidateMerge, "_launch"),
    (_CandidateMerge, "kernel"),
    (_Combine, "_launch"),
    (_Combine, "kernel"),
):
    sig = inspect.signature(getattr(cls, method))
    assert "live_rows_ptr" in sig.parameters, f"{{cls.__name__}}.{{method}} missing live_rows_ptr"
    assert sig.parameters["live_rows_ptr"].default is None

cases = [
    ("dsa_candidate_merge_k512", lambda live: compile_dsa_candidate_merge_aot(topk=512, live_rows=live)),
    ("dsa_candidate_merge_k1024", lambda live: compile_dsa_candidate_merge_aot(topk=1024, live_rows=live)),
    ("dsa_candidate_merge_k2048", lambda live: compile_dsa_candidate_merge_aot(topk=2048, live_rows=live)),
    ("lse_combine2_h32", lambda live: compile_lse_combine2_aot(heads=32, has_sink=False, live_rows=live)),
    ("lse_combine2_h32_sink", lambda live: compile_lse_combine2_aot(heads=32, has_sink=True, live_rows=live)),
    ("lse_combine2_h48", lambda live: compile_lse_combine2_aot(heads=48, has_sink=False, live_rows=live)),
    ("lse_combine2_h64_sink", lambda live: compile_lse_combine2_aot(heads=64, has_sink=True, live_rows=live)),
    (
        "kimi_kda_core_h48",
        lambda live: compile_kimi_kda_core_aot(
            KDAGeometry(hidden=7168, kda_heads=48), max_rows=64, decode=True, live_rows=live
        ),
    ),
    (
        "kimi_kda_core_h96",
        lambda live: compile_kimi_kda_core_aot(
            KDAGeometry(hidden=7168, kda_heads=96), max_rows=64, decode=True, live_rows=live
        ),
    ),
]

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
        for idx in range(shcount):
            entry = shoff + idx * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx in range(phcount):
            entry = phoff + idx * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images

def audit_object_res_usage(obj_path: Path, scratch_dir: Path) -> list[tuple[str, int, int, int, int]]:
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no embedded CUDA cubins found in {{obj_path}}"
    rows = []
    for idx, cubin in enumerate(cubins):
        cubin_path = scratch_dir / f"{{obj_path.stem}}_{{idx}}.cubin"
        cubin_path.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
        cur_fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                reg = int(vals["REG"])
                stack = int(vals.get("STACK", "0"))
                shared = int(vals.get("SHARED", "0"))
                local = int(vals.get("LOCAL", "0"))
                rows.append((cur_fn, reg, stack, shared, local))
                cur_fn = None
    assert rows, f"no GPU functions found in {{obj_path}}"
    return rows

def extract_wrapper_params(header_path: Path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{{re.escape(sym)}}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, f"wrapper declaration not found in {{header_path}}: {{text}}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

out_dir = Path({str(tmp_path)!r}) / {arch!r}
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

with exportable_compilation():
    for label, build in cases:
        base = build(False)
        live = build(True)

        # 1. Backwards compatibility for live_rows=False.
        assert "live_rows_ptr" not in [o.name for o in base.operands], label
        assert "live_rows" not in base.geometry, label

        # 2. Live ABI appends live_rows_ptr as trailing operand, preserves scalars and base geometry.
        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].role == "in", label
        assert live.operands[-1].align == 4, label
        assert live.operands[-1].dtype == torch.int32, label
        assert live.scalars == base.scalars, label
        assert live.geometry.get("live_rows") is True, label
        assert {{k: v for k, v in live.geometry.items() if k != "live_rows"}} == base.geometry, label

        # 3. Export both base and live to C, validate headers, and compare exact parameter lists.
        sym_base = f"{{label}}_base"
        sym_live = f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_base, sym_base)
        live.export_to_c(str(out_dir), sym_live, sym_live)
        validate_exported_header(base, out_dir / f"{{sym_base}}.h", sym_base)
        validate_exported_header(live, out_dir / f"{{sym_live}}.h", sym_live)

        base_params = extract_wrapper_params(out_dir / f"{{sym_base}}.h", sym_base)
        live_params = extract_wrapper_params(out_dir / f"{{sym_live}}.h", sym_live)
        # Wrapper params are: metadata*, <operand ptrs...>, <scalars...>, stream.
        # Live inserts exactly one pointer param (live_rows_ptr) right after base operands.
        n_base_ops = len(base.operands)
        assert len(live_params) == len(base_params) + 1, (label, base_params, live_params)
        # First param (metadata*) carries the symbol name; strip symbol prefix for structural equality.
        assert base_params[1 : 1 + n_base_ops] == live_params[1 : 1 + n_base_ops], label
        assert base_params[1 + n_base_ops :] == live_params[2 + n_base_ops :], label
        assert "*" in live_params[1 + n_base_ops], (label, live_params[1 + n_base_ops])

        # 4. Audit cuobjdump -res-usage on both base and live objects: STACK:0, LOCAL:0, no duplicate kernels.
        base_res = audit_object_res_usage(out_dir / f"{{sym_base}}.o", cubin_dir)
        live_res = audit_object_res_usage(out_dir / f"{{sym_live}}.o", cubin_dir)
        assert len(live_res) <= len(base_res), f"{{label}}: duplicate kernels emitted ({{len(live_res)}} vs {{len(base_res)}})"
        for tag, res in (("base", base_res), ("live", live_res)):
            for fn, reg, stack, shared, local in res:
                assert stack == 0 and local == 0, (
                    f"{{arch}} {{label}} {{tag}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                )

        # Print compact audit summary line.
        b_max_reg = max(r[1] for r in base_res)
        l_max_reg = max(r[1] for r in live_res)
        b_max_smem = max(r[3] for r in base_res)
        l_max_smem = max(r[3] for r in live_res)
        print(
            f"AUDIT {{arch}} {{label}}: base_kernels={{len(base_res)}} live_kernels={{len(live_res)}} "
            f"base_reg={{b_max_reg}} live_reg={{l_max_reg}} "
            f"base_smem={{b_max_smem}} live_smem={{l_max_smem}} STACK=0 LOCAL=0"
        )

# 5. Prefill Kimi KDA rejects live_rows=True cleanly.
try:
    compile_kimi_kda_core_aot(KDAGeometry(hidden=7168, kda_heads=48), max_rows=64, decode=False, live_rows=True)
except ValueError as exc:
    assert "decode" in str(exc)
else:
    raise AssertionError("compile_kimi_kda_core_aot(decode=False, live_rows=True) did not fail closed")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _launch_with_null_live(prog, *tensors, scalars):
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr

    stream = current_cuda_stream()
    ptrs = []
    for i, (op, t) in enumerate(zip(prog.operands, tensors)):
        if t is None:
            # Explicit NULL (0) for live_rows_ptr; aligned dummy address for unused operands like sink.
            addr = 0 if op.name == "live_rows_ptr" else 16
        else:
            addr = int(t.data_ptr())
        ptrs.append(make_ptr(op.cute_dtype, addr, cute.AddressSpace.gmem, assumed_align=op.align))
    vals = [s.value(v) for s, v in zip(prog.scalars, scalars)]
    prog.compiled(*ptrs, *vals, stream)


def _gpu_alloc_count() -> int:
    import torch

    stats = torch.cuda.memory_stats()
    return int(stats.get("allocation.all.allocated", 0))


LIVE_SWEEP = (0, 1, 4, 8, 16, 17, 32, 48, 64)
GRAPH_MUTATION_SEQ = (0, 1, 17, 64, 7)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("topk", [512, 1024, 2048])
def test_dsa_candidate_merge_live_rows_gpu_bitwise_and_graph(topk: int):
    """GPU oracle: dsa_candidate_merge live_rows bitwise exactness, clamping, NULL fallback, and frozen graph replay."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.context_split import compile_dsa_candidate_merge_aot

    dev = torch.device("cuda")
    bucket_rows = 64
    table_stride = topk // 16
    gen = torch.Generator(device="cpu").manual_seed(3100 + topk)

    prog_exact = compile_dsa_candidate_merge_aot(topk=topk, live_rows=False)
    prog_live = compile_dsa_candidate_merge_aot(topk=topk, live_rows=True)

    # Build valid sorted candidate runs per shard with ties, +/-inf, -0.0, empty rows, and -1 padding.
    raw_idx = torch.stack([torch.randperm(8 * topk, generator=gen)[: 2 * topk] for _ in range(bucket_rows)]).int()
    raw_idx[0].fill_(-1)
    raw_idx[1, 3:] = -1
    raw_idx[16, 17:] = -1
    raw_scores = torch.randn((bucket_rows, 2 * topk), generator=gen)
    raw_scores[2::4] = torch.randint(-2, 3, (bucket_rows // 4, 2 * topk), generator=gen).float()
    raw_scores[:, ::19] = -0.0
    raw_scores[:, ::23] = float("inf")
    raw_scores[:, ::29] = -float("inf")
    raw_scores[raw_idx < 0] = -float("inf")

    # Sort each half in total (score desc, logical index asc, -1 last) order.
    half_v, half_i = [], []
    for s in (0, 1):
        sv = raw_scores[:, s * topk : (s + 1) * topk]
        si = raw_idx[:, s * topk : (s + 1) * topk]
        out_v = torch.full((bucket_rows, topk), -float("inf"), dtype=torch.float32)
        out_i = torch.full((bucket_rows, topk), -1, dtype=torch.int32)
        for r in range(bucket_rows):
            picks = sorted(
                (j for j in range(topk) if int(si[r, j]) >= 0),
                key=lambda j: (-float(sv[r, j].double()), int(si[r, j])),
            )
            if picks:
                out_i[r, : len(picks)] = si[r, picks]
                out_v[r, : len(picks)] = sv[r, picks]
        half_v.append(out_v)
        half_i.append(out_i)

    scores_clean = torch.cat(half_v, dim=1).to(dev)
    indices_clean = torch.cat(half_i, dim=1).to(dev)
    table_clean = (
        (torch.randperm(table_stride, generator=gen) + 5)
        .int()
        .to(dev)[None]
        .expand(bucket_rows, -1)
        .contiguous()
    )

    scores_in = scores_clean.clone()
    indices_in = indices_clean.clone()
    table_in = table_clean.clone()
    ov_live = torch.empty((bucket_rows, topk), dtype=torch.float32, device=dev)
    oi_live = torch.empty((bucket_rows, topk), dtype=torch.int32, device=dev)
    slots_live = torch.empty((bucket_rows, topk), dtype=torch.int32, device=dev)
    lens_live = torch.empty((bucket_rows,), dtype=torch.int32, device=dev)
    ov_ref = torch.empty_like(ov_live)
    oi_ref = torch.empty_like(oi_live)
    slots_ref = torch.empty_like(slots_live)
    lens_ref = torch.empty_like(lens_live)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def poison_tail(live: int):
        scores_in.copy_(scores_clean)
        indices_in.copy_(indices_clean)
        table_in.copy_(table_clean)
        if live < bucket_rows:
            # Out-of-bounds logical indices + NaN scores in tail: any padded CTA reading these will fault under memcheck.
            scores_in[live:].fill_(float("nan"))
            indices_in[live:].fill_(99999999)
            table_in[live:].fill_(-999999)
        ov_live.fill_(float("nan"))
        oi_live.fill_(-777)
        slots_live.fill_(-777)
        lens_live.fill_(-777)

    def check_against_exact(live: int, rank: int, expected_active: int | None = None):
        act = live if expected_active is None else expected_active
        if act > 0:
            ov_ref.fill_(float("nan"))
            oi_ref.fill_(-777)
            slots_ref.fill_(-777)
            lens_ref.fill_(-777)
            prog_exact.launch(
                scores_clean, indices_clean, ov_ref, oi_ref, table_clean, slots_ref, lens_ref,
                scalars=(act, table_stride, rank),
            )
            torch.cuda.synchronize()
            assert torch.equal(ov_live[:act].view(torch.int32), ov_ref[:act].view(torch.int32))
            assert torch.equal(oi_live[:act], oi_ref[:act])
            assert torch.equal(slots_live[:act], slots_ref[:act])
            assert torch.equal(lens_live[:act], lens_ref[:act])
            if act > 1:
                assert (lens_live[1:act] >= 0).all() and int(lens_live[:act].sum().item()) >= 0
        if act < bucket_rows:
            assert torch.isnan(ov_live[act:]).all()
            assert (oi_live[act:] == -777).all()
            assert (slots_live[act:] == -777).all()
            assert (lens_live[act:] == -777).all()

    for rank in (0, 1):
        # 1. Eager sweep across all M in LIVE_SWEEP.
        for live in LIVE_SWEEP:
            poison_tail(live)
            d_live.fill_(live)
            prog_live.launch(
                scores_in, indices_in, ov_live, oi_live, table_in, slots_live, lens_live, d_live,
                scalars=(bucket_rows, table_stride, rank),
            )
            torch.cuda.synchronize()
            check_against_exact(live, rank)

        # 2. Clamping: live > bucket_rows clamps to bucket_rows; negative i32 clamps to 0.
        poison_tail(bucket_rows)
        d_live.fill_(bucket_rows + 37)
        prog_live.launch(
            scores_in, indices_in, ov_live, oi_live, table_in, slots_live, lens_live, d_live,
            scalars=(bucket_rows, table_stride, rank),
        )
        torch.cuda.synchronize()
        check_against_exact(bucket_rows, rank)

        poison_tail(0)
        d_live.fill_(0xFFFFFFFF)
        prog_live.launch(
            scores_in, indices_in, ov_live, oi_live, table_in, slots_live, lens_live, d_live,
            scalars=(bucket_rows, table_stride, rank),
        )
        torch.cuda.synchronize()
        check_against_exact(0, rank)

        # 3. NULL live_rows_ptr falls back to full bucket_rows.
        poison_tail(bucket_rows)
        _launch_with_null_live(
            prog_live,
            scores_in, indices_in, ov_live, oi_live, table_in, slots_live, lens_live, None,
            scalars=(bucket_rows, table_stride, rank),
        )
        torch.cuda.synchronize()
        check_against_exact(bucket_rows, rank)

        # 4. Frozen CUDA graph capture & replay mutating *d_live_rows in-place (0 recompiles, 0 replay allocs).
        poison_tail(bucket_rows)
        d_live.fill_(bucket_rows)
        with kernel_resolution_guard("dsa_candidate_merge_live_graph"):
            prog_live.launch(
                scores_in, indices_in, ov_live, oi_live, table_in, slots_live, lens_live, d_live,
                scalars=(bucket_rows, table_stride, rank),
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                prog_live.launch(
                    scores_in, indices_in, ov_live, oi_live, table_in, slots_live, lens_live, d_live,
                    scalars=(bucket_rows, table_stride, rank),
                )
            torch.cuda.synchronize()
            for live in GRAPH_MUTATION_SEQ:
                poison_tail(live)
                d_live.fill_(live)
                alloc_before = _gpu_alloc_count()
                graph.replay()
                alloc_after = _gpu_alloc_count()
                torch.cuda.synchronize()
                assert alloc_after == alloc_before, "CUDA graph replay performed GPU allocations"
                check_against_exact(live, rank)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("heads,has_sink", [(32, False), (32, True), (48, False), (64, True)])
def test_lse_combine2_live_rows_gpu_bitwise_and_graph(heads: int, has_sink: bool):
    """GPU oracle: lse_combine2 live_rows bitwise exactness, clamping, NULL fallback, and frozen graph replay."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.context_split import compile_lse_combine2_aot

    dev = torch.device("cuda")
    bucket_rows = 64
    gen = torch.Generator(device=dev).manual_seed(4100 + heads * 2 + int(has_sink))

    prog_exact = compile_lse_combine2_aot(heads=heads, has_sink=has_sink, live_rows=False)
    prog_live = compile_lse_combine2_aot(heads=heads, has_sink=has_sink, live_rows=True)

    o0_clean = torch.randn((bucket_rows, heads, 512), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5
    o1_clean = torch.randn((bucket_rows, heads, 512), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5
    l0_clean = torch.randn((bucket_rows, heads), dtype=torch.float32, device=dev, generator=gen) * 20.0
    l1_clean = torch.randn((bucket_rows, heads), dtype=torch.float32, device=dev, generator=gen) * 20.0
    # Empty shards & poisoned empty partials inside live rows.
    l0_clean[0].fill_(-float("inf"))
    l1_clean[0].fill_(-float("inf"))
    o0_clean[0].fill_(float("nan"))
    o1_clean[0].fill_(float("nan"))
    l0_clean[1].fill_(-float("inf"))
    o0_clean[1].fill_(float("nan"))
    l1_clean[2].fill_(-float("inf"))
    o1_clean[2].fill_(float("nan"))
    sink = torch.randn((heads,), dtype=torch.float32, device=dev, generator=gen) * 5.0 if has_sink else None

    o0_in = o0_clean.clone()
    o1_in = o1_clean.clone()
    l0_in = l0_clean.clone()
    l1_in = l1_clean.clone()
    out_live = torch.empty((bucket_rows, heads, 512), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(out_live)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def poison_tail(live: int):
        o0_in.copy_(o0_clean)
        o1_in.copy_(o1_clean)
        l0_in.copy_(l0_clean)
        l1_in.copy_(l1_clean)
        if live < bucket_rows:
            o0_in[live:].fill_(float("nan"))
            o1_in[live:].fill_(float("nan"))
            l0_in[live:].fill_(float("nan"))
            l1_in[live:].fill_(float("nan"))
        out_live.fill_(float("nan"))

    def check_against_exact(live: int):
        if live > 0:
            out_ref.fill_(float("nan"))
            prog_exact.launch(o0_clean, l0_clean, o1_clean, l1_clean, sink, out_ref, scalars=(live,))
            torch.cuda.synchronize()
            assert torch.equal(out_live[:live].view(torch.uint16), out_ref[:live].view(torch.uint16))
            assert torch.isfinite(out_live[:live]).all()
            assert (out_live[0] == 0).all()
            if live > 1:
                assert torch.count_nonzero(out_live[1:live]) > 0
        if live < bucket_rows:
            assert torch.isnan(out_live[live:]).all()

    # 1. Eager sweep across all M in LIVE_SWEEP.
    for live in LIVE_SWEEP:
        poison_tail(live)
        d_live.fill_(live)
        prog_live.launch(o0_in, l0_in, o1_in, l1_in, sink, out_live, d_live, scalars=(bucket_rows,))
        torch.cuda.synchronize()
        check_against_exact(live)

    # 2. Clamping: live > bucket_rows clamps to bucket_rows; negative i32 clamps to 0.
    poison_tail(bucket_rows)
    d_live.fill_(bucket_rows + 55)
    prog_live.launch(o0_in, l0_in, o1_in, l1_in, sink, out_live, d_live, scalars=(bucket_rows,))
    torch.cuda.synchronize()
    check_against_exact(bucket_rows)

    poison_tail(0)
    d_live.fill_(0xFFFFFFFF)
    prog_live.launch(o0_in, l0_in, o1_in, l1_in, sink, out_live, d_live, scalars=(bucket_rows,))
    torch.cuda.synchronize()
    check_against_exact(0)

    # 3. NULL live_rows_ptr falls back to full bucket_rows.
    poison_tail(bucket_rows)
    _launch_with_null_live(
        prog_live, o0_in, l0_in, o1_in, l1_in, sink, out_live, None, scalars=(bucket_rows,),
    )
    torch.cuda.synchronize()
    check_against_exact(bucket_rows)

    # 4. Frozen CUDA graph capture & replay mutating *d_live_rows in-place (0 recompiles, 0 replay allocs).
    poison_tail(bucket_rows)
    d_live.fill_(bucket_rows)
    with kernel_resolution_guard("lse_combine2_live_graph"):
        prog_live.launch(o0_in, l0_in, o1_in, l1_in, sink, out_live, d_live, scalars=(bucket_rows,))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_live.launch(o0_in, l0_in, o1_in, l1_in, sink, out_live, d_live, scalars=(bucket_rows,))
        torch.cuda.synchronize()
        for live in GRAPH_MUTATION_SEQ:
            poison_tail(live)
            d_live.fill_(live)
            alloc_before = _gpu_alloc_count()
            graph.replay()
            alloc_after = _gpu_alloc_count()
            torch.cuda.synchronize()
            assert alloc_after == alloc_before, "CUDA graph replay performed GPU allocations"
            check_against_exact(live)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("heads", [48, 96])
def test_kimi_kda_core_live_rows_gpu_bitwise_and_graph(heads: int):
    """GPU oracle: compile_kimi_kda_core_aot(live_rows=True) bitwise exactness, pad-sentinel safety, and graph replay."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd._kda_contract import KDAGeometry
    from b12x.integration.cuteafd.kimi_split import compile_kimi_kda_core_aot

    dev = torch.device("cuda")
    bucket_rows = 64
    g = KDAGeometry(hidden=7168, kda_heads=heads)
    h, d = g.hidden, g.kda_width
    aux = 128 + heads
    gen = torch.Generator(device=dev).manual_seed(5100 + heads)

    prog_exact = compile_kimi_kda_core_aot(g, max_rows=bucket_rows, decode=True, live_rows=False)
    prog_live = compile_kimi_kda_core_aot(g, max_rows=bucket_rows, decode=True, live_rows=True)

    x_clean = (torch.randn((bucket_rows, h), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    q_clean = (torch.randn((bucket_rows, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    k_clean = (torch.randn((bucket_rows, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    v_clean = (torch.randn((bucket_rows, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    gate_clean = (torch.randn((bucket_rows, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    w_fab = (torch.randn((aux, h), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    w_f = (torch.randn((1, d, 128), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    conv_w = torch.randn((3 * d, 4), dtype=torch.float32, device=dev, generator=gen) * 0.05
    a_log = torch.randn((heads,), dtype=torch.float32, device=dev, generator=gen) * 0.05
    dt_bias = torch.randn((d,), dtype=torch.float32, device=dev, generator=gen) * 0.05
    o_norm = torch.randn((128,), dtype=torch.float32, device=dev, generator=gen) * 0.5 + 1.0

    num_slots = 4
    state0 = torch.randn((num_slots, heads, 128, 128), dtype=torch.float32, device=dev, generator=gen) * 0.025
    conv0 = (torch.randn((num_slots, 3, 3 * d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)

    beta_off, proj_off, replay_bytes = kda_replay_layout(heads, 3 * d, bucket_rows)
    replay_len_f32 = replay_bytes // 4

    x_in = x_clean.clone()
    q_in = q_clean.clone()
    k_in = k_clean.clone()
    v_in = v_clean.clone()
    gate_in = gate_clean.clone()
    slots_in = torch.empty((bucket_rows,), dtype=torch.int32, device=dev)
    first_in = torch.empty((bucket_rows,), dtype=torch.int32, device=dev)
    slots_ref = torch.empty_like(slots_in)
    first_ref = torch.empty_like(first_in)

    state_live = state0.clone()
    conv_live = conv0.clone()
    state_ref = state0.clone()
    conv_ref = conv0.clone()
    out_live = torch.empty((bucket_rows, d), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(out_live)
    replay_live = torch.empty((replay_len_f32,), dtype=torch.float32, device=dev)
    replay_ref = torch.empty_like(replay_live)
    scratch_live = torch.empty((prog_live.scratch_bytes(bucket_rows)["scratch"],), dtype=torch.uint8, device=dev)
    scratch_ref = torch.empty((prog_exact.scratch_bytes(bucket_rows)["scratch"],), dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def make_live_slots(live: int) -> tuple[torch.Tensor, torch.Tensor]:
        sl = torch.zeros((live,), dtype=torch.int32, device=dev)
        sf = torch.zeros((live,), dtype=torch.int32, device=dev)
        if live >= 8:
            mid = live // 2
            sl[2:mid] = 2
            sf[2:mid] = 2
            sl[mid:] = 1
            sf[mid:] = mid
            # Exercise pad-sentinel slot=-1 inside live rows as well.
            sl[-1] = -1
            sf[-1] = live - 1
        elif live >= 2:
            mid = live // 2
            sl[mid:] = 1
            sf[mid:] = mid
            sl[-1] = -1
            sf[-1] = live - 1
        return sl, sf

    def prepare(live: int):
        x_in.copy_(x_clean)
        q_in.copy_(q_clean)
        k_in.copy_(k_clean)
        v_in.copy_(v_clean)
        gate_in.copy_(gate_clean)
        if live > 0:
            sl, sf = make_live_slots(live)
            slots_in[:live].copy_(sl)
            first_in[:live].copy_(sf)
            slots_ref[:live].copy_(sl)
            first_ref[:live].copy_(sf)
        if live < bucket_rows:
            # Poison inputs AND out-of-bounds slots/seq_first in tail rows [live:64].
            x_in[live:].fill_(float("nan"))
            q_in[live:].fill_(float("nan"))
            k_in[live:].fill_(float("nan"))
            v_in[live:].fill_(float("nan"))
            gate_in[live:].fill_(float("nan"))
            slots_in[live:].fill_(999999)
            first_in[live:].fill_(-999)
        state_live.copy_(state0)
        conv_live.copy_(conv0)
        out_live.fill_(float("nan"))
        # 0x7FC1 repeated is a quiet NaN in both FP32 (0x7FC17FC1) and BF16 (0x7FC1).
        replay_live.view(torch.uint16).fill_(0x7FC1)
        scratch_live.fill_(0xCD)

    def replay_slices(buf: torch.Tensor):
        raw = buf.view(torch.uint8)
        kdv = raw[:beta_off].view(torch.float32).view(bucket_rows, heads, 3, 128)
        beta = raw[beta_off:proj_off].view(torch.float32).view(bucket_rows, heads)
        proj = raw[proj_off:replay_bytes].view(torch.bfloat16).view(bucket_rows, 3 * d)
        return kdv, beta, proj

    def check_against_exact(live: int, spec: int):
        if live == 0:
            assert torch.isnan(out_live).all()
            assert torch.equal(state_live.view(torch.uint8), state0.view(torch.uint8))
            assert torch.equal(conv_live.view(torch.uint8), conv0.view(torch.uint8))
            assert (replay_live.view(torch.uint16) == 0x7FC1).all()
            return

        state_ref.copy_(state0)
        conv_ref.copy_(conv0)
        out_ref.fill_(float("nan"))
        replay_ref.view(torch.uint16).fill_(0x7FC1)
        scratch_ref.fill_(0xCD)
        prog_exact.launch(
            x_clean, q_clean, k_clean, v_clean, gate_clean, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
            conv_ref, state_ref, slots_ref, first_ref, out_ref, replay_ref, scratch_ref,
            scalars=(live, spec),
        )
        torch.cuda.synchronize()
        assert torch.equal(out_live[:live].view(torch.uint16), out_ref[:live].view(torch.uint16))
        assert torch.isfinite(out_live[:live]).all() and torch.count_nonzero(out_live[:live]) > 0
        assert torch.equal(state_live.view(torch.uint8), state_ref.view(torch.uint8))
        assert torch.equal(conv_live.view(torch.uint8), conv_ref.view(torch.uint8))
        if live < bucket_rows:
            assert torch.isnan(out_live[live:]).all()
        if spec == 0:
            assert (replay_live.view(torch.uint16) == 0x7FC1).all()
        else:
            assert torch.equal(state_live.view(torch.uint8), state0.view(torch.uint8))
            assert torch.equal(conv_live.view(torch.uint8), conv0.view(torch.uint8))
            kdv_l, beta_l, proj_l = replay_slices(replay_live)
            kdv_r, beta_r, proj_r = replay_slices(replay_ref)
            assert torch.equal(kdv_l[:live].view(torch.uint32), kdv_r[:live].view(torch.uint32))
            assert torch.equal(beta_l[:live].view(torch.uint32), beta_r[:live].view(torch.uint32))
            assert torch.equal(proj_l[:live].view(torch.uint16), proj_r[:live].view(torch.uint16))
            if live < bucket_rows:
                assert (kdv_l[live:].view(torch.uint16) == 0x7FC1).all()
                assert (beta_l[live:].view(torch.uint16) == 0x7FC1).all()
                assert (proj_l[live:].view(torch.uint16) == 0x7FC1).all()

    for spec in (0, 1):
        # 1. Eager sweep across all M in LIVE_SWEEP.
        for live in LIVE_SWEEP:
            prepare(live)
            d_live.fill_(live)
            prog_live.launch(
                x_in, q_in, k_in, v_in, gate_in, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
                conv_live, state_live, slots_in, first_in, out_live, replay_live, scratch_live, d_live,
                scalars=(bucket_rows, spec),
            )
            torch.cuda.synchronize()
            check_against_exact(live, spec)

        # 2. Clamping (live > bucket_rows and negative i32) + NULL live_rows_ptr fallback.
        prepare(bucket_rows)
        d_live.fill_(bucket_rows + 29)
        prog_live.launch(
            x_in, q_in, k_in, v_in, gate_in, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
            conv_live, state_live, slots_in, first_in, out_live, replay_live, scratch_live, d_live,
            scalars=(bucket_rows, spec),
        )
        torch.cuda.synchronize()
        check_against_exact(bucket_rows, spec)

        prepare(0)
        d_live.fill_(0xFFFFFFFF)
        prog_live.launch(
            x_in, q_in, k_in, v_in, gate_in, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
            conv_live, state_live, slots_in, first_in, out_live, replay_live, scratch_live, d_live,
            scalars=(bucket_rows, spec),
        )
        torch.cuda.synchronize()
        check_against_exact(0, spec)

        prepare(bucket_rows)
        _launch_with_null_live(
            prog_live,
            x_in, q_in, k_in, v_in, gate_in, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
            conv_live, state_live, slots_in, first_in, out_live, replay_live, scratch_live, None,
            scalars=(bucket_rows, spec),
        )
        torch.cuda.synchronize()
        check_against_exact(bucket_rows, spec)

        # 3. Frozen CUDA graph capture & replay mutating *d_live_rows in-place (0 recompiles, 0 replay allocs).
        prepare(bucket_rows)
        d_live.fill_(bucket_rows)
        with kernel_resolution_guard(f"kimi_kda_core_live_h{heads}_spec{spec}"):
            prog_live.launch(
                x_in, q_in, k_in, v_in, gate_in, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
                conv_live, state_live, slots_in, first_in, out_live, replay_live, scratch_live, d_live,
                scalars=(bucket_rows, spec),
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                prog_live.launch(
                    x_in, q_in, k_in, v_in, gate_in, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
                    conv_live, state_live, slots_in, first_in, out_live, replay_live, scratch_live, d_live,
                    scalars=(bucket_rows, spec),
                )
            torch.cuda.synchronize()
            for live in GRAPH_MUTATION_SEQ:
                prepare(live)
                d_live.fill_(live)
                alloc_before = _gpu_alloc_count()
                graph.replay()
                alloc_after = _gpu_alloc_count()
                torch.cuda.synchronize()
                assert alloc_after == alloc_before, "CUDA graph replay performed GPU allocations"
                check_against_exact(live, spec)
