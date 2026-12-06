"""CPU offline AOT/SASS + SM12x GPU oracle & sanitizer regression tests for #372.

Verifies the fix for the CuTe DSL 4.8.1 ``cute.make_layout(1)`` missing
``stride=1`` broadcast bug in ``b12x/integration/cuteafd/ergo_exl3_rank.py``
(both ``_Rank.__call__`` and ``_RouteRows.kernel``), covering:

1. Pure-CPU SM120/SM121 AOT export, header ABI validation, ``cuobjdump``
   resource-usage and SASS verification (confirming ``o11`` explicit stride-1
   layouts, ``SR_TID.X`` element indexing across all threads, ``LOCAL=0``,
   ``STACK=0`` on gather/scatter/transforms/reduce/addresses, and fail-closed
   ``live_rows=True`` rejection on host-grouped Spark-worker programs).
2. SM12x GPU exact bitwise oracle for ``ergo_exl3_gather`` and
   ``ergo_exl3_scatter`` with distinct non-zero per-element inputs, mixed valid
   and invalid slots, CTA-limit invariance, inactive-row/slot sentinel
   preservation, and 1.0 GiB tail 64-bit addressing at ``max_rows=4096``.
3. SM12x GPU independent PyTorch + ``Reference("mul1")`` oracle for
   ``ergo_exl3_rank`` across TP8 (``width=512``, single down-split) and TP2
   (``width=2048``, multi-split up & down), checking every intermediate buffer
   (``up_rotated``, ``up_scales``, ``up_accum``, ``activation``,
   ``down_rotated``, ``down_scales``, ``down_accum``, ``output``), row-count &
   CTA-limit bitwise invariance, tail sentinel preservation, AND bitwise parity
   between the host-grouped Spark-worker pipeline
   (``ergo_exl3_gather -> ergo_exl3_rank -> ergo_exl3_scatter``) and
   device-grouped ``ergo_exl3_grouped`` (both ``live_rows=False`` and
   ``live_rows=True`` across ``live in {0, 1, 7, 16, bucket}``).
4. Frozen CUDA graph replay (under ``kernel_resolution_guard``) with zero
   recompiles and zero replay GPU allocations for both the host-grouped
   ``ergo_exl3_{gather,rank,scatter}`` pipeline and device-grouped
   ``ergo_exl3_grouped(live_rows=True)``.
5. Focused ``compute-sanitizer`` sweep (``memcheck``, ``synccheck``,
   ``racecheck``).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]


def _run_cpu_py(code: str, tmp_path: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _gpu_alloc_count() -> int:
    import torch

    stats = torch.cuda.memory_stats()
    return int(stats.get("allocation.all.allocated", 0))


def _assert_bits_equal(a, b, msg: str = ""):
    import torch

    if a.dtype == torch.bfloat16:
        assert torch.equal(a.view(torch.uint16), b.view(torch.uint16)), msg
    elif a.dtype == torch.float16:
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), msg
    elif a.dtype == torch.float32:
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), msg
    else:
        assert torch.equal(a, b), msg


def _hadamard128(x):
    """Exact natural-order F32 H128 butterfly matching ``_w4a8_had128_quad``."""
    y = x.float().clone().reshape(*x.shape[:-1], -1, 128)
    for width in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(*y.shape[:-1], -1, 2, width)
        a, b = z[..., 0, :].clone(), z[..., 1, :].clone()
        z[..., 0, :], z[..., 1, :] = a + b, a - b
    return (y * np.float32(0.088388347648)).reshape_as(x)


def _decode_mul1_k4_unit_torch(raw_bytes: bytes, projection: str, hidden: int, device) -> "torch.Tensor":
    """Independent Torch implementation of ``Reference('mul1').decode_unit`` for fast multi-unit decoding."""
    import torch

    words_np = np.frombuffer(raw_bytes, dtype="<u4").reshape(-1, 32)
    words = torch.from_numpy(words_np.astype(np.int64)).to(device)
    shifts_32 = torch.arange(31, -1, -1, dtype=torch.int64, device=device)
    bits_stream = ((words.unsqueeze(-1) >> shifts_32) & 1).reshape(words.shape[0], 1024)
    ends = torch.arange(1, 257, dtype=torch.int64, device=device) * 4 - 1
    states = torch.zeros((words.shape[0], 256), dtype=torch.int64, device=device)
    for shift in range(16):
        idx = (ends - shift) % 1024
        states |= bits_stream[:, idx] << shift
    raw = (states * 0x83DCD12D) & 0xFFFFFFFF
    summed = (
        (raw & 0xFF)
        + ((raw >> 8) & 0xFF)
        + ((raw >> 16) & 0xFF)
        + ((raw >> 24) & 0xFF)
    )
    accum_u16 = (summed + 0x6400).to(torch.uint16)
    accum = accum_u16.view(torch.float16).double()
    inv_u16 = torch.tensor([0x1EEE], dtype=torch.uint16, device=device).view(torch.float16).double()
    bias_u16 = torch.tensor([0xC931], dtype=torch.uint16, device=device).view(torch.float16).double()
    values = (accum * inv_u16 + bias_u16).half().float()

    # Exact public EXL3 16x16 tensor-core permutation matching Reference.decode_tiles.
    perm_rows = []
    perm_cols = []
    for lane in range(32):
        r, c = 2 * (lane % 4), lane // 4
        for pr, pc in ((r, c), (r + 1, c), (r + 8, c), (r + 9, c),
                       (r, c + 8), (r + 1, c + 8), (r + 8, c + 8), (r + 9, c + 8)):
            perm_rows.append(pr)
            perm_cols.append(pc)
    tiles = torch.empty((words.shape[0], 16, 16), dtype=torch.float32, device=device)
    tiles[:, perm_rows, perm_cols] = values
    if projection in ("gate", "up"):
        return tiles.reshape(hidden // 16, 8, 16, 16).permute(0, 2, 1, 3).reshape(hidden, 128).contiguous()
    if projection == "down":
        return tiles.reshape(hidden // 128, 8, 8, 16, 16).permute(1, 3, 0, 2, 4).reshape(128, hidden).contiguous()
    raise ValueError(projection)


def _decode_mul1_k4_payload(payload_cpu: np.ndarray, width: int, projection: str, device) -> "torch.Tensor":
    """Decode all H128 units of an EXL3 K4 MUL1 payload and cross-verify unit 0 against ``Reference('mul1')``."""
    import torch
    from tests._reference.native_trellis import Reference

    hidden = 8192
    units = width // 128
    unit_bytes = hidden * 128 * 4 // 8
    raw = memoryview(payload_cpu).cast("B")
    assert len(raw) == units * unit_bytes

    decoded = [
        _decode_mul1_k4_unit_torch(raw[u * unit_bytes : (u + 1) * unit_bytes].tobytes(), projection, hidden, device)
        for u in range(units)
    ]
    # Non-vacuously anchor the fast Torch decoder to the independent NumPy Reference on unit 0.
    ref_u0 = torch.from_numpy(Reference("mul1").decode_unit(raw[:unit_bytes].tobytes(), 4, projection, hidden)).to(device)
    assert torch.equal(decoded[0].view(torch.int32), ref_u0.view(torch.int32)), (
        f"Torch MUL1 decoder mismatch vs Reference('mul1') on {projection} unit 0"
    )
    axis = 1 if projection in ("gate", "up") else 0
    return torch.cat(decoded, dim=axis).contiguous()


def _make_distinct_matrix(rows: int, cols: int, dtype, *, seed: int, device) -> "torch.Tensor":
    """Build a matrix where every (row, col) is finite, non-zero, and distinct across rows & columns."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.25
    # Add row/col ramps and push values away from zero so no entry is constant or zero.
    row_ramp = torch.linspace(0.35, 1.85, rows, dtype=torch.float32).unsqueeze(1)
    col_ramp = torch.linspace(-0.65, 0.95, cols, dtype=torch.float32).unsqueeze(0)
    vals = base + row_ramp * (0.4 + 0.3 * col_ramp)
    vals = torch.where(vals.abs() < 0.05, torch.where(vals >= 0, 0.125, -0.125), vals)
    out = vals.to(dtype).to(device)
    # Sanity check: row 0 != row 1 and col 0 != col 1 (guard against degenerate fixture).
    if rows > 1:
        assert not torch.equal(out[0], out[1])
    if cols > 1:
        assert not torch.equal(out[:, 0], out[:, 1])
    assert (out != 0).all()
    return out


def _make_rank_scratch(prog, max_rows: int, width: int, device) -> dict[str, "torch.Tensor"]:
    """Allocate all scratch operands of ``ergo_exl3_rank`` matching its ABI shapes."""
    import torch

    h = 8192
    stride = max(8 * width, ((width + 1023) // 1024) * h)
    scratch = {
        "up_rotated": torch.empty((max_rows, h), dtype=torch.float16, device=device),
        "down_rotated": torch.empty((max_rows, width), dtype=torch.float16, device=device),
        "rotation_table": torch.empty((2,), dtype=torch.int64, device=device),
        "up_scales": torch.empty((h // 128,), dtype=torch.float16, device=device),
        "down_scales": torch.empty((width // 128,), dtype=torch.float16, device=device),
        "partial": torch.empty((max_rows, stride), dtype=torch.float32, device=device),
        "up_accum": torch.empty((max_rows, width), dtype=torch.float32, device=device),
        "activation": torch.empty((max_rows, width), dtype=torch.bfloat16, device=device),
        "down_accum": torch.empty((max_rows, h), dtype=torch.float32, device=device),
    }
    expected_bytes = prog.scratch_bytes(max_rows)
    for name, tensor in scratch.items():
        assert tensor.numel() * tensor.element_size() == expected_bytes[name], (name, expected_bytes[name])
    return scratch


def _poison_rank_scratch(scratch: dict[str, "torch.Tensor"]) -> None:
    for name, t in scratch.items():
        if t.is_floating_point():
            t.fill_(float("nan"))
        else:
            t.fill_(-1)


# ---------------------------------------------------------------------------
# 1. Pure-CPU SM120 / SM121 AOT export, resource usage & SASS audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_ergo_exl3_rank_stride_aot_and_sass(tmp_path: Path, arch: str):
    """Verify SM120/SM121 AOT exports emit strided o11 layouts & SR_TID.X indexing with LOCAL=0."""
    code = rf"""
import struct
import subprocess
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import ergo_exl3_rank as ex

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = b"\x7fELF"
    elf64_le = b"\x7fELF\x02\x01"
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

def audit_cubins(obj_path: Path, scratch_dir: Path):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no cubins in {{obj_path}}"
    funcs = []
    sass_by_fn = {{}}
    for ci, cubin in enumerate(cubins):
        cp = scratch_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        cp.write_bytes(cubin)
        res_out = subprocess.check_output(["cuobjdump", "-res-usage", str(cp)], text=True)
        cur_fn = None
        for line in res_out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                funcs.append((
                    cur_fn,
                    int(vals["REG"]),
                    int(vals.get("STACK", "0")),
                    int(vals.get("SHARED", "0")),
                    int(vals.get("LOCAL", "0")),
                ))
                cur_fn = None
        sass_out = subprocess.check_output(["cuobjdump", "-sass", str(cp)], text=True)
        for chunk in sass_out.split("Function : ")[1:]:
            fn_name = chunk.splitlines()[0].strip()
            sass_by_fn[fn_name] = chunk
    return funcs, sass_by_fn

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)

with exportable_compilation():
    # 1. Gather & scatter: must use SR_TID.X, STACK=0, LOCAL=0.
    for name, ingress in (("ergo_exl3_gather", True), ("ergo_exl3_scatter", False)):
        prog = ex.compile_ergo_exl3_route_rows_aot(ingress=ingress, max_rows=2048)
        prog.export_to_c(str(out_dir), name, name)
        validate_exported_header(prog, out_dir / f"{{name}}.h", name)
        funcs, sass_by_fn = audit_cubins(out_dir / f"{{name}}.o", out_dir)
        assert len(funcs) == 1, (name, funcs)
        fn, reg, stack, shared, local = funcs[0]
        assert stack == 0 and local == 0, (arch, name, funcs[0])
        assert reg <= 32, (arch, name, reg)
        assert "SR_TID.X" in sass_by_fn[fn], (
            f"{{arch}} {{name}} missing SR_TID.X in SASS (broadcast stride=0 regression!)"
        )
        assert "IMAD.WIDE" in sass_by_fn[fn], f"{{arch}} {{name}} missing 64-bit strided indexing"

    # 2. Rank (TP8 width=512 and TP2 width=2048): must emit o11 (stride=1), never o10 (broadcast)!
    for w in (512, 2048):
        name = f"ergo_exl3_rank_{{w}}"
        prog = ex.compile_ergo_exl3_rank_aot(width=w, max_rows=2048)
        prog.export_to_c(str(out_dir), name, name)
        validate_exported_header(prog, out_dir / f"{{name}}.h", name)
        funcs, sass_by_fn = audit_cubins(out_dir / f"{{name}}.o", out_dir)
        assert len(funcs) == 9, (name, len(funcs))
        reduce_seen = 0
        multiply_seen = 0
        for fn, reg, stack, shared, local in funcs:
            assert local == 0, (arch, name, fn, local)
            assert "o10" not in fn, f"{{arch}} {{name}} {{fn}} has stride-0 broadcast layout o10!"
            if "kernel_cutlass_reduce_" in fn:
                reduce_seen += 1
                assert "o11" in fn, (arch, name, fn)
                assert stack == 0 and reg <= 32, (arch, name, fn, reg, stack)
                assert "SR_TID.X" in sass_by_fn[fn], (
                    f"{{arch}} {{name}} {{fn}} missing SR_TID.X in reduce SASS!"
                )
            elif "kernel_cutlass_multiply_" in fn:
                multiply_seen += 1
                assert "o11" in fn, (arch, name, fn)
                assert reg <= 128 and stack <= 24, (arch, name, fn, reg, stack)
                stg_count = sum(1 for ln in sass_by_fn[fn].splitlines() if "STG.E" in ln)
                assert stg_count >= 16, (
                    f"{{arch}} {{name}} {{fn}} only emitted {{stg_count}} STG.E stores (expected >=16 strided writes)"
                )
            else:
                assert stack == 0 and reg <= 32, (arch, name, fn, reg, stack)
        assert reduce_seen == 2 and multiply_seen == 2, (name, reduce_seen, multiply_seen)

# 3. Fail-closed contract on live_rows=True / non-bool live_rows.
for bad in (True, 1, 0, "true", None):
    for fn in (
        lambda b=bad: ex.compile_ergo_exl3_rank_aot(width=512, max_rows=2048, live_rows=b),
        lambda b=bad: ex.compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=2048, live_rows=b),
        lambda b=bad: ex.compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=2048, live_rows=b),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"did not fail closed on live_rows={{bad!r}}")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


# ---------------------------------------------------------------------------
# 2. SM12x GPU oracle: ergo_exl3_gather and ergo_exl3_scatter
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ergo_exl3_gather_and_scatter_gpu_oracle():
    """Bitwise PyTorch oracle for ergo_exl3_gather & ergo_exl3_scatter + 1.0 GiB tail 64-bit indexing."""
    import torch
    from b12x.integration.cuteafd.ergo_exl3_rank import (
        HIDDEN,
        TOPK,
        compile_ergo_exl3_route_rows_aot,
    )

    dev = torch.device("cuda")
    cap = 64
    cta_full = torch.cuda.get_device_properties(dev).multi_processor_count * 4
    gather = compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=cap)
    scatter = compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=cap)

    src_bf16 = _make_distinct_matrix(cap, HIDDEN, torch.bfloat16, seed=37201, device=dev)
    src_f32 = _make_distinct_matrix(cap, HIDDEN, torch.float32, seed=37202, device=dev)

    # Distinct non-zero sentinel values (never zero) to catch missed or stray writes.
    gather_sentinel = torch.full((cap, HIDDEN), -7.25, dtype=torch.bfloat16, device=dev)
    scatter_sentinel = torch.full((cap, TOPK, HIDDEN), -13.375, dtype=torch.float32, device=dev)

    # Permuted slots mixing valid (diverse rows & topk lanes) and invalid (<0, >= region_rows*TOPK).
    rng = np.random.default_rng(37203)
    for region_rows in (16, 33, 64):
        valid_pool = rng.permutation(region_rows * TOPK)
        for rows in (0, 1, 7, 16, 33, 64):
            if rows > region_rows:
                continue
            slots_host = np.empty((cap,), dtype=np.int32)
            slots_host.fill(999_999)  # poison inactive tail slots
            if rows > 0:
                chosen = valid_pool[:rows].astype(np.int32).copy()
                # Inject invalid slots when rows >= 4 to prove invalid slots never write.
                if rows >= 4:
                    chosen[1] = -1
                    chosen[rows - 2] = region_rows * TOPK
                if rows >= 10:
                    chosen[5] = -17
                    chosen[rows - 1] = region_rows * TOPK + 9
                slots_host[:rows] = chosen
            slots_dev = torch.from_numpy(slots_host).to(dev)

            # Independent PyTorch oracle for gather & scatter.
            exp_gather = gather_sentinel.clone()
            exp_scatter = scatter_sentinel.clone()
            for g in range(rows):
                slot = int(slots_host[g])
                if 0 <= slot < region_rows * TOPK:
                    exp_gather[g] = src_bf16[slot // TOPK]
                    exp_scatter[slot // TOPK, slot % TOPK] = src_f32[g]

            for cta_limit in (1, 13, cta_full):
                out_g = gather_sentinel.clone()
                out_s = scatter_sentinel.clone()
                gather.launch(src_bf16, slots_dev, out_g, scalars=(rows, region_rows, cta_limit))
                scatter.launch(src_f32, slots_dev, out_s, scalars=(rows, region_rows, cta_limit))
                torch.cuda.synchronize()
                _assert_bits_equal(
                    out_g,
                    exp_gather,
                    f"ergo_exl3_gather mismatch region_rows={region_rows} rows={rows} cta_limit={cta_limit}",
                )
                _assert_bits_equal(
                    out_s,
                    exp_scatter,
                    f"ergo_exl3_scatter mismatch region_rows={region_rows} rows={rows} cta_limit={cta_limit}",
                )

    # Large-capacity / 1.0 GiB tail 64-bit indexing check (max_rows=4096, slot=4095*8+7=32767).
    big_cap = 4096
    gather_big = compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=big_cap)
    scatter_big = compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=big_cap)

    big_src_bf16 = torch.empty((big_cap, HIDDEN), dtype=torch.bfloat16, device=dev)
    tail_rows = _make_distinct_matrix(8, HIDDEN, torch.bfloat16, seed=37204, device=dev)
    big_src_bf16[big_cap - 8 :].copy_(tail_rows)
    big_src_bf16[0].fill_(3.5)  # poison row 0 so broadcast reads fail immediately

    # [4096, 8, 8192] F32 = 1.0 GiB; fill tail window + slot 0 with sentinels.
    big_scatter_out = torch.empty((big_cap, TOPK, HIDDEN), dtype=torch.float32, device=dev)
    big_scatter_out[0].fill_(-99.5)
    big_scatter_out[big_cap - 8 :].fill_(-42.25)

    big_slots = torch.tensor(
        [
            (big_cap - 1) * TOPK + 7,
            (big_cap - 1) * TOPK + 2,
            (big_cap - 2) * TOPK + 5,
            (big_cap - 5) * TOPK + 0,
            -1,
            big_cap * TOPK,
            (big_cap - 8) * TOPK + 6,
            (big_cap - 3) * TOPK + 1,
        ],
        dtype=torch.int32,
        device=dev,
    )
    n_big = big_slots.numel()
    big_gather_out = torch.full((n_big + 4, HIDDEN), -7.25, dtype=torch.bfloat16, device=dev)
    big_scatter_in = _make_distinct_matrix(n_big, HIDDEN, torch.float32, seed=37205, device=dev)

    gather_big.launch(big_src_bf16, big_slots, big_gather_out, scalars=(n_big, big_cap, cta_full))
    scatter_big.launch(big_scatter_in, big_slots, big_scatter_out, scalars=(n_big, big_cap, cta_full))
    torch.cuda.synchronize()

    # Row 0 of scatter output must remain untouched sentinel (no wrap / broadcast into element 0).
    assert (big_scatter_out[0] == -99.5).all()
    assert (big_gather_out[n_big:] == -7.25).all()

    exp_big_scatter_tail = torch.full((8, TOPK, HIDDEN), -42.25, dtype=torch.float32, device=dev)
    for g in range(n_big):
        slot = int(big_slots[g].item())
        if 0 <= slot < big_cap * TOPK:
            src_row = slot // TOPK
            _assert_bits_equal(big_gather_out[g], big_src_bf16[src_row], f"big gather row {g}")
            exp_big_scatter_tail[src_row - (big_cap - 8), slot % TOPK] = big_scatter_in[g]
        else:
            assert (big_gather_out[g] == -7.25).all(), f"invalid slot {slot} modified gather row {g}"
    _assert_bits_equal(big_scatter_out[big_cap - 8 :], exp_big_scatter_tail, "big scatter tail mismatch")


# ---------------------------------------------------------------------------
# 3. SM12x GPU oracle: ergo_exl3_rank vs independent PyTorch/Reference("mul1")
#    AND vs ergo_exl3_grouped (live_rows=False and live_rows=True)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("width", [512, 2048])
def test_ergo_exl3_rank_independent_pytorch_oracle_gpu(width: int):
    """Independent PyTorch + Reference('mul1') oracle for ergo_exl3_rank (all intermediates + row/CTA invariance)."""
    import torch
    from b12x.integration.cuteafd.ergo_exl3_rank import (
        BITS,
        HIDDEN,
        compile_ergo_exl3_rank_aot,
    )

    dev = torch.device("cuda")
    cap = 64
    cta_full = torch.cuda.get_device_properties(dev).multi_processor_count * 4
    prog = compile_ergo_exl3_rank_aot(width=width, max_rows=cap)

    rng = np.random.default_rng(37210 + width)
    payload_bytes = HIDDEN * width * BITS // 8
    up_raw = rng.integers(0, 256, payload_bytes, dtype=np.uint8)
    dn_raw = rng.integers(0, 256, payload_bytes, dtype=np.uint8)

    # Distinct non-zero per-channel scales (varying across every channel).
    up_suh = torch.tensor(rng.uniform(0.15, 0.45, HIDDEN) * rng.choice([-1.0, 1.0], HIDDEN),
                          dtype=torch.float16, device=dev)
    up_svh = torch.tensor(rng.uniform(0.15, 0.45, width) * rng.choice([-1.0, 1.0], width),
                          dtype=torch.float16, device=dev)
    dn_suh = torch.tensor(rng.uniform(0.15, 0.45, width) * rng.choice([-1.0, 1.0], width),
                          dtype=torch.float16, device=dev)
    dn_svh = torch.tensor(rng.uniform(0.15, 0.45, HIDDEN) * rng.choice([-1.0, 1.0], HIDDEN),
                          dtype=torch.float16, device=dev)

    up_trellis = torch.from_numpy(up_raw).to(dev)
    dn_trellis = torch.from_numpy(dn_raw).to(dev)
    x_full = _make_distinct_matrix(cap, HIDDEN, torch.bfloat16, seed=37220 + width, device=dev)

    # Decode packed MUL1 weights independently (anchored bit-exact to Reference('mul1')).
    w_up = _decode_mul1_k4_payload(up_raw, width, "up", dev)      # [8192, width] F32 (exact F16 values)
    w_dn = _decode_mul1_k4_payload(dn_raw, width, "down", dev)    # [width, 8192] F32 (exact F16 values)

    scratch = _make_rank_scratch(prog, cap, width, dev)
    output = torch.empty((cap, HIDDEN), dtype=torch.float32, device=dev)

    # Reference run at rows=33.
    ref_rows = 33
    _poison_rank_scratch(scratch)
    output.fill_(float("nan"))
    prog.launch(
        x_full, up_trellis, up_suh, up_svh, dn_trellis, dn_suh, dn_svh,
        scratch["up_rotated"], scratch["down_rotated"], scratch["rotation_table"],
        scratch["up_scales"], scratch["down_scales"], scratch["partial"],
        scratch["up_accum"], scratch["activation"], scratch["down_accum"],
        output,
        scalars=(ref_rows, cta_full),
    )
    torch.cuda.synchronize()

    # --- Verify EVERY stage against the independent PyTorch oracle ---
    # 0) rotation_table populated properly (addresses kernel)
    assert int(scratch["rotation_table"][0].item()) == scratch["up_rotated"].data_ptr()
    assert int(scratch["rotation_table"][1].item()) == scratch["down_rotated"].data_ptr()
    # 1) up_in & up_scales
    exp_up_rot = _hadamard128(x_full[:ref_rows].float() * up_suh.float()).half()
    _assert_bits_equal(scratch["up_rotated"][:ref_rows], exp_up_rot, f"w={width} up_rotated")
    assert torch.isnan(scratch["up_rotated"][ref_rows:]).all()
    assert torch.equal(scratch["up_scales"], torch.ones_like(scratch["up_scales"]))

    # 2) up._legacy (NativeTrellisLinear MUL1 K4 M16 + split-K reduce)
    up_acc = scratch["up_accum"][:ref_rows]
    assert torch.isfinite(up_acc).all() and float(up_acc.abs().max()) > 0.0
    assert not torch.equal(up_acc[0], up_acc[1]) and not torch.equal(up_acc[:, 0], up_acc[:, 1])
    exp_up_acc = exp_up_rot.double() @ w_up.double()
    up_rel = float(torch.linalg.vector_norm(up_acc.double() - exp_up_acc) / torch.linalg.vector_norm(exp_up_acc))
    assert up_rel < 5e-4, f"w={width} up_accum rel_l2={up_rel:.6e} (broadcast/indexing bug!)"
    assert torch.isnan(scratch["up_accum"][ref_rows:]).all()

    # 3) up_out (H128 + svh + BF16 ReLU^2)
    up_lin = (_hadamard128(up_acc) * up_svh.float()).bfloat16().float()
    exp_act = (up_lin.clamp_min(0.0) ** 2).bfloat16()
    _assert_bits_equal(scratch["activation"][:ref_rows], exp_act, f"w={width} activation")
    assert torch.isnan(scratch["activation"][ref_rows:].float()).all()

    # 4) down_in & down_scales
    exp_dn_rot = _hadamard128(exp_act.float() * dn_suh.float()).half()
    _assert_bits_equal(scratch["down_rotated"][:ref_rows], exp_dn_rot, f"w={width} down_rotated")
    assert torch.isnan(scratch["down_rotated"][ref_rows:]).all()
    assert torch.equal(scratch["down_scales"], torch.ones_like(scratch["down_scales"]))

    # 5) down._legacy (NativeTrellisLinear MUL1 K4 M16 + split-K reduce)
    dn_acc = scratch["down_accum"][:ref_rows]
    assert torch.isfinite(dn_acc).all() and float(dn_acc.abs().max()) > 0.0
    assert not torch.equal(dn_acc[0], dn_acc[1]) and not torch.equal(dn_acc[:, 0], dn_acc[:, 1])
    exp_dn_acc = exp_dn_rot.double() @ w_dn.double()
    dn_rel = float(torch.linalg.vector_norm(dn_acc.double() - exp_dn_acc) / torch.linalg.vector_norm(exp_dn_acc))
    assert dn_rel < 5e-4, f"w={width} down_accum rel_l2={dn_rel:.6e}"
    assert torch.isnan(scratch["down_accum"][ref_rows:]).all()

    # 6) down_out (H128 + svh -> F32 output) & full end-to-end oracle from x_full alone
    out_33 = output[:ref_rows].clone()
    exp_out_from_acc = _hadamard128(dn_acc) * dn_svh.float()
    _assert_bits_equal(out_33, exp_out_from_acc, f"w={width} down_out")
    assert torch.isnan(output[ref_rows:]).all()

    # Full end-to-end independent PyTorch oracle (no kernel intermediates used!)
    e2e_up_lin = (_hadamard128(exp_up_acc.float()) * up_svh.float()).bfloat16().float()
    e2e_act = (e2e_up_lin.clamp_min(0.0) ** 2).bfloat16()
    e2e_dn_rot = _hadamard128(e2e_act.float() * dn_suh.float()).half()
    e2e_dn_acc = (e2e_dn_rot.double() @ w_dn.double()).float()
    e2e_out = _hadamard128(e2e_dn_acc) * dn_svh.float()
    e2e_cos = float(torch.nn.functional.cosine_similarity(out_33.flatten(), e2e_out.flatten(), dim=0))
    e2e_rel = float(torch.linalg.vector_norm(out_33.double() - e2e_out.double()) / torch.linalg.vector_norm(e2e_out.double()))
    assert e2e_cos > 0.99999 and e2e_rel < 5e-3, f"w={width} e2e cos={e2e_cos:.8f} rel_l2={e2e_rel:.6e}"
    assert not torch.equal(out_33[0], out_33[1]) and not torch.equal(out_33[:, 0], out_33[:, 1])

    # --- Row-count invariance, CTA-limit invariance, and rows=0 no-op / tail isolation ---
    for rows in (0, 1, 7, 16, 33):
        for cta_limit in (1, 17, cta_full):
            _poison_rank_scratch(scratch)
            output.fill_(float("nan"))
            x_in = x_full.clone()
            if rows < cap:
                x_in[rows:].fill_(float("nan"))
            prog.launch(
                x_in, up_trellis, up_suh, up_svh, dn_trellis, dn_suh, dn_svh,
                scratch["up_rotated"], scratch["down_rotated"], scratch["rotation_table"],
                scratch["up_scales"], scratch["down_scales"], scratch["partial"],
                scratch["up_accum"], scratch["activation"], scratch["down_accum"],
                output,
                scalars=(rows, cta_limit),
            )
            torch.cuda.synchronize()
            if rows > 0:
                _assert_bits_equal(
                    output[:rows],
                    out_33[:rows],
                    f"w={width} rows={rows} cta_limit={cta_limit} not bitwise invariant",
                )
            if rows < cap:
                assert torch.isnan(output[rows:]).all(), f"w={width} rows={rows} corrupted tail"


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ergo_exl3_rank_pipeline_matches_grouped_and_live_rows_gpu():
    """Verify gather -> rank(2048) -> scatter matches ergo_exl3_grouped (non-live & live_rows) bitwise."""
    import torch
    from b12x.integration.cuteafd import ergo_exl3_grouped as eg
    from b12x.integration.cuteafd.ergo_exl3_rank import (
        BITS,
        HIDDEN,
        TOPK,
        compile_ergo_exl3_rank_aot,
        compile_ergo_exl3_route_rows_aot,
    )

    dev = torch.device("cuda")
    width = 2048
    bucket = 32
    n_experts = 4
    cta_full = torch.cuda.get_device_properties(dev).multi_processor_count * 4

    gather = compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=bucket * TOPK)
    rank = compile_ergo_exl3_rank_aot(width=width, max_rows=bucket * TOPK)
    scatter = compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=bucket * TOPK)
    grouped_ex = eg.compile_ergo_exl3_grouped_aot(width=width, max_rows=4096, live_rows=False)
    grouped_lv = eg.compile_ergo_exl3_grouped_aot(width=width, max_rows=4096, live_rows=True)

    # Build 4 distinct experts with distinct non-zero payloads and scales.
    gen = torch.Generator(device="cpu").manual_seed(37250)
    payload_bytes = HIDDEN * width * BITS // 8
    up_t = [torch.randint(0, 256, (payload_bytes,), generator=gen, dtype=torch.uint8).to(dev) for _ in range(n_experts)]
    up_suh = [((torch.randn((HIDDEN,), generator=gen) * 0.25) + 0.1).half().to(dev) for _ in range(n_experts)]
    up_svh = [((torch.randn((width,), generator=gen) * 0.25) + 0.1).half().to(dev) for _ in range(n_experts)]
    dn_t = [torch.randint(0, 256, (payload_bytes,), generator=gen, dtype=torch.uint8).to(dev) for _ in range(n_experts)]
    dn_suh = [((torch.randn((width,), generator=gen) * 0.25) + 0.1).half().to(dev) for _ in range(n_experts)]
    dn_svh = [((torch.randn((HIDDEN,), generator=gen) * 0.25) + 0.1).half().to(dev) for _ in range(n_experts)]

    addr_table = torch.empty((256, 6), dtype=torch.int64)
    for e in range(256):
        idx = e % n_experts
        addr_table[e, 0] = up_t[idx].data_ptr()
        addr_table[e, 1] = up_suh[idx].data_ptr()
        addr_table[e, 2] = up_svh[idx].data_ptr()
        addr_table[e, 3] = dn_t[idx].data_ptr()
        addr_table[e, 4] = dn_suh[idx].data_ptr()
        addr_table[e, 5] = dn_svh[idx].data_ptr()
    addr_table = addr_table.to(dev)

    x_clean = _make_distinct_matrix(bucket, HIDDEN, torch.bfloat16, seed=37251, device=dev)
    # Every token routes to all 4 distinct experts (unique expert per slot within a row, plus masked -1 slots).
    ids_host = torch.full((bucket, TOPK), -1, dtype=torch.int32)
    for r in range(bucket):
        for k in range(n_experts):
            ids_host[r, k] = (r + k) % n_experts
        # Leave k=4..7 masked (-1) on even rows, partially populated on odd rows (still distinct experts? no: <= 4 experts)
    ids_clean = ids_host.to(dev)

    # Scratch for rank pipeline & grouped kernel.
    rank_scratch = _make_rank_scratch(rank, bucket * TOPK, width, dev)
    g_in = torch.empty((bucket * TOPK, HIDDEN), dtype=torch.bfloat16, device=dev)
    g_out = torch.empty((bucket * TOPK, HIDDEN), dtype=torch.float32, device=dev)

    eg_ext = eg.scratch_extents(width, bucket)
    eg_sc = (
        torch.empty((eg_ext["meta"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_indices"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_pos"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["rotated"] // 2,), dtype=torch.float16, device=dev),
        torch.empty((eg_ext["partial"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["accum"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["activation"] // 2,), dtype=torch.bfloat16, device=dev),
    )

    for live in (0, 1, 7, 16, bucket):
        d_live = torch.tensor([live], dtype=torch.int32, device=dev)
        x_in = x_clean.clone()
        ids_in = ids_clean.clone()
        if live < bucket:
            x_in[live:].fill_(float("nan"))
            ids_in[live:].fill_(999_999)

        # 1) Run ergo_exl3_grouped (live_rows=True)
        out_lv = torch.full((bucket, TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
        grouped_lv.launch(x_in, ids_in, addr_table, *eg_sc, out_lv, d_live, scalars=(bucket, cta_full))
        torch.cuda.synchronize()

        if live > 0:
            # 2) Run ergo_exl3_grouped (live_rows=False) on exact [:live]
            out_ex = torch.full((live, TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            grouped_ex.launch(x_clean[:live], ids_clean[:live], addr_table, *eg_sc, out_ex,
                              scalars=(live, cta_full))

            # 3) Run Spark-worker host-grouped pipeline: gather -> rank -> scatter per expert
            scatter_f32 = torch.full((live, TOPK, HIDDEN), -17.5, dtype=torch.float32, device=dev)
            for e in range(n_experts):
                slots_e = [
                    r * TOPK + k
                    for r in range(live)
                    for k in range(TOPK)
                    if int(ids_host[r, k].item()) == e
                ]
                if not slots_e:
                    continue
                n_e = len(slots_e)
                slots_dev = torch.tensor(slots_e, dtype=torch.int32, device=dev)
                _poison_rank_scratch(rank_scratch)
                g_in[:n_e].fill_(float("nan"))
                g_out[:n_e].fill_(float("nan"))
                gather.launch(x_clean[:live], slots_dev, g_in, scalars=(n_e, live, cta_full))
                rank.launch(
                    g_in, up_t[e], up_suh[e], up_svh[e], dn_t[e], dn_suh[e], dn_svh[e],
                    rank_scratch["up_rotated"], rank_scratch["down_rotated"], rank_scratch["rotation_table"],
                    rank_scratch["up_scales"], rank_scratch["down_scales"], rank_scratch["partial"],
                    rank_scratch["up_accum"], rank_scratch["activation"], rank_scratch["down_accum"],
                    g_out,
                    scalars=(n_e, cta_full),
                )
                scatter.launch(g_out, slots_dev, scatter_f32, scalars=(n_e, live, cta_full))
            torch.cuda.synchronize()

            # Masked slots (-1) must remain untouched sentinel in scatter_f32 and zero in grouped.
            active_mask = ids_clean[:live] >= 0
            assert (scatter_f32[~active_mask] == -17.5).all()
            assert (out_ex[~active_mask] == 0).all()
            assert (out_lv[:live][~active_mask] == 0).all()
            scatter_active_bf16 = scatter_f32[active_mask].to(torch.bfloat16)
            assert torch.isfinite(scatter_active_bf16.float()).all()
            assert float(scatter_active_bf16.float().abs().max()) > 0.0
            _assert_bits_equal(out_lv[:live], out_ex, f"grouped live vs exact mismatch live={live}")
            _assert_bits_equal(
                scatter_active_bf16,
                out_ex[active_mask],
                f"gather->rank->scatter vs ergo_exl3_grouped mismatch live={live}",
            )
            _assert_bits_equal(
                scatter_active_bf16,
                out_lv[:live][active_mask],
                f"gather->rank->scatter vs ergo_exl3_grouped(live_rows=True) mismatch live={live}",
            )

        if live < bucket:
            assert torch.isnan(out_lv[live:].float()).all(), f"grouped live={live} touched inactive tail"


# ---------------------------------------------------------------------------
# 4. Frozen CUDA graph replay (0 recompiles, 0 replay allocations)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ergo_exl3_rank_frozen_cuda_graph_replay():
    """Frozen CUDA graph replay of gather->rank->scatter + ergo_exl3_grouped(live_rows=True)."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import ergo_exl3_grouped as eg
    from b12x.integration.cuteafd.ergo_exl3_rank import (
        BITS,
        HIDDEN,
        TOPK,
        compile_ergo_exl3_rank_aot,
        compile_ergo_exl3_route_rows_aot,
    )

    dev = torch.device("cuda")
    width = 2048
    bucket = 32
    cta_full = torch.cuda.get_device_properties(dev).multi_processor_count * 4

    # Pre-compile every program BEFORE entering kernel_resolution_guard.
    gather = compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=bucket)
    rank = compile_ergo_exl3_rank_aot(width=width, max_rows=bucket)
    scatter = compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=bucket)
    grouped_ex = eg.compile_ergo_exl3_grouped_aot(width=width, max_rows=4096, live_rows=False)
    grouped_lv = eg.compile_ergo_exl3_grouped_aot(width=width, max_rows=4096, live_rows=True)

    gen = torch.Generator(device="cpu").manual_seed(37270)
    payload_bytes = HIDDEN * width * BITS // 8
    up_t = torch.randint(0, 256, (payload_bytes,), generator=gen, dtype=torch.uint8).to(dev)
    up_suh = ((torch.randn((HIDDEN,), generator=gen) * 0.25) + 0.1).half().to(dev)
    up_svh = ((torch.randn((width,), generator=gen) * 0.25) + 0.1).half().to(dev)
    dn_t = torch.randint(0, 256, (payload_bytes,), generator=gen, dtype=torch.uint8).to(dev)
    dn_suh = ((torch.randn((width,), generator=gen) * 0.25) + 0.1).half().to(dev)
    dn_svh = ((torch.randn((HIDDEN,), generator=gen) * 0.25) + 0.1).half().to(dev)

    addr_table = torch.empty((256, 6), dtype=torch.int64)
    addr_table[:, 0] = up_t.data_ptr()
    addr_table[:, 1] = up_suh.data_ptr()
    addr_table[:, 2] = up_svh.data_ptr()
    addr_table[:, 3] = dn_t.data_ptr()
    addr_table[:, 4] = dn_suh.data_ptr()
    addr_table[:, 5] = dn_svh.data_ptr()
    addr_table = addr_table.to(dev)

    # Graph buffers for gather -> rank -> scatter (single expert covering 16 distinct slots)
    route_rows = 16
    g_src = _make_distinct_matrix(bucket, HIDDEN, torch.bfloat16, seed=37271, device=dev)
    g_slots = torch.tensor([(r * TOPK + (r % TOPK)) for r in range(route_rows)], dtype=torch.int32, device=dev)
    g_gathered = torch.empty((route_rows, HIDDEN), dtype=torch.bfloat16, device=dev)
    g_rank_out = torch.empty((route_rows, HIDDEN), dtype=torch.float32, device=dev)
    g_scattered = torch.full((bucket, TOPK, HIDDEN), -11.5, dtype=torch.float32, device=dev)
    rank_scratch = _make_rank_scratch(rank, bucket, width, dev)

    # Graph buffers for ergo_exl3_grouped(live_rows=True)
    d_live = torch.tensor([bucket], dtype=torch.int32, device=dev)
    g_ids = torch.full((bucket, TOPK), -1, dtype=torch.int32, device=dev)
    for r in range(bucket):
        g_ids[r, r % TOPK] = 0
    g_eg_out = torch.full((bucket, TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
    eg_ext = eg.scratch_extents(width, bucket)
    eg_sc = (
        torch.empty((eg_ext["meta"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_indices"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_pos"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["rotated"] // 2,), dtype=torch.float16, device=dev),
        torch.empty((eg_ext["partial"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["accum"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["activation"] // 2,), dtype=torch.bfloat16, device=dev),
    )

    def _body():
        gather.launch(g_src, g_slots, g_gathered, scalars=(route_rows, bucket, cta_full))
        rank.launch(
            g_gathered, up_t, up_suh, up_svh, dn_t, dn_suh, dn_svh,
            rank_scratch["up_rotated"], rank_scratch["down_rotated"], rank_scratch["rotation_table"],
            rank_scratch["up_scales"], rank_scratch["down_scales"], rank_scratch["partial"],
            rank_scratch["up_accum"], rank_scratch["activation"], rank_scratch["down_accum"],
            g_rank_out,
            scalars=(route_rows, cta_full),
        )
        scatter.launch(g_rank_out, g_slots, g_scattered, scalars=(route_rows, bucket, cta_full))
        grouped_lv.launch(g_src, g_ids, addr_table, *eg_sc, g_eg_out, d_live, scalars=(bucket, cta_full))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _body()
    stream.synchronize()

    with kernel_resolution_guard("ergo_exl3_rank_372_frozen_graph"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _body()
        stream.synchronize()

        for step, req_live in enumerate((1, 7, 0, 16, 32, 999, -5)):
            clamped = max(0, min(req_live, bucket))
            fresh_x = _make_distinct_matrix(bucket, HIDDEN, torch.bfloat16, seed=37280 + step, device=dev)
            g_src.copy_(fresh_x)
            g_scattered.fill_(-11.5)
            g_eg_out.fill_(float("nan"))
            _poison_rank_scratch(rank_scratch)
            d_live.fill_(req_live)
            torch.cuda.synchronize()

            alloc_before = _gpu_alloc_count()
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            alloc_after = _gpu_alloc_count()
            assert alloc_after == alloc_before, f"replay allocated GPU memory for step={step} live={req_live}"

            # Eager reference for grouped at full route_rows (for cross-checking gather->rank->scatter)
            ref_eg_16 = torch.full((route_rows, TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            grouped_ex.launch(fresh_x[:route_rows], g_ids[:route_rows], addr_table, *eg_sc, ref_eg_16,
                              scalars=(route_rows, cta_full))
            torch.cuda.synchronize()
            for r in range(route_rows):
                k = r % TOPK
                _assert_bits_equal(
                    g_scattered[r, k].to(torch.bfloat16),
                    ref_eg_16[r, k],
                    f"frozen graph gather->rank->scatter mismatch step={step} row={r}",
                )
                # Untargeted topk lane on the same row must stay at sentinel -11.5
                other_k = (k + 1) % TOPK
                assert (g_scattered[r, other_k] == -11.5).all()
            assert (g_scattered[route_rows:] == -11.5).all()

            if clamped > 0:
                ref_eg_live = torch.full((clamped, TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
                grouped_ex.launch(fresh_x[:clamped], g_ids[:clamped], addr_table, *eg_sc, ref_eg_live,
                                  scalars=(clamped, cta_full))
                torch.cuda.synchronize()
                _assert_bits_equal(g_eg_out[:clamped], ref_eg_live, f"frozen graph grouped live={req_live}")
            if clamped < bucket:
                assert torch.isnan(g_eg_out[clamped:].float()).all()


# ---------------------------------------------------------------------------
# 5. Focused compute-sanitizer sweep (memcheck, synccheck, racecheck)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ergo_exl3_rank_372_sanitizer_sweep():
    """Focused GPU sweep launching gather, scatter, rank(512/2048), and grouped(live_rows=True) for sanitizers."""
    import torch
    from b12x.integration.cuteafd import ergo_exl3_grouped as eg
    from b12x.integration.cuteafd.ergo_exl3_rank import (
        BITS,
        HIDDEN,
        TOPK,
        compile_ergo_exl3_rank_aot,
        compile_ergo_exl3_route_rows_aot,
    )

    dev = torch.device("cuda")
    cap = 32
    cta_full = torch.cuda.get_device_properties(dev).multi_processor_count * 4

    gather = compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=cap)
    scatter = compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=cap)
    rank_512 = compile_ergo_exl3_rank_aot(width=512, max_rows=cap)
    rank_2048 = compile_ergo_exl3_rank_aot(width=2048, max_rows=cap)
    grouped_lv = eg.compile_ergo_exl3_grouped_aot(width=2048, max_rows=4096, live_rows=True)

    x_bf16 = _make_distinct_matrix(cap, HIDDEN, torch.bfloat16, seed=37290, device=dev)
    src_f32 = _make_distinct_matrix(cap, HIDDEN, torch.float32, seed=37291, device=dev)
    slots = torch.tensor([0, -1, 15, 31, cap * TOPK, 42, 7, 19, 63, 128, 255, 11, 23, 35, 47, 59, 71],
                         dtype=torch.int32, device=dev)
    out_g = torch.empty((cap, HIDDEN), dtype=torch.bfloat16, device=dev)
    out_s = torch.empty((cap, TOPK, HIDDEN), dtype=torch.float32, device=dev)

    for rows in (0, 1, 7, 17):
        for cta in (1, cta_full):
            gather.launch(x_bf16, slots, out_g, scalars=(rows, cap, cta))
            scatter.launch(src_f32, slots, out_s, scalars=(rows, cap, cta))

    gen = torch.Generator(device="cpu").manual_seed(37292)
    for w, prog in ((512, rank_512), (2048, rank_2048)):
        pb = HIDDEN * w * BITS // 8
        up_t = torch.randint(0, 256, (pb,), generator=gen, dtype=torch.uint8).to(dev)
        dn_t = torch.randint(0, 256, (pb,), generator=gen, dtype=torch.uint8).to(dev)
        up_suh = (torch.randn((HIDDEN,), generator=gen) * 0.25).half().to(dev)
        up_svh = (torch.randn((w,), generator=gen) * 0.25).half().to(dev)
        dn_suh = (torch.randn((w,), generator=gen) * 0.25).half().to(dev)
        dn_svh = (torch.randn((HIDDEN,), generator=gen) * 0.25).half().to(dev)
        sc = _make_rank_scratch(prog, cap, w, dev)
        out_r = torch.empty((cap, HIDDEN), dtype=torch.float32, device=dev)
        for rows in (0, 1, 7, 17):
            prog.launch(
                x_bf16, up_t, up_suh, up_svh, dn_t, dn_suh, dn_svh,
                sc["up_rotated"], sc["down_rotated"], sc["rotation_table"],
                sc["up_scales"], sc["down_scales"], sc["partial"],
                sc["up_accum"], sc["activation"], sc["down_accum"],
                out_r,
                scalars=(rows, cta_full),
            )
        if w == 2048:
            addr_table = torch.empty((256, 6), dtype=torch.int64)
            addr_table[:, 0] = up_t.data_ptr()
            addr_table[:, 1] = up_suh.data_ptr()
            addr_table[:, 2] = up_svh.data_ptr()
            addr_table[:, 3] = dn_t.data_ptr()
            addr_table[:, 4] = dn_suh.data_ptr()
            addr_table[:, 5] = dn_svh.data_ptr()
            addr_table = addr_table.to(dev)
            eg_ext = eg.scratch_extents(2048, cap)
            eg_sc = (
                torch.empty((eg_ext["meta"] // 4,), dtype=torch.int32, device=dev),
                torch.empty((eg_ext["pair_indices"] // 4,), dtype=torch.int32, device=dev),
                torch.empty((eg_ext["pair_pos"] // 4,), dtype=torch.int32, device=dev),
                torch.empty((eg_ext["rotated"] // 2,), dtype=torch.float16, device=dev),
                torch.empty((eg_ext["partial"] // 4,), dtype=torch.float32, device=dev),
                torch.empty((eg_ext["accum"] // 4,), dtype=torch.float32, device=dev),
                torch.empty((eg_ext["activation"] // 2,), dtype=torch.bfloat16, device=dev),
            )
            ids = torch.randint(0, 4, (cap, TOPK), generator=gen, dtype=torch.int32).to(dev)
            ids[0, 0] = -1
            out_eg = torch.empty((cap, TOPK, HIDDEN), dtype=torch.bfloat16, device=dev)
            d_live = torch.zeros((1,), dtype=torch.int32, device=dev)
            for live in (0, 1, 7, 16):
                d_live.fill_(live)
                grouped_lv.launch(x_bf16, ids, addr_table, *eg_sc, out_eg, d_live, scalars=(cap, cta_full))

    torch.cuda.synchronize()
