"""CPU offline AOT + SM12x GPU verification for #1147 dense FITQ 2.0 INT8 decode ``live_rows=True``.

Covers:
- ``b12x.integration.cuteafd.trellis_linear``:
  - ``compile_trellis_input_a8_decode_aot(..., live_rows=True)``
  - ``compile_trellis_linear_a8_decode_prequant_aot(..., live_rows=True)`` (``counter_owner`` False & True)
  - ``compile_trellis_linear_a8_decode_stacked_aot(..., live_rows=True)`` (2-way & 4-way, ``counter_owner`` False & True)
- ``b12x.integration.cuteafd.trellis_transform``:
  - ``compile_trellis_output_stacked_aot(..., live_rows=True)`` (2-way & 4-way)
- ``b12x.integration.cuteafd.qwen4moe_split``:
  - ``compile_qwen4moe_shared_act_joined_aot(..., live_rows=True)``

Verifies:
1. Exact signature, compile-key, geometry metadata, and C header preservation for ``live_rows=False``.
2. SM120 and SM121 offline AOT export, header validation, ``STACK=0 / LOCAL=0`` zero-spill census,
   and ``counter_owner=False`` atomic-free PTX invariant across single prequant, 2-way stacked,
   and 4-way stacked live programs.
3. Bit-identical (``torch.equal``) parity vs exact-row ``live_rows=False`` across all buckets
   (8, 16, 32, 48, 64), all dense FITQ 2.0 codebooks
   (``fq2`` through ``fq6`` and ``plain8``), ``counter_owner`` False/True, stacked 2/4-way + stacked output + joined
   shared act, forced split-K ``"s"``/``"q"`` routes, boundary counts (0, -1, >bucket, NULL ptr),
   and model shapes (Qwen4, Muse-Glimmer, NemoChonk), with finite-seeded padded scratch rows and
   distinct finite output sentinels verified bit-for-bit untouched on ``out[live:]``.
4. Frozen CUDA graph replay across changing ``*live_rows_ptr`` values (chaining prequant owner/non-owner,
   stacked 2-way & 4-way, output stacked 2-way & 4-way, and joined shared_act) with distinct finite
   output sentinels, finite-seeded and 0xFF-poisoned scratch, and back-to-back arrival-counter resets.
5. CUDA VMM unmapped guard-page tests proving zero OOB reads into ``x[live..bucket]`` and zero OOB
   writes into ``output[live..bucket]`` (including 2-way & 4-way stacked GEMMs and outputs, ``live=0``,
   full bucket ``live==bucket``, and smaller buckets ``8``/``16`` alongside ``64``), paired with
   negative ``+1``-row self-tests proving unmapped-page traps on ingress read, GEMM output write,
   and stacked output write.
"""
from __future__ import annotations

import inspect
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

import torch

from tests._reference import fitq2_trellis as ref

ROOT = Path(__file__).resolve().parents[2]

DENSE_CODEBOOKS = tuple(ref.DENSE_CODE)
BUCKETS = (8, 16, 32, 48, 64)
LIVE_SWEEP = (0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64)
GRAPH_REPLAY_SEQ = (64, 1, 17, 0, 48, 3, 64, 7, 32, 1, 64)


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _require_sm12x():
    if not _sm12x_available():
        pytest.skip("requires an SM120/SM121 GPU")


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


def _make_payload(rng: np.random.Generator, codebook: str, k: int, n: int) -> torch.Tensor:
    raw, _ = ref.dense_tiles(rng, k * n // 256, codebook)
    srow = rng.uniform(0.25, 4.0, n).astype(np.float32)
    tail = np.frombuffer(srow.tobytes(), dtype=np.uint8)
    return torch.tensor(np.concatenate([np.frombuffer(raw, dtype=np.uint8), tail]), device="cuda")


def _make_input_pair(gen: torch.Generator, rows: int, k: int):
    x = torch.randn((rows, k), device="cuda", generator=gen) * torch.exp(
        torch.randn((rows, 1), device="cuda", generator=gen)
    )
    if k >= 256 and rows >= 4:
        x[3, 128:256] = 0.0  # exercise amax floor
    sign = torch.randint(0, 2, (k,), device="cuda", generator=gen) * 2 - 1
    suh = (sign * (0.5 + torch.rand(k, device="cuda", generator=gen) * 1.5)).to(torch.float16)
    return x.to(torch.bfloat16), suh


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    view_dt = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return torch.equal(a.contiguous().view(view_dt), b.contiguous().view(view_dt))


# Distinct finite non-zero bit patterns for padded-row preservation checks:
# - BF16 0xC215 == -37.25 (exact finite BF16)
# - FP32 0xC2154242 == -37.31470489501953 (odd mantissa 0x154242, distinct from GEMM / BF16 outputs)
_SENTINEL_BF16_U16 = 0xC215
_SENTINEL_F32_U32 = 0xC2154242
_SENTINEL_F32_VAL = struct.unpack("<f", struct.pack("<I", _SENTINEL_F32_U32))[0]
_SCRATCH_PART_FINITE_BYTE = 0x3F  # 0x3F3F3F3F == 0.7470588f (finite non-zero)


def _make_finite_sentinel(shape, dtype: torch.dtype, device: str = "cuda") -> torch.Tensor:
    if dtype == torch.bfloat16:
        val = torch.tensor([_SENTINEL_BF16_U16], dtype=torch.uint16).view(torch.bfloat16).item()
        t = torch.full(shape, val, dtype=torch.bfloat16, device=device)
    elif dtype == torch.float32:
        t = torch.full(shape, _SENTINEL_F32_VAL, dtype=torch.float32, device=device)
    else:
        raise ValueError(f"unsupported sentinel dtype: {dtype}")
    assert torch.isfinite(t).all()
    return t


def _assert_sentinel_preserved(out: torch.Tensor, live: int, sentinel: torch.Tensor, ctx):
    """Assert padded rows ``out[live:]`` match ``sentinel[live:]`` bit-for-bit."""
    assert torch.equal(
        out[live:].contiguous().view(torch.uint16),
        sentinel[live:].contiguous().view(torch.uint16),
    ), ctx


def _make_finite_scratch_seed(in_exact, x_seed: torch.Tensor, suh: torch.Tensor,
                              k: int, owner_n: int, limit: int) -> torch.Tensor:
    """Populate all 64 rows of ``aq``, ``asc``, and ``s`` with valid finite non-zero values from ``x_seed``
    (distinct from ``x``), fill ``part`` with finite ``0x3F3F3F3F`` (~0.747f), and poison ``cnt`` with ``0xFF``
    so any buggy GEMM writing padded rows emits finite values that corrupt the finite output sentinel and any
    ingress failing to reset arrival counters is caught immediately."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_layout

    _, _, _, part_off, cnt_off, total = a8d_scratch_layout(64, k, owner_n)
    buf = torch.full((total,), _SCRATCH_PART_FINITE_BYTE, dtype=torch.uint8, device="cuda")
    in_exact.launch(x_seed, suh, buf, scalars=(64, limit))
    torch.cuda.synchronize()
    if cnt_off > part_off:
        buf[part_off:cnt_off].fill_(_SCRATCH_PART_FINITE_BYTE)
    if total > cnt_off:
        buf[cnt_off:].fill_(0xFF)
    return buf


# ---------------------------------------------------------------------------
# 1. Pure-CPU signature, key, geometry, AOT export, and zero-spill checks
# ---------------------------------------------------------------------------


def test_a8_decode_live_signatures_keys_and_metadata(monkeypatch):
    """Exact-row (live_rows=False) signatures, compile keys, and geometry stay 100% unchanged;
    live_rows=True appends live_rows_ptr operand, ('live_rows',) key suffix, and geometry['live_rows']=True."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode
    from b12x.integration.cuteafd import qwen4moe_split as qs
    from b12x.integration.cuteafd import trellis_linear as tl
    from b12x.integration.cuteafd import trellis_transform as tt

    for cls in (
        tl._FitqA8DecodeIngressPointers,
        tl._FitqA8DecodePrequantPointers,
        tl._FitqA8DecodeStackedPointers2,
        tl._FitqA8DecodeStackedPointers4,
        tt._StackedOutput2,
        tt._StackedOutput4,
        tt._PlanarOutput2,
        tt._PlanarOutput4,
        qs._SharedActJoined,
    ):
        assert "live_rows_ptr" not in inspect.signature(cls.__call__).parameters

    for cls in (
        tl._FitqA8DecodeIngressPointersLive,
        tl._FitqA8DecodePrequantPointersLive,
        tl._FitqA8DecodeStackedPointers2Live,
        tl._FitqA8DecodeStackedPointers4Live,
        tt._StackedOutput2Live,
        tt._StackedOutput4Live,
        tt._PlanarOutput2Live,
        tt._PlanarOutput4Live,
        qs._SharedActJoinedLive,
    ):
        sig = inspect.signature(cls.__call__)
        assert "live_rows_ptr" in sig.parameters
        assert sig.parameters["live_rows_ptr"].default is inspect.Parameter.empty

    for obj, method in (
        (Fitq2A8Decode, "call_ingress"),
        (Fitq2A8Decode, "call_prequant"),
        (Fitq2A8Decode, "ingress"),
        (Fitq2A8Decode, "quantize"),
        (Fitq2A8Decode, "gemm"),
        (Fitq2A8Decode, "gemm_s"),
        (tt._StackedOutput2, "launch"),
        (tt._StackedOutput2, "kernel"),
        (qs._SharedActJoined, "body_joined"),
    ):
        fn = getattr(obj, method)
        fn = getattr(fn, "__wrapped__", fn)
        sig = inspect.signature(fn)
        assert "live_rows_ptr" in sig.parameters, f"{obj.__name__}.{method}"
        assert sig.parameters["live_rows_ptr"].default is None, f"{obj.__name__}.{method}"

    monkeypatch.setattr(tl, "compile_program", lambda *args, **kw: kw)
    monkeypatch.setattr(tt, "compile_program", lambda *args, **kw: kw)
    monkeypatch.setattr(qs, "compile_program", lambda *args, **kw: kw)

    calls = [
        ("input", lambda live: tl.compile_trellis_input_a8_decode_aot(
            input_features=2048, output_features=8192, codebook="fitq_q4k6", max_rows=64, live_rows=live)),
        ("prequant_owner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
            input_features=2048, output_features=8192, bits=6, codebook="fitq_q4k6",
            counter_owner=True, max_rows=64, live_rows=live)),
        ("prequant_nonowner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
            input_features=6656, output_features=19968, bits=4, codebook="fitq_t4",
            counter_owner=False, max_rows=64, live_rows=live)),
        ("stacked2", lambda live: tl.compile_trellis_linear_a8_decode_stacked_aot(
            input_features=2048, output_widths=(512, 512), codebook="fitq_q4k6",
            counter_owner=False, max_rows=64, live_rows=live)),
        ("stacked4", lambda live: tl.compile_trellis_linear_a8_decode_stacked_aot(
            input_features=2048, output_widths=(8192, 512, 512, 640), codebook="fitq_plain8",
            counter_owner=True, max_rows=64, live_rows=live)),
        ("output_stacked2", lambda live: tt.compile_trellis_output_stacked_aot(
            widths=(512, 512), max_rows=64, live_rows=live)),
        ("output_stacked4", lambda live: tt.compile_trellis_output_stacked_aot(
            widths=(8192, 512, 512, 640), max_rows=64, live_rows=live)),
        ("planar2", lambda live: tt.compile_trellis_output_stacked_aot(
            widths=(512, 1024), planar=True, live_rows=live)),
        ("planar4", lambda live: tt.compile_trellis_output_stacked_aot(
            widths=(4096, 256, 256, 4096), planar=True, live_rows=live)),
        ("planar4_tp2", lambda live: tt.compile_trellis_output_stacked_aot(
            widths=(2048, 128, 128, 2048), planar=True, live_rows=live)),
        ("shared_act_joined", lambda live: qs.compile_qwen4moe_shared_act_joined_aot(live_rows=live)),
    ]

    for label, builder in calls:
        exact = builder(False)
        live = builder(True)
        assert "live_rows" not in exact["geometry"], label
        assert live["geometry"].get("live_rows") is True, label
        assert {k: v for k, v in live["geometry"].items() if k != "live_rows"} == exact["geometry"], label
        assert live["key"] == exact["key"] + ("live_rows",), label
        if label.startswith("planar"):
            widths = tuple(exact["geometry"]["widths"])
            assert exact["geometry"]["planar"] is True
            assert exact["key"] == (widths, 64, "planar")
            assert [op.name for op in exact["operands"][-len(widths):]] == [
                f"output_{i}" for i in range(len(widths))]
            assert exact["key"] != tt.compile_trellis_output_stacked_aot(widths=widths)["key"]
        assert live["scalars"] == exact["scalars"], label
        assert len(live["operands"]) == len(exact["operands"]) + 1, label
        assert live["operands"][:-1] == exact["operands"], label
        tail = live["operands"][-1]
        assert (tail.name, tail.dtype, tail.shape, tail.align) == ("live_rows_ptr", torch.int32, "[1]", 4), label
        if "scratch" in exact and exact["scratch"]:
            assert live["scratch"]["scratch"](64) == exact["scratch"]["scratch"](64), label


_EXTRACT_CUBINS_SNIPPET = r"""
import struct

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
"""


@pytest.mark.parametrize("arch", ("sm120", "sm121"))
def test_a8_decode_live_aot_export_headers_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, header audit, 0 STACK / 0 LOCAL spill check, and non-owner atomic-free PTX."""
    code = rf"""
import re
import subprocess
from pathlib import Path
import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import make_ptr

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import qwen4moe_split as qs
from b12x.integration.cuteafd import trellis_linear as tl
from b12x.integration.cuteafd import trellis_transform as tt

{_EXTRACT_CUBINS_SNIPPET}

arch = {arch!r}
minor = 0 if arch == "sm120" else 1
describe_target(arch)
assert not torch.cuda.is_initialized()

def audit_res_usage(obj_path: Path, work_dir: Path):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no cubins in {{obj_path}}"
    rows = []
    for ci, cubin in enumerate(cubins):
        p = work_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        p.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(p)], text=True)
        fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((fn, int(vals["REG"]), int(vals.get("STACK", "0")),
                             int(vals.get("SHARED", "0")), int(vals.get("LOCAL", "0"))))
                fn = None
    assert rows, f"no kernel functions in {{obj_path}}"
    return rows

def wrapper_params(h_path: Path, sym: str) -> list[str]:
    m = re.search(rf"int32_t\s+cute_dsl_{{re.escape(sym)}}_wrapper\s*\(([^)]*)\)", h_path.read_text(), re.S)
    assert m is not None, f"wrapper missing in {{h_path}}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

# Representative shapes across Qwen4, Muse-Glimmer, NemoChonk, and six dense FITQ 2.0 codebooks.
cases = [
    ("input_qwen4_fq6", lambda live: tl.compile_trellis_input_a8_decode_aot(
        input_features=2048, output_features=8192, codebook="fitq_q4k6", max_rows=64, live_rows=live)),
    ("input_muse_fq4", lambda live: tl.compile_trellis_input_a8_decode_aot(
        input_features=6656, output_features=19968, codebook="fitq_t4", max_rows=64, live_rows=live)),
    ("input_nemo_plain8", lambda live: tl.compile_trellis_input_a8_decode_aot(
        input_features=5632, output_features=15360, codebook="fitq_plain8", max_rows=64, live_rows=live)),
    ("preq_qwen4_fq4_owner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=2048, output_features=8192, bits=tl.FITQ_BITS["fitq_t4"], codebook="fitq_t4",
        counter_owner=True, max_rows=64, live_rows=live)),
    ("preq_qwen4_fq4p5_nonowner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=2048, output_features=4096, bits=tl.FITQ_BITS["fitq_q3k4p5"], codebook="fitq_q3k4p5",
        counter_owner=False, max_rows=64, live_rows=live)),
    ("preq_qwen4_fq5_owner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=4096, output_features=2048, bits=tl.FITQ_BITS["fitq_q3k5"], codebook="fitq_q3k5",
        counter_owner=True, max_rows=64, live_rows=live)),
    ("preq_qwen4_fq5p5_nonowner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=4096, output_features=2048, bits=tl.FITQ_BITS["fitq_q3k5p5"], codebook="fitq_q3k5p5",
        counter_owner=False, max_rows=64, live_rows=live)),
    ("preq_muse_fq6_owner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=6656, output_features=19968, bits=tl.FITQ_BITS["fitq_q4k6"], codebook="fitq_q4k6",
        counter_owner=True, max_rows=64, live_rows=live)),
    ("preq_muse_fq6_side2", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=6656, output_features=9984, bits=tl.FITQ_BITS["fitq_q4k6"], codebook="fitq_q4k6",
        sharded_side=2, counter_owner=False, max_rows=64, live_rows=live)),
    ("preq_nemo_plain8_owner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=5632, output_features=15360, bits=tl.FITQ_BITS["fitq_plain8"], codebook="fitq_plain8",
        counter_owner=True, max_rows=64, live_rows=live)),
    ("preq_nemo_down_fq4_owner", lambda live: tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=22528, output_features=5632, bits=tl.FITQ_BITS["fitq_t4"], codebook="fitq_t4",
        counter_owner=True, max_rows=64, live_rows=live)),
    ("stacked2_qwen4_fq6_nonowner", lambda live: tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=2048, output_widths=(512, 512), codebook="fitq_q4k6",
        counter_owner=False, max_rows=64, live_rows=live)),
    ("stacked4_qwen4_fq6_owner", lambda live: tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=2048, output_widths=(8192, 512, 512, 640), codebook="fitq_q4k6",
        counter_owner=True, max_rows=64, live_rows=live)),
    ("stacked4_qwen4_plain8_owner", lambda live: tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=2048, output_widths=(8192, 512, 512, 640), codebook="fitq_plain8",
        counter_owner=True, max_rows=64, live_rows=live)),
    ("out_stacked2", lambda live: tt.compile_trellis_output_stacked_aot(
        widths=(512, 512), max_rows=64, live_rows=live)),
    ("out_stacked4", lambda live: tt.compile_trellis_output_stacked_aot(
        widths=(8192, 512, 512, 640), max_rows=64, live_rows=live)),
    ("planar2", lambda live: tt.compile_trellis_output_stacked_aot(
        widths=(512, 1024), planar=True, live_rows=live)),
    ("planar4", lambda live: tt.compile_trellis_output_stacked_aot(
        widths=(4096, 256, 256, 4096), planar=True, live_rows=live)),
    ("planar4_tp2", lambda live: tt.compile_trellis_output_stacked_aot(
        widths=(2048, 128, 128, 2048), planar=True, live_rows=live)),
    ("shared_act_joined", lambda live: qs.compile_qwen4moe_shared_act_joined_aot(live_rows=live)),
]

out_dir = Path({str(tmp_path)!r}) / f"export_{{arch}}"
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(exist_ok=True)

with exportable_compilation():
    for label, builder in cases:
        exact = builder(False)
        live = builder(True)
        e_sym, l_sym = f"cuteafd_{{label}}", f"cuteafd_{{label}}_live"
        exact.export_to_c(out_dir, label, e_sym)
        live.export_to_c(out_dir, f"{{label}}_live", l_sym)
        validate_exported_header(exact, out_dir / f"{{label}}.h", e_sym)
        validate_exported_header(live, out_dir / f"{{label}}_live.h", l_sym)

        ep = wrapper_params(out_dir / f"{{label}}.h", e_sym)
        lp = wrapper_params(out_dir / f"{{label}}_live.h", l_sym)
        assert len(lp) == len(ep) + 1, (label, ep, lp)

        # Verify 0 LOCAL everywhere, 0 STACK on every function where exact has 0 STACK (no new spills),
        # and bounded stack parity on any pre-existing register-capped exact bucket.
        res_e = audit_res_usage(out_dir / f"{{label}}.o", cubin_dir)
        res_l = audit_res_usage(out_dir / f"{{label}}_live.o", cubin_dir)
        assert len(res_e) == len(res_l), (arch, label, res_e, res_l)
        for (_, er, es, _, el), (lfn, lr, ls, _, ll) in zip(res_e, res_l):
            assert el == 0 and ll == 0, f"{{arch}} {{label}} {{lfn}} LOCAL>0: exact={{el}} live={{ll}}"
            if label.startswith("planar"):
                assert es == ls == 0, (arch, label, res_e, res_l)
            if es == 0:
                assert ls == 0, f"{{arch}} {{label}} {{lfn}} introduced spill: exact={{es}} live={{ls}}"
            else:
                assert ls <= es + 8, f"{{arch}} {{label}} {{lfn}} stack grew >8B: exact={{es}} live={{ls}}"
        print(f"CENSUS {{arch}} {{label}} funcs={{len(res_l)}} "
              f"exact(reg={{max(r[1] for r in res_e)}},stk={{max(r[2] for r in res_e)}},loc={{max(r[4] for r in res_e)}}) "
              f"live(reg={{max(r[1] for r in res_l)}},stk={{max(r[2] for r in res_l)}},loc={{max(r[4] for r in res_l)}})")

# Verify counter_owner=False live prequant & stacked (2-way and 4-way) programs emit zero atomics in PTX.
ptx_dir = out_dir / "ptx"
ptx_dir.mkdir(exist_ok=True)
dense_codebooks = tuple(tl.FITQ_BITS)
for codebook in dense_codebooks:
    bits = tl.FITQ_BITS[codebook]
    g1 = tl.geometry(2048, 8192, bits=bits, codebook=codebook, rotation_count=1, max_rows=64, input_dtype="bf16")
    g2 = tl.geometry(2048, 1024, bits=bits, codebook=codebook, rotation_count=1, max_rows=64, input_dtype="bf16")
    g4 = tl.geometry(2048, 9856, bits=bits, codebook=codebook, rotation_count=1, max_rows=64, input_dtype="bf16")
    non_owner_targets = (
        ("prequant", tl._FitqA8DecodePrequantPointersLive(g1, False), 4),
        ("stacked2", tl._FitqA8DecodeStackedPointers2Live(g2, (512, 512), False, None), 5),
        ("stacked4", tl._FitqA8DecodeStackedPointers4Live(g4, (8192, 512, 512, 640), False, None), 7),
    )
    for tag, prog_fn, n_ptrs in non_owner_targets:
        ptrs = [make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16) for _ in range(n_ptrs)]
        cute.compile(prog_fn, *ptrs, cutlass.Int32(1), cutlass.Int32(1),
                     cuda.CUstream(0), options=f"--keep-ptx --dump-dir={{ptx_dir}} --gpu-arch=sm_12{{minor}}a")
        ptx = "\n".join(f.read_text() for f in sorted(ptx_dir.glob("*.ptx")))
        for f in ptx_dir.glob("*.ptx"):
            f.unlink()
        assert ".entry" in ptx and "atom." not in ptx, f"unexpected atomic in non-owner live {{tag}} {{codebook}} {{arch}}"

print(f"OK {{arch}} {{len(cases)}} pairs")
"""
    proc = _run_cpu_py(code, tmp_path)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"OK {arch}" in proc.stdout


# ---------------------------------------------------------------------------
# 2. GPU bitwise parity across all dense codebooks, buckets, shapes, owners
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codebook", DENSE_CODEBOOKS)
@pytest.mark.parametrize("counter_owner", (False, True))
def test_a8_decode_prequant_live_all_codebooks_and_buckets(codebook: str, counter_owner: bool):
    """All dense FITQ 2.0 codebooks x counter_owner False/True x all 5 buckets x full live sweep,
    with finite-seeded padded scratch rows, distinct finite output sentinels (bit-for-bit preserved),
    NaN-scratch isolation checks, and boundary checks (0, -1, >bucket, NULL live_rows_ptr)."""
    _require_sm12x()
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl

    k, n = 2048, 8192 if counter_owner else 4096
    owner_n = 8192
    rng = np.random.default_rng(1147 + len(codebook) + int(counter_owner))
    payload = _make_payload(rng, codebook, k, n)
    gen = torch.Generator(device="cuda").manual_seed(1147)
    x, suh = _make_input_pair(gen, 64, k)
    x_seed, _ = _make_input_pair(torch.Generator(device="cuda").manual_seed(21147), 64, k)

    in_exact = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=owner_n, codebook=codebook, max_rows=64)
    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=owner_n, codebook=codebook, max_rows=64, live_rows=True)
    g = dict(input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, max_rows=64,
             counter_owner=counter_owner)
    gm_exact = tl.compile_trellis_linear_a8_decode_prequant_aot(**g)
    gm_live = tl.compile_trellis_linear_a8_decode_prequant_aot(**g, live_rows=True)

    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    scratch = torch.empty(a8d_scratch_bytes(64, k, owner_n), dtype=torch.uint8, device="cuda")
    scratch_finite_seed = _make_finite_scratch_seed(in_exact, x_seed, suh, k, owner_n, limit)
    out_sentinel = _make_finite_sentinel((64, n), torch.float32)
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")

    # Precompute exact-row references for every live row count in LIVE_SWEEP.
    want = {}
    for live in LIVE_SWEEP:
        if live == 0:
            continue
        out_ref = out_sentinel.clone()
        scratch.fill_(0xFF)
        in_exact.launch(x, suh, scratch, scalars=(live, limit))
        gm_exact.launch(payload, scratch, out_ref, scalars=(live, limit))
        torch.cuda.synchronize()
        want[live] = out_ref[:live].clone()

    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    for bucket in BUCKETS:
        for live in [v for v in LIVE_SWEEP if v <= bucket]:
            live_dev.fill_(live)
            scratch.copy_(scratch_finite_seed)  # finite padded scratch + 0xFF arrival counters
            out.copy_(out_sentinel)
            in_live.launch(x, suh, scratch, live_dev, scalars=(bucket, limit))
            before = scratch.clone() if not counter_owner else None
            gm_live.launch(payload, scratch, out, live_dev, scalars=(bucket, limit))
            torch.cuda.synchronize()
            if live > 0:
                assert _bits_equal(out[:live], want[live]), (codebook, counter_owner, bucket, live)
            _assert_sentinel_preserved(out, live, out_sentinel, (codebook, counter_owner, bucket, live))
            if not counter_owner:
                assert torch.equal(scratch, before), (codebook, bucket, live)

        # Also prove 0xFF (NaN) padded scratch rows neither leak into live rows nor overwrite the finite sentinel.
        for live in (0, 1, bucket - 1):
            live_dev.fill_(live)
            scratch.fill_(0xFF)
            out.copy_(out_sentinel)
            in_live.launch(x, suh, scratch, live_dev, scalars=(bucket, limit))
            gm_live.launch(payload, scratch, out, live_dev, scalars=(bucket, limit))
            torch.cuda.synchronize()
            if live > 0:
                assert _bits_equal(out[:live], want[live]), (codebook, counter_owner, bucket, live, "0xff")
            _assert_sentinel_preserved(out, live, out_sentinel, (codebook, counter_owner, bucket, live, "0xff"))

        # Boundary checks: negative -> 0, >bucket -> clamped to bucket, NULL live_rows_ptr -> bucket.
        for bad_val, eff in ((-1, 0), (bucket + 17, bucket)):
            live_dev.fill_(bad_val)
            scratch.copy_(scratch_finite_seed)
            out.copy_(out_sentinel)
            in_live.launch(x, suh, scratch, live_dev, scalars=(bucket, limit))
            gm_live.launch(payload, scratch, out, live_dev, scalars=(bucket, limit))
            torch.cuda.synchronize()
            if eff > 0:
                assert _bits_equal(out[:eff], want[eff]), (codebook, bucket, bad_val)
            _assert_sentinel_preserved(out, eff, out_sentinel, (codebook, bucket, bad_val))

        scratch.copy_(scratch_finite_seed)
        out.copy_(out_sentinel)
        _launch_with_optional_live(in_live, x, suh, scratch, None, scalars=(bucket, limit))
        _launch_with_optional_live(gm_live, payload, scratch, out, None, scalars=(bucket, limit))
        torch.cuda.synchronize()
        assert _bits_equal(out[:bucket], want[bucket]), (codebook, bucket, "null_ptr")
        _assert_sentinel_preserved(out, bucket, out_sentinel, (codebook, bucket, "null_ptr"))


@pytest.mark.parametrize(
    "k,n,side,codebook",
    [
        (1152, 256, 1, "fitq_t4"),       # partial last K1024 split
        (4096, 2048, 1, "fitq_q4k6"),    # Qwen4 o_proj
        (512, 2048, 1, "fitq_q3k5"),     # Qwen4 shared down
        (6656, 19968, 1, "fitq_t4"),     # Muse-Glimmer wide projection (non-power-of-2 K & N)
        (6656, 9984, 2, "fitq_q4k6"),    # Muse-Glimmer TP2 K-sharded side=2
        (5632, 15360, 1, "fitq_plain8"), # NemoChonk projection
    ],
)
def test_a8_decode_prequant_live_model_shapes(k: int, n: int, side: int, codebook: str):
    """Exact bitwise parity on representative Qwen4, Muse-Glimmer, and NemoChonk shapes (incl. side=2)."""
    _require_sm12x()
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl

    rng = np.random.default_rng(k + n + side)
    payload = _make_payload(rng, codebook, k, n)
    gen = torch.Generator(device="cuda").manual_seed(k + n)
    x, suh = _make_input_pair(gen, 64, k)
    x_seed, _ = _make_input_pair(torch.Generator(device="cuda").manual_seed(k + n + 9999), 64, k)

    in_exact = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n, codebook=codebook, max_rows=64)
    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n, codebook=codebook, max_rows=64, live_rows=True)
    g = dict(input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook,
             sharded_side=side, max_rows=64, counter_owner=True)
    gm_exact = tl.compile_trellis_linear_a8_decode_prequant_aot(**g)
    gm_live = tl.compile_trellis_linear_a8_decode_prequant_aot(**g, live_rows=True)

    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    scratch_finite_seed = _make_finite_scratch_seed(in_exact, x_seed, suh, k, n, limit)
    out_sentinel = _make_finite_sentinel((64, n), torch.float32)
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")
    out_exact = torch.empty((64, n), dtype=torch.float32, device="cuda")
    out_live = torch.empty((64, n), dtype=torch.float32, device="cuda")

    for bucket, live in ((8, 0), (8, 1), (8, 7), (16, 9), (32, 17), (48, 33), (64, 0), (64, 1), (64, 31), (64, 63), (64, 64)):
        if live > 0:
            scratch.fill_(0xFF)
            out_exact.copy_(out_sentinel)
            in_exact.launch(x, suh, scratch, scalars=(live, limit))
            gm_exact.launch(payload, scratch, out_exact, scalars=(live, limit))

        live_dev.fill_(live)
        scratch.copy_(scratch_finite_seed)
        out_live.copy_(out_sentinel)
        in_live.launch(x, suh, scratch, live_dev, scalars=(bucket, limit))
        gm_live.launch(payload, scratch, out_live, live_dev, scalars=(bucket, limit))
        torch.cuda.synchronize()

        if live > 0:
            assert _bits_equal(out_live[:live], out_exact[:live]), (k, n, side, codebook, bucket, live)
        _assert_sentinel_preserved(out_live, live, out_sentinel, (k, n, side, codebook, bucket, live))


# ---------------------------------------------------------------------------
# 3. Forced Split-K "s" route & arrival-counter stress under varying live_rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8"))
def test_a8_decode_forced_split_k_smem_route_live_bitwise(codebook: str):
    """Force cross-CTA split-K 's' route (counters), serial 's' route, and N16 'q' route on every bucket:
    live=1..64 under bucket=64 produces identical bits to exact-row 'q' route, and back-to-back launches
    without host counter resets never corrupt counters or deadlock."""
    _require_sm12x()
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_routes, a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl

    k = 3072  # 3 K1024 splits -> cross-CTA split-K reduction + arrival counters
    widths = (512, 512)
    n = sum(widths)
    rng = np.random.default_rng(7700 + len(codebook))
    payloads = [_make_payload(rng, codebook, k, w) for w in widths]
    gen = torch.Generator(device="cuda").manual_seed(7700)
    x0, suh0 = _make_input_pair(gen, 64, k)
    x1, suh1 = _make_input_pair(gen, 64, k)

    # Note: ingress uses default Fitq2A8Decode(k, n, codebook). Ensure has_smem is True (for K=3072, N=1024).
    # On SM121 or SM120, default routes for K=3072, N=1024 have has_smem=True for fq4/fq6/plain8; verify!
    if not Fitq2A8Decode(k, n, codebook).has_smem:
        # Pick an N where default routes include 's' so ingress zeros counters.
        widths = (2048, 2048)
        n = sum(widths)
        payloads = [_make_payload(rng, codebook, k, w) for w in widths]
    assert Fitq2A8Decode(k, n, codebook).has_smem

    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n, codebook=codebook, max_rows=64, live_rows=True)
    in_exact = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n, codebook=codebook, max_rows=64)

    r_q = a8d_routes(k, n, fused_tb=0, smem_tb=99)
    r_s_cross = a8d_routes(k, n, fused_tb=0, smem_tb=1, smem_serial=False)
    r_s_serial = a8d_routes(k, n, fused_tb=0, smem_tb=1, smem_serial=True)

    exact_q = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths, codebook=codebook, max_rows=64, counter_owner=False, routes=r_q)
    live_q = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths, codebook=codebook, max_rows=64, counter_owner=False, routes=r_q, live_rows=True)
    live_s_cross = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths, codebook=codebook, max_rows=64, counter_owner=True, routes=r_s_cross, live_rows=True)
    live_s_serial = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths, codebook=codebook, max_rows=64, counter_owner=True, routes=r_s_serial, live_rows=True)

    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    out_sentinel = _make_finite_sentinel((64, n), torch.float32)
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")

    pairs = ((x0, suh0), (x1, suh1))
    test_lives = (1, 3, 7, 8, 15, 17, 31, 33, 47, 48, 63, 64)
    want = {}
    for idx, (x, suh) in enumerate(pairs):
        for live in test_lives:
            scratch.fill_(0xFF)
            in_exact.launch(x, suh, scratch, scalars=(live, limit))
            out.copy_(out_sentinel)
            exact_q.launch(*payloads, scratch, out, scalars=(live, limit))
            torch.cuda.synchronize()
            want[(idx, live)] = out[:live].clone()

    # Seed all 64 scratch rows with finite values before the back-to-back sequence (no host counter resets).
    in_exact.launch(x1, suh1, scratch, scalars=(64, limit))
    torch.cuda.synchronize()

    # Back-to-back cross-CTA 's' route with NO host counter reset between launches (including live=0 transitions!).
    seq = ((64, 64), (64, 1), (64, 0), (64, 17), (32, 3), (48, 33), (16, 7), (8, 1), (64, 63), (64, 0), (64, 31))
    for step, (bucket, live) in enumerate(seq):
        idx = step & 1
        x, suh = pairs[idx]
        live_dev.fill_(live)
        in_live.launch(x, suh, scratch, live_dev, scalars=(bucket, limit))
        for prog in (live_q, live_s_serial, live_s_cross):
            out.copy_(out_sentinel)
            prog.launch(*payloads, scratch, out, live_dev, scalars=(bucket, limit))
            torch.cuda.synchronize()
            if live > 0:
                assert _bits_equal(out[:live], want[(idx, live)]), (codebook, step, bucket, live)
            _assert_sentinel_preserved(out, live, out_sentinel, (codebook, step, bucket, live))


# ---------------------------------------------------------------------------
# 4. Stacked prequant + stacked output + joined shared_act live_rows parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k5"))
@pytest.mark.parametrize(
    "widths,owner",
    (((512, 512), False), ((512, 512), True), ((8192, 512, 512, 640), False), ((8192, 512, 512, 640), True)),
)
def test_a8_decode_stacked_and_output_live_bitwise(codebook: str, widths, owner: bool):
    """End-to-end stacked input -> stacked prequant GEMM -> stacked BF16 output (+ joined shared_act for 512|512)
    with live_rows=True matches exact-row live_rows=False bit for bit, leaving finite output sentinels on padded
    rows bit-for-bit untouched even when padded scratch rows hold finite values."""
    _require_sm12x()
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import qwen4moe_split as qs
    from b12x.integration.cuteafd import trellis_linear as tl
    from b12x.integration.cuteafd import trellis_transform as tt

    k, n = 2048, sum(widths)
    wide = max(8192, n)
    rng = np.random.default_rng(11470 + n + int(owner))
    payloads = [_make_payload(rng, codebook, k, w) for w in widths]
    svhs = [
        torch.tensor(rng.choice(np.float32([-1.0, 1.0]), w) * rng.uniform(0.5, 2.0, w),
                     dtype=torch.float16, device="cuda")
        for w in widths
    ]
    gen = torch.Generator(device="cuda").manual_seed(11470 + n)
    x, suh = _make_input_pair(gen, 64, k)
    x_seed, _ = _make_input_pair(torch.Generator(device="cuda").manual_seed(21470 + n), 64, k)
    w_gate = (torch.randn((1, k), device="cuda", generator=gen) * 0.1).to(torch.bfloat16)

    in_n = n if owner else wide
    in_exact = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=in_n, codebook=codebook, max_rows=64)
    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=in_n, codebook=codebook, max_rows=64, live_rows=True)
    st_exact = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths, codebook=codebook, max_rows=64, counter_owner=owner)
    st_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths, codebook=codebook, max_rows=64, counter_owner=owner, live_rows=True)
    out_exact = tt.compile_trellis_output_stacked_aot(widths=widths, max_rows=64)
    out_live = tt.compile_trellis_output_stacked_aot(widths=widths, max_rows=64, live_rows=True)

    use_joined = widths == (512, 512)
    act_exact = qs.compile_qwen4moe_shared_act_joined_aot() if use_joined else None
    act_live = qs.compile_qwen4moe_shared_act_joined_aot(live_rows=True) if use_joined else None

    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    scratch = torch.empty(a8d_scratch_bytes(64, k, in_n), dtype=torch.uint8, device="cuda")
    scratch_finite_seed = _make_finite_scratch_seed(in_exact, x_seed, suh, k, in_n, limit)
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")

    acc_sentinel = _make_finite_sentinel((64, n), torch.float32)
    bf_sentinel = _make_finite_sentinel((64, n), torch.bfloat16)
    hid_sentinel = _make_finite_sentinel((64, 512), torch.bfloat16)
    log_sentinel = _make_finite_sentinel((64,), torch.bfloat16)

    acc_e, acc_l = torch.empty((64, n), device="cuda"), torch.empty((64, n), device="cuda")
    bf_e, bf_l = torch.empty((64, n), dtype=torch.bfloat16, device="cuda"), torch.empty((64, n), dtype=torch.bfloat16, device="cuda")
    hid_e, hid_l = torch.empty((64, 512), dtype=torch.bfloat16, device="cuda"), torch.empty((64, 512), dtype=torch.bfloat16, device="cuda")
    log_e, log_l = torch.empty((64,), dtype=torch.bfloat16, device="cuda"), torch.empty((64,), dtype=torch.bfloat16, device="cuda")

    for bucket, live in ((8, 0), (8, 1), (8, 7), (16, 9), (32, 17), (48, 33), (64, 0), (64, 1), (64, 48), (64, 63), (64, 64)):
        if live > 0:
            scratch.fill_(0xFF)
            in_exact.launch(x, suh, scratch, scalars=(live, limit))
            st_exact.launch(*payloads, scratch, acc_e, scalars=(live, limit))
            out_exact.launch(acc_e, *svhs, bf_e, scalars=(live, limit))
            if use_joined:
                act_exact.launch(x, bf_e, w_gate, hid_e, log_e, scalars=(live,))

        live_dev.fill_(live)
        scratch.copy_(scratch_finite_seed)
        acc_l.copy_(acc_sentinel)
        bf_l.copy_(bf_sentinel)
        hid_l.copy_(hid_sentinel)
        log_l.copy_(log_sentinel)
        in_live.launch(x, suh, scratch, live_dev, scalars=(bucket, limit))
        before = scratch.clone() if not owner else None
        st_live.launch(*payloads, scratch, acc_l, live_dev, scalars=(bucket, limit))
        if not owner:
            torch.cuda.synchronize()
            assert torch.equal(scratch, before), (codebook, widths, bucket, live, "non_owner_scratch")
        out_live.launch(acc_l, *svhs, bf_l, live_dev, scalars=(bucket, limit))
        if use_joined:
            act_live.launch(x, bf_l, w_gate, hid_l, log_l, live_dev, scalars=(bucket,))
        torch.cuda.synchronize()

        if live > 0:
            assert _bits_equal(acc_l[:live], acc_e[:live]), (codebook, widths, owner, bucket, live)
            assert _bits_equal(bf_l[:live], bf_e[:live]), (codebook, widths, owner, bucket, live)
            if use_joined:
                assert _bits_equal(hid_l[:live], hid_e[:live]), (codebook, bucket, live)
                assert _bits_equal(log_l[:live], log_e[:live]), (codebook, bucket, live)
        _assert_sentinel_preserved(acc_l, live, acc_sentinel, (codebook, widths, owner, bucket, live, "acc"))
        _assert_sentinel_preserved(bf_l, live, bf_sentinel, (codebook, widths, owner, bucket, live, "bf"))
        if use_joined:
            _assert_sentinel_preserved(hid_l, live, hid_sentinel, (codebook, bucket, live, "hid"))
            _assert_sentinel_preserved(log_l, live, log_sentinel, (codebook, bucket, live, "log"))


# ---------------------------------------------------------------------------
# 5. Frozen CUDA Graph replay test across changing *live_rows_ptr
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8"))
def test_a8_decode_live_frozen_cuda_graph_replay(codebook: str):
    """Capture ONE frozen CUDA graph per bucket (8, 16, 32, 48, 64) chaining:
      ingress_live -> prequant_owner_live (counter_owner=True) -> prequant_other_live (counter_owner=False)
      -> stacked2_live (counter_owner=False) -> output_stacked2_live -> shared_act_joined_live
      -> stacked4_live (counter_owner=False) -> output_stacked4_live.
    Replay across changing *live_rows_ptr without recapturing, with fresh inputs and distinct finite output
    sentinels, rotating between untouched prior scratch (proving back-to-back arrival-counter reset with finite
    padded rows), fresh finite-seeded scratch, and 0xFF-poisoned scratch (proving no stale/NaN leak)."""
    _require_sm12x()
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import qwen4moe_split as qs
    from b12x.integration.cuteafd import trellis_linear as tl
    from b12x.integration.cuteafd import trellis_transform as tt

    k, n_owner, n_other = 2048, 8192, 4096
    widths2, widths4 = (512, 512), (8192, 512, 512, 640)
    n_st2, n_st4 = sum(widths2), sum(widths4)
    rng = np.random.default_rng(9001 + len(codebook))
    p_owner = _make_payload(rng, codebook, k, n_owner)
    p_other = _make_payload(rng, codebook, k, n_other)
    p_st2 = [_make_payload(rng, codebook, k, w) for w in widths2]
    p_st4 = [_make_payload(rng, codebook, k, w) for w in widths4]
    svhs2 = [
        torch.tensor(rng.choice(np.float32([-1.0, 1.0]), w) * rng.uniform(0.5, 2.0, w),
                     dtype=torch.float16, device="cuda")
        for w in widths2
    ]
    svhs4 = [
        torch.tensor(rng.choice(np.float32([-1.0, 1.0]), w) * rng.uniform(0.5, 2.0, w),
                     dtype=torch.float16, device="cuda")
        for w in widths4
    ]
    gen = torch.Generator(device="cuda").manual_seed(9001)
    x_pool, suh = _make_input_pair(gen, 64, k)
    x_seed, _ = _make_input_pair(torch.Generator(device="cuda").manual_seed(19001), 64, k)
    w_gate = (torch.randn((1, k), device="cuda", generator=gen) * 0.1).to(torch.bfloat16)

    bits = ref.DENSE_BITS[codebook]
    in_exact = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n_owner, codebook=codebook, max_rows=64)
    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n_owner, codebook=codebook, max_rows=64, live_rows=True)
    own_exact = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n_owner, bits=bits, codebook=codebook, max_rows=64, counter_owner=True)
    own_live = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n_owner, bits=bits, codebook=codebook, max_rows=64, counter_owner=True, live_rows=True)
    oth_exact = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n_other, bits=bits, codebook=codebook, max_rows=64, counter_owner=False)
    oth_live = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n_other, bits=bits, codebook=codebook, max_rows=64, counter_owner=False, live_rows=True)
    st2_exact = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths2, codebook=codebook, max_rows=64, counter_owner=False)
    st2_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths2, codebook=codebook, max_rows=64, counter_owner=False, live_rows=True)
    ost2_exact = tt.compile_trellis_output_stacked_aot(widths=widths2, max_rows=64)
    ost2_live = tt.compile_trellis_output_stacked_aot(widths=widths2, max_rows=64, live_rows=True)
    act_exact = qs.compile_qwen4moe_shared_act_joined_aot()
    act_live = qs.compile_qwen4moe_shared_act_joined_aot(live_rows=True)
    st4_exact = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths4, codebook=codebook, max_rows=64, counter_owner=False)
    st4_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths4, codebook=codebook, max_rows=64, counter_owner=False, live_rows=True)
    ost4_exact = tt.compile_trellis_output_stacked_aot(widths=widths4, max_rows=64)
    ost4_live = tt.compile_trellis_output_stacked_aot(widths=widths4, max_rows=64, live_rows=True)

    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    scratch = torch.empty(a8d_scratch_bytes(64, k, n_owner), dtype=torch.uint8, device="cuda")
    scratch_finite_seed = _make_finite_scratch_seed(in_exact, x_seed, suh, k, n_owner, limit)
    scratch_ref = torch.empty_like(scratch)
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")
    x_buf = x_pool.clone()

    s_own = _make_finite_sentinel((64, n_owner), torch.float32)
    s_oth = _make_finite_sentinel((64, n_other), torch.float32)
    s_acc2 = _make_finite_sentinel((64, n_st2), torch.float32)
    s_bf2 = _make_finite_sentinel((64, n_st2), torch.bfloat16)
    s_hid = _make_finite_sentinel((64, 512), torch.bfloat16)
    s_log = _make_finite_sentinel((64,), torch.bfloat16)
    s_acc4 = _make_finite_sentinel((64, n_st4), torch.float32)
    s_bf4 = _make_finite_sentinel((64, n_st4), torch.bfloat16)

    o_own = torch.empty_like(s_own)
    o_oth = torch.empty_like(s_oth)
    o_acc2 = torch.empty_like(s_acc2)
    o_bf2 = torch.empty_like(s_bf2)
    o_hid = torch.empty_like(s_hid)
    o_log = torch.empty_like(s_log)
    o_acc4 = torch.empty_like(s_acc4)
    o_bf4 = torch.empty_like(s_bf4)

    r_own = torch.empty_like(o_own)
    r_oth = torch.empty_like(o_oth)
    r_acc2 = torch.empty_like(o_acc2)
    r_bf2 = torch.empty_like(o_bf2)
    r_hid = torch.empty_like(o_hid)
    r_log = torch.empty_like(o_log)
    r_acc4 = torch.empty_like(o_acc4)
    r_bf4 = torch.empty_like(o_bf4)

    out_pairs = (
        ("own", o_own, r_own, s_own),
        ("oth", o_oth, r_oth, s_oth),
        ("acc2", o_acc2, r_acc2, s_acc2),
        ("bf2", o_bf2, r_bf2, s_bf2),
        ("hid", o_hid, r_hid, s_hid),
        ("log", o_log, r_log, s_log),
        ("acc4", o_acc4, r_acc4, s_acc4),
        ("bf4", o_bf4, r_bf4, s_bf4),
    )

    for bucket in BUCKETS:
        # Warm outside capture.
        live_dev.fill_(bucket)
        in_live.launch(x_buf, suh, scratch, live_dev, scalars=(bucket, limit))
        own_live.launch(p_owner, scratch, o_own, live_dev, scalars=(bucket, limit))
        oth_live.launch(p_other, scratch, o_oth, live_dev, scalars=(bucket, limit))
        st2_live.launch(*p_st2, scratch, o_acc2, live_dev, scalars=(bucket, limit))
        ost2_live.launch(o_acc2, *svhs2, o_bf2, live_dev, scalars=(bucket, limit))
        act_live.launch(x_buf, o_bf2, w_gate, o_hid, o_log, live_dev, scalars=(bucket,))
        st4_live.launch(*p_st4, scratch, o_acc4, live_dev, scalars=(bucket, limit))
        ost4_live.launch(o_acc4, *svhs4, o_bf4, live_dev, scalars=(bucket, limit))
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            in_live.launch(x_buf, suh, scratch, live_dev, scalars=(bucket, limit))
            own_live.launch(p_owner, scratch, o_own, live_dev, scalars=(bucket, limit))
            oth_live.launch(p_other, scratch, o_oth, live_dev, scalars=(bucket, limit))
            st2_live.launch(*p_st2, scratch, o_acc2, live_dev, scalars=(bucket, limit))
            ost2_live.launch(o_acc2, *svhs2, o_bf2, live_dev, scalars=(bucket, limit))
            act_live.launch(x_buf, o_bf2, w_gate, o_hid, o_log, live_dev, scalars=(bucket,))
            st4_live.launch(*p_st4, scratch, o_acc4, live_dev, scalars=(bucket, limit))
            ost4_live.launch(o_acc4, *svhs4, o_bf4, live_dev, scalars=(bucket, limit))

        seq = [v for v in GRAPH_REPLAY_SEQ if v <= bucket]
        if bucket not in seq:
            seq = [bucket] + seq
        scratch.copy_(scratch_finite_seed)
        for step, live in enumerate(seq):
            fresh = x_pool.roll((step * 7 + bucket) % 64, 0)
            x_buf[:live].copy_(fresh[:live])

            # Rotate scratch/inactive-input regimes across replays:
            # 0: untouched scratch from prior replay + finite inactive x (tests counter reset + finite padded scratch)
            # 1: fresh finite-seeded scratch + finite inactive x
            # 2: 0xFF-poisoned scratch + NaN inactive x (tests NaN isolation)
            regime = step % 3
            if regime == 1:
                scratch.copy_(scratch_finite_seed)
            elif regime == 2:
                scratch.fill_(0xFF)
            if live < 64:
                if regime == 2:
                    x_buf[live:].fill_(float("nan"))
                else:
                    x_buf[live:].copy_(x_seed[live:])

            for _, got, _, sentinel in out_pairs:
                got.copy_(sentinel)
            live_dev.fill_(live)
            graph.replay()
            torch.cuda.synchronize()

            if live > 0:
                scratch_ref.fill_(0xFF)
                in_exact.launch(x_buf, suh, scratch_ref, scalars=(live, limit))
                own_exact.launch(p_owner, scratch_ref, r_own, scalars=(live, limit))
                oth_exact.launch(p_other, scratch_ref, r_oth, scalars=(live, limit))
                st2_exact.launch(*p_st2, scratch_ref, r_acc2, scalars=(live, limit))
                ost2_exact.launch(r_acc2, *svhs2, r_bf2, scalars=(live, limit))
                act_exact.launch(x_buf, r_bf2, w_gate, r_hid, r_log, scalars=(live,))
                st4_exact.launch(*p_st4, scratch_ref, r_acc4, scalars=(live, limit))
                ost4_exact.launch(r_acc4, *svhs4, r_bf4, scalars=(live, limit))
                torch.cuda.synchronize()
                for name, got, want, _ in out_pairs:
                    assert _bits_equal(got[:live], want[:live]), (codebook, bucket, step, live, name)

            for name, got, _, sentinel in out_pairs:
                _assert_sentinel_preserved(got, live, sentinel, (codebook, bucket, step, live, regime, name))


# ---------------------------------------------------------------------------
# 6. CUDA VMM unmapped guard-page test + negative +1-row trap self-tests
# ---------------------------------------------------------------------------


_VMM_GUARD_CHILD = r"""
import sys
import cutlass.cute as cute
import numpy as np
import torch
from cuda.bindings import driver as cuda

from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
from b12x.integration.cuteafd import qwen4moe_split as qs
from b12x.integration.cuteafd import trellis_linear as tl
from b12x.integration.cuteafd import trellis_transform as tt
from tests._reference import fitq2_trellis as ref

def _ck(res):
    err = res[0] if isinstance(res, tuple) else res
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error: {err}")
    return res[1:] if isinstance(res, tuple) and len(res) > 1 else None

def launch_raw(prog, *args, scalars):
    ptrs = [
        make_ptr(
            op.cute_dtype,
            int(t) if isinstance(t, int) else (0 if t is None else int(t.data_ptr())),
            cute.AddressSpace.gmem,
            assumed_align=op.align,
        )
        for op, t in zip(prog.operands, args)
    ]
    prog.compiled(*ptrs, *[s.value(v) for s, v in zip(prog.scalars, scalars)], current_cuda_stream())

class VmmRightGuarded:
    '''Allocates `map_bytes` mapped RW followed immediately by 1 VMM granularity UNMAPPED.
    Slices of size `nbytes` are right-aligned so byte `nbytes` sits on the unmapped guard page;
    for live == 0, `unmapped_ptr()` points directly at the first byte of the unmapped page.'''
    def __init__(self, min_bytes: int = 1, device: int = 0):
        torch.cuda.init()
        dev = _ck(cuda.cuDeviceGet(device))[0]
        prop = cuda.CUmemAllocationProp()
        prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = int(dev)
        self.gran = int(_ck(cuda.cuMemGetAllocationGranularity(
            prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))[0])
        self.map_bytes = max(self.gran, ((min_bytes + self.gran - 1) // self.gran) * self.gran)
        self.va = int(_ck(cuda.cuMemAddressReserve(self.map_bytes + self.gran, self.gran, 0, 0))[0])
        self.handle = _ck(cuda.cuMemCreate(self.map_bytes, prop, 0))[0]
        _ck(cuda.cuMemMap(self.va, self.map_bytes, 0, self.handle, 0))
        desc = cuda.CUmemAccessDesc()
        desc.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        desc.location.id = int(dev)
        desc.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _ck(cuda.cuMemSetAccess(self.va, self.map_bytes, [desc], 1))

    def unmapped_ptr(self) -> int:
        return self.va + self.map_bytes

    def right_aligned_tensor(self, shape, dtype, align: int = 16):
        elem = torch.empty((), dtype=dtype).element_size()
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * elem
        assert nbytes > 0 and nbytes <= self.map_bytes, f"{nbytes} vs {self.map_bytes}"
        assert nbytes % align == 0, (nbytes, align)
        ptr = self.va + self.map_bytes - nbytes
        class _U8:
            __cuda_array_interface__ = {
                "shape": (nbytes,),
                "typestr": "|u1",
                "data": (ptr, False),
                "version": 3,
            }
        u8 = torch.as_tensor(_U8(), device="cuda")
        assert u8.data_ptr() == ptr
        return u8.view(dtype).view(*shape)

    def close(self):
        _ck(cuda.cuMemUnmap(self.va, self.map_bytes))
        _ck(cuda.cuMemRelease(self.handle))
        _ck(cuda.cuMemAddressFree(self.va, self.map_bytes + self.gran))

mode = sys.argv[1]
codebook = sys.argv[2]
k, n_owner, n_other = 2048, 8192, 4096
widths2, widths4 = (512, 512), (8192, 512, 512, 640)
n2, n4 = sum(widths2), sum(widths4)
bits = ref.DENSE_BITS[codebook]
rng = np.random.default_rng(4242)

def make_payload(w):
    raw, _ = ref.dense_tiles(rng, k * w // 256, codebook)
    srow = rng.uniform(0.25, 4.0, w).astype(np.float32)
    return torch.tensor(np.concatenate([np.frombuffer(raw, dtype=np.uint8),
                                        np.frombuffer(srow.tobytes(), dtype=np.uint8)]), device="cuda")

gen = torch.Generator(device="cuda").manual_seed(4242)
x_full = (torch.randn((64, k), device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
x_seed = (torch.randn((64, k), device="cuda", generator=torch.Generator(device="cuda").manual_seed(14242)) * 0.5).to(torch.bfloat16)
suh = (torch.randint(0, 2, (k,), device="cuda", generator=gen) * 2 - 1).to(torch.float16)
w_gate = (torch.randn((1, k), device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")

if mode == "positive":
    p_owner = make_payload(n_owner)
    p_other = make_payload(n_other)
    p_st2 = [make_payload(w) for w in widths2]
    p_st4 = [make_payload(w) for w in widths4]
    svhs2 = [torch.tensor(rng.choice(np.float32([-1.0, 1.0]), w), dtype=torch.float16, device="cuda") for w in widths2]
    svhs4 = [torch.tensor(rng.choice(np.float32([-1.0, 1.0]), w), dtype=torch.float16, device="cuda") for w in widths4]

    in_exact = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n_owner, codebook=codebook, max_rows=64)
    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n_owner, codebook=codebook, max_rows=64, live_rows=True)
    in_exact4 = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n4, codebook=codebook, max_rows=64)
    in_live4 = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n4, codebook=codebook, max_rows=64, live_rows=True)
    own_exact = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n_owner, bits=bits, codebook=codebook, max_rows=64, counter_owner=True)
    own_live = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n_owner, bits=bits, codebook=codebook, max_rows=64, counter_owner=True, live_rows=True)
    oth_live = tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n_other, bits=bits, codebook=codebook, max_rows=64, counter_owner=False, live_rows=True)
    st2_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths2, codebook=codebook, max_rows=64, counter_owner=False, live_rows=True)
    ost2_live = tt.compile_trellis_output_stacked_aot(widths=widths2, max_rows=64, live_rows=True)
    act_live = qs.compile_qwen4moe_shared_act_joined_aot(live_rows=True)
    st4_no_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths4, codebook=codebook, max_rows=64, counter_owner=False, live_rows=True)
    st4_ow_exact = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths4, codebook=codebook, max_rows=64, counter_owner=True)
    st4_ow_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths4, codebook=codebook, max_rows=64, counter_owner=True, live_rows=True)
    ost4_exact = tt.compile_trellis_output_stacked_aot(widths=widths4, max_rows=64)
    ost4_live = tt.compile_trellis_output_stacked_aot(widths=widths4, max_rows=64, live_rows=True)

    scratch = torch.empty(a8d_scratch_bytes(64, k, n_owner), dtype=torch.uint8, device="cuda")
    scratch4 = torch.empty(a8d_scratch_bytes(64, k, n4), dtype=torch.uint8, device="cuda")
    scratch_ref = torch.empty_like(scratch)
    scratch4_ref = torch.empty_like(scratch4)

    g_x = VmmRightGuarded(64 * k * 2)
    g_own = VmmRightGuarded(64 * n_owner * 4)
    g_oth = VmmRightGuarded(64 * n_other * 4)
    g_acc2 = VmmRightGuarded(64 * n2 * 4)
    g_bf2 = VmmRightGuarded(64 * n2 * 2)
    g_hid = VmmRightGuarded(64 * 512 * 2)
    g_log = VmmRightGuarded(64 * 2)
    g_acc4_no = VmmRightGuarded(64 * n4 * 4)
    g_acc4_ow = VmmRightGuarded(64 * n4 * 4)
    g_bf4 = VmmRightGuarded(64 * n4 * 2)
    guards = (g_x, g_own, g_oth, g_acc2, g_bf2, g_hid, g_log, g_acc4_no, g_acc4_ow, g_bf4)

    cases = (
        (8, 0), (8, 1), (8, 7), (8, 8),
        (16, 0), (16, 1), (16, 9), (16, 15), (16, 16),
        (64, 0), (64, 1), (64, 7), (64, 15), (64, 17), (64, 31), (64, 33), (64, 63), (64, 64),
    )
    for bucket, live in cases:
        if live == 0:
            x_g = g_x.unmapped_ptr()
            o_own_g = g_own.unmapped_ptr()
            o_oth_g = g_oth.unmapped_ptr()
            o_acc2_g = g_acc2.unmapped_ptr()
            o_bf2_g = g_bf2.unmapped_ptr()
            o_hid_g = g_hid.unmapped_ptr()
            o_log_g = g_log.unmapped_ptr()
            o_acc4_no_g = g_acc4_no.unmapped_ptr()
            o_acc4_ow_g = g_acc4_ow.unmapped_ptr()
            o_bf4_g = g_bf4.unmapped_ptr()
        else:
            x_g = g_x.right_aligned_tensor((live, k), torch.bfloat16)
            x_g.copy_(x_full[:live])
            o_own_g = g_own.right_aligned_tensor((live, n_owner), torch.float32)
            o_oth_g = g_oth.right_aligned_tensor((live, n_other), torch.float32)
            o_acc2_g = g_acc2.right_aligned_tensor((live, n2), torch.float32)
            o_bf2_g = g_bf2.right_aligned_tensor((live, n2), torch.bfloat16)
            o_hid_g = g_hid.right_aligned_tensor((live, 512), torch.bfloat16)
            o_log_g = g_log.right_aligned_tensor((live,), torch.bfloat16, align=2)
            o_acc4_no_g = g_acc4_no.right_aligned_tensor((live, n4), torch.float32)
            o_acc4_ow_g = g_acc4_ow.right_aligned_tensor((live, n4), torch.float32)
            o_bf4_g = g_bf4.right_aligned_tensor((live, n4), torch.bfloat16)

        # Seed all 64 scratch rows with finite values before the live launch.
        in_exact.launch(x_seed, suh, scratch, scalars=(64, limit))
        in_exact4.launch(x_seed, suh, scratch4, scalars=(64, limit))
        live_dev.fill_(live)

        # Launch at `bucket` while x and every output tensor end EXACTLY 1 byte before an unmapped VMM page
        # (or sit directly on the unmapped guard page when live == 0)!
        launch_raw(in_live, x_g, suh, scratch, live_dev, scalars=(bucket, limit))
        launch_raw(own_live, p_owner, scratch, o_own_g, live_dev, scalars=(bucket, limit))
        launch_raw(oth_live, p_other, scratch, o_oth_g, live_dev, scalars=(bucket, limit))
        launch_raw(st2_live, *p_st2, scratch, o_acc2_g, live_dev, scalars=(bucket, limit))
        launch_raw(ost2_live, o_acc2_g, *svhs2, o_bf2_g, live_dev, scalars=(bucket, limit))
        launch_raw(act_live, x_g, o_bf2_g, w_gate, o_hid_g, o_log_g, live_dev, scalars=(bucket,))
        launch_raw(st4_no_live, *p_st4, scratch, o_acc4_no_g, live_dev, scalars=(bucket, limit))
        launch_raw(in_live4, x_g, suh, scratch4, live_dev, scalars=(bucket, limit))
        launch_raw(st4_ow_live, *p_st4, scratch4, o_acc4_ow_g, live_dev, scalars=(bucket, limit))
        launch_raw(ost4_live, o_acc4_ow_g, *svhs4, o_bf4_g, live_dev, scalars=(bucket, limit))
        torch.cuda.synchronize()

        if live > 0:
            ref_own = torch.empty((live, n_owner), dtype=torch.float32, device="cuda")
            ref_acc4 = torch.empty((live, n4), dtype=torch.float32, device="cuda")
            ref_bf4 = torch.empty((live, n4), dtype=torch.bfloat16, device="cuda")
            scratch_ref.fill_(0xFF)
            in_exact.launch(x_full, suh, scratch_ref, scalars=(live, limit))
            own_exact.launch(p_owner, scratch_ref, ref_own, scalars=(live, limit))
            scratch4_ref.fill_(0xFF)
            in_exact4.launch(x_full, suh, scratch4_ref, scalars=(live, limit))
            st4_ow_exact.launch(*p_st4, scratch4_ref, ref_acc4, scalars=(live, limit))
            ost4_exact.launch(ref_acc4, *svhs4, ref_bf4, scalars=(live, limit))
            torch.cuda.synchronize()
            assert torch.equal(o_own_g.view(torch.uint16), ref_own.view(torch.uint16)), (bucket, live, "own")
            assert torch.equal(o_acc4_no_g.view(torch.uint16), ref_acc4.view(torch.uint16)), (bucket, live, "st4_no")
            assert torch.equal(o_acc4_ow_g.view(torch.uint16), ref_acc4.view(torch.uint16)), (bucket, live, "st4_ow")
            assert torch.equal(o_bf4_g.view(torch.uint16), ref_bf4.view(torch.uint16)), (bucket, live, "ost4")
    for g in guards:
        g.close()
    print("VMM_POSITIVE_OK")
elif mode == "negative_ingress_read":
    # Arm guard page on x at row 7, pass *live_rows_ptr = 8 (+1 row OOB read): MUST trap!
    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n_owner, codebook=codebook, max_rows=64, live_rows=True)
    scratch = torch.empty(a8d_scratch_bytes(64, k, n_owner), dtype=torch.uint8, device="cuda")
    g_x = VmmRightGuarded(64 * k * 2)
    live = 7
    x_g = g_x.right_aligned_tensor((live, k), torch.bfloat16)
    x_g.copy_(x_full[:live])
    live_dev.fill_(live + 1)
    try:
        in_live.launch(x_g, suh, scratch, live_dev, scalars=(64, limit))
        torch.cuda.synchronize()
    except Exception as exc:
        msg = str(exc).lower()
        if "illegal memory access" in msg or "illegal address" in msg:
            print("VMM_NEGATIVE_TRAPPED")
            sys.exit(0)
        raise
    print("VMM_NEGATIVE_DID_NOT_TRAP")
    sys.exit(2)
elif mode == "negative_gemm_output_write":
    # Valid 64-row input + ingress at live=8 succeeds cleanly; arm guard page on 4-way GEMM output at row 7: MUST trap!
    p_st4 = [make_payload(w) for w in widths4]
    in_live = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n_owner, codebook=codebook, max_rows=64, live_rows=True)
    st4_no_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths4, codebook=codebook, max_rows=64, counter_owner=False, live_rows=True)
    scratch = torch.empty(a8d_scratch_bytes(64, k, n_owner), dtype=torch.uint8, device="cuda")
    g_acc4 = VmmRightGuarded(64 * n4 * 4)
    live = 7
    o_acc4_g = g_acc4.right_aligned_tensor((live, n4), torch.float32)
    live_dev.fill_(live + 1)
    in_live.launch(x_full, suh, scratch, live_dev, scalars=(64, limit))
    torch.cuda.synchronize()
    try:
        st4_no_live.launch(*p_st4, scratch, o_acc4_g, live_dev, scalars=(64, limit))
        torch.cuda.synchronize()
    except Exception as exc:
        msg = str(exc).lower()
        if "illegal memory access" in msg or "illegal address" in msg:
            print("VMM_NEGATIVE_TRAPPED")
            sys.exit(0)
        raise
    print("VMM_NEGATIVE_DID_NOT_TRAP")
    sys.exit(2)
elif mode == "negative_stacked_output_write":
    # Valid 64-row F32 input; arm guard page on 4-way stacked BF16 output at row 7, pass *live_rows_ptr = 8: MUST trap!
    svhs4 = [torch.tensor(rng.choice(np.float32([-1.0, 1.0]), w), dtype=torch.float16, device="cuda") for w in widths4]
    ost4_live = tt.compile_trellis_output_stacked_aot(widths=widths4, max_rows=64, live_rows=True)
    acc4_valid = torch.randn((64, n4), dtype=torch.float32, device="cuda")
    g_bf4 = VmmRightGuarded(64 * n4 * 2)
    live = 7
    o_bf4_g = g_bf4.right_aligned_tensor((live, n4), torch.bfloat16)
    live_dev.fill_(live + 1)
    torch.cuda.synchronize()
    try:
        ost4_live.launch(acc4_valid, *svhs4, o_bf4_g, live_dev, scalars=(64, limit))
        torch.cuda.synchronize()
    except Exception as exc:
        msg = str(exc).lower()
        if "illegal memory access" in msg or "illegal address" in msg:
            print("VMM_NEGATIVE_TRAPPED")
            sys.exit(0)
        raise
    print("VMM_NEGATIVE_DID_NOT_TRAP")
    sys.exit(2)
else:
    raise ValueError(f"unknown mode: {mode}")
"""


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8"))
def test_a8_decode_live_vmm_unmapped_guard_page(codebook: str):
    """Right-align x[live, K] and every output[live, N] (incl. 2-way & 4-way stacked GEMM and stacked output)
    1 byte before unmapped CUDA VMM pages across buckets 8, 16, and 64 (incl. live=0 and full bucket):
    proves ZERO reads/writes past row `live - 1`, plus built-in +1-row negative self-tests proving traps on
    ingress read, GEMM output write, and stacked output write."""
    _require_sm12x()
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}

    pos = subprocess.run(
        [sys.executable, "-c", _VMM_GUARD_CHILD, "positive", codebook],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )
    assert pos.returncode == 0, f"STDOUT:\n{pos.stdout}\nSTDERR:\n{pos.stderr}"
    assert "VMM_POSITIVE_OK" in pos.stdout

    for neg_mode in ("negative_ingress_read", "negative_gemm_output_write", "negative_stacked_output_write"):
        neg = subprocess.run(
            [sys.executable, "-c", _VMM_GUARD_CHILD, neg_mode, codebook],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
        )
        assert neg.returncode == 0, f"{neg_mode} STDOUT:\n{neg.stdout}\nSTDERR:\n{neg.stderr}"
        assert "VMM_NEGATIVE_TRAPPED" in neg.stdout, neg_mode


@pytest.mark.parametrize("widths,capacity", [
    ((128,), 64), ((128,) * 3, 64), ((128,) * 5, 64), ((2048, 127, 128, 2048), 64),
    ((512, 0), 64), ((512, 1024), 65),
])
def test_planar_stacked_egress_invalid_shape(widths, capacity):
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_stacked_aot

    with pytest.raises(ValueError, match="trellis_output_stacked"):
        compile_trellis_output_stacked_aot(widths=widths, max_rows=capacity, planar=True)


@pytest.mark.parametrize("widths", [(4096, 256, 256, 4096), (2048, 128, 128, 2048), (512, 1024)])
def test_planar_stacked_egress(widths):
    """Check full parent storage against the single-matrix transforms with poisoned padding."""
    _require_sm12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_transform import (
        compile_trellis_output_aot,
        compile_trellis_output_stacked_aot as compile_output,
    )

    rng = torch.Generator(device="cuda").manual_seed(1410)
    source = torch.randn((64, sum(widths)), device="cuda", generator=rng)
    x = source.clone()
    signs = [torch.randn(w, device="cuda", dtype=torch.float16, generator=rng) for w in widths]
    count = torch.full((1,), 64, dtype=torch.int32, device="cuda")
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    exact = compile_output(widths=widths, planar=True)
    live = compile_output(widths=widths, planar=True, live_rows=True)
    joined = compile_output(widths=widths)
    reference = torch.empty_like(x, dtype=torch.bfloat16)
    joined.launch(x, *signs, reference, scalars=(64, limit))
    singles = []
    for part, scale, width in zip(source.split(widths, dim=1), signs, widths):
        result = torch.empty((64, width), device="cuda", dtype=torch.bfloat16)
        one = compile_trellis_output_aot(features=width, max_rows=64)
        one.launch(part.contiguous(), scale, result, scalars=(64, limit))
        singles.append(result)
    assert _bits_equal(torch.cat(singles, dim=1), reference)

    capacity, guard = 80, 128
    sizes = [capacity * w + guard for w in widths]
    poison = _make_finite_sentinel((guard + sum(sizes),), torch.bfloat16)
    parent, expected = poison.clone(), poison.clone()

    def views(buf):
        return [chunk[:-guard].view(capacity, width) for chunk, width in zip(buf[guard:].split(sizes), widths)]

    planes = views(parent)
    want = views(expected)

    def check(n, launch):
        parent.copy_(poison)
        expected.copy_(poison)
        x.copy_(source)
        x[n:].fill_(float("nan"))
        for plane, result in zip(want, singles):
            plane[:n].copy_(result[:n])
        launch()
        assert _bits_equal(parent, expected), (widths, n)

    live.launch(x, *signs, *planes, count, scalars=(64, limit))
    with kernel_resolution_guard("planar stacked output"):
        for rows in (0, 7, 16, 64):
            check(rows, lambda: exact.launch(x, *signs, *planes, scalars=(rows, limit)))
        for bucket in (16, 64):
            check(bucket, lambda: _launch_with_optional_live(
                live, x, *signs, *planes, None, scalars=(bucket, limit)))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                live.launch(x, *signs, *planes, count, scalars=(bucket, limit))
            for rows in (*GRAPH_REPLAY_SEQ, -1, 65):
                count.fill_(rows)
                check(min(max(rows, 0), bucket), graph.replay)
