"""Comprehensive CPU & GPU oracle tests for native packed non-128x128 FITQ 2.0 kernels (#1405).

Covers both non-128x128 classes produced by stock ``fitq v2.0.1``:
1. ``plain8`` with ``rot_in=128, rot_out=64`` (e.g. Ling-3.3-flash ``kv_a_proj_with_mqa`` ``[576, 4096]``):
   decode A16 & A8 (strict bitwise row invariance, ``live_rows``, ``prerotated``) and prefill A16 & A8.
2. ``fq6`` with ``rot_in in (16, 128), rot_out=1`` (e.g. ``qwen3_moe_vit`` ``qkv``, ``proj``,
   ``linear_fc1 [4304, 1152]``, ``linear_fc2 [1152, 4304]``, ``linear_proj.{0,2}``):
   prefill A16 & A8, arbitrary ``K % 16 == 0, N % 16 == 0``, optional fused bias, ``live_rows``.

Independent FP64/FP32 PyTorch oracle uses ``tests._reference.fitq2_trellis`` and
``tests._reference.hadamard_rotation`` without kernel math.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tests._reference import fitq2_trellis as ref
from tests._reference import hadamard_rotation as hrot


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


requires_sm12x = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _oracle_plain8_rot64(
    x: torch.Tensor,
    u8_nk: np.ndarray,
    s_row: np.ndarray,
    suh: torch.Tensor,
    svh: torch.Tensor,
) -> torch.Tensor:
    """Independent FP64 oracle for stock FITQ 2.0 plain8 (rot_in=128, rot_out=64).

    ``W = diag(svh) H_64 W_tilde H_128 diag(suh)``, ``Y = X @ W^T``.
    """
    n, k = u8_nk.shape
    wr = ref.rotated(u8_nk, torch.from_numpy(s_row), ref.PLAIN8, (n, k)).double()
    h128 = hrot.hadamard(128)
    h64 = hrot.hadamard(64)
    # W = diag(svh) @ H_64 @ Wr @ H_128 @ diag(suh)
    w = (wr.reshape(n, k // 128, 128) @ h128).reshape(n, k) * suh.cpu().double()[None, :]
    w = (h64 @ w.reshape(n // 64, 64, k)).reshape(n, k) * svh.cpu().double()[:, None]
    return x.cpu().double() @ w.T


def _oracle_fq6_vision(
    x: torch.Tensor,
    streams_k16_n16_48: np.ndarray,
    s_row: np.ndarray,
    suh: torch.Tensor,
    rot_in: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent FP64 oracle for stock FITQ 2.0 fq6 (rot_in in (16, 128), rot_out=1).

    ``W = W_tilde H_{rot_in} diag(suh)``, ``Y = X @ W^T (+ bias)``.
    """
    k16, n16, _ = streams_k16_n16_48.shape
    k, n = k16 * 16, n16 * 16
    wr = ref.rotated(streams_k16_n16_48, torch.from_numpy(s_row), "fq6", (n, k)).double()
    hr = hrot.hadamard(rot_in)
    w = (wr.reshape(n, k // rot_in, rot_in) @ hr).reshape(n, k) * suh.cpu().double()[None, :]
    y = x.cpu().double() @ w.T
    if bias is not None:
        y = y + bias.cpu().double()[None, :]
    return y


def _metrics(got: torch.Tensor, want: torch.Tensor) -> tuple[float, float, float]:
    g = got.detach().cpu().double()
    w = want.detach().cpu().double()
    assert torch.isfinite(g).all(), "output contains non-finite values"
    assert g.abs().max().item() > 0.0, "output is identically zero"
    delta = g - w
    rel_l2 = (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(w)).item()
    max_abs = delta.abs().max().item()
    cos = torch.nn.functional.cosine_similarity(g.flatten(), w.flatten(), dim=0).item()
    return cos, rel_l2, max_abs


def _make_plain8_case(rng: np.random.Generator, k: int, n: int, rows: int):
    from b12x.gemm.trellis_linear._fitq2_non128 import stage_plain8_n64_payload

    u8 = rng.integers(0, 256, (n, k), dtype=np.uint8)
    s_row = rng.uniform(0.002, 0.02, n).astype(np.float32)
    payload_bytes = stage_plain8_n64_payload(u8, s_row)
    payload = torch.frombuffer(bytearray(payload_bytes), dtype=torch.uint8).cuda()
    suh = torch.tensor(np.where(rng.random(k) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
    svh = torch.tensor(np.where(rng.random(n) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
    x = torch.tensor(rng.normal(0.0, 0.05, (rows, k)), device="cuda", dtype=torch.bfloat16)
    return x, u8, s_row, payload, suh, svh


def _make_fq6_case(rng: np.random.Generator, k: int, n: int, rows: int, *, include_max_tile: bool = False):
    from b12x.gemm.trellis_linear._fitq2_non128 import stage_fq6_input_major_payload

    streams = rng.integers(0, 1 << 32, (k // 16, n // 16, 48), dtype=np.uint32)
    if include_max_tile:
        streams[0, 0] = ref.fq6_max_tile()
        streams[-1, -1] = ref.fq6_max_tile()
    s_row = rng.uniform(0.005, 0.05, n).astype(np.float32)
    payload_bytes = stage_fq6_input_major_payload(streams, s_row)
    payload = torch.frombuffer(bytearray(payload_bytes), dtype=torch.uint8).cuda()
    suh = torch.tensor(np.where(rng.random(k) < 0.5, -1.0, 1.0), device="cuda", dtype=torch.float16)
    bias = torch.tensor(rng.normal(0.0, 0.1, n), device="cuda", dtype=torch.bfloat16)
    x = torch.tensor(rng.normal(0.0, 0.05, (rows, k)), device="cuda", dtype=torch.bfloat16)
    return x, streams, s_row, payload, suh, bias


# ---------------------------------------------------------------------------
# 1. Pure-CPU geometry, AOT export, header validation, and 0-spill audit
# ---------------------------------------------------------------------------

def test_geometry_validation_cpu():
    from b12x.integration.cuteafd.fitq2_non128 import (
        compile_fitq2_fq6_vision_aot,
        compile_fitq2_plain8_rot64_decode_aot,
        compile_fitq2_plain8_rot64_prefill_aot,
    )

    with pytest.raises(ValueError):
        compile_fitq2_plain8_rot64_decode_aot(input_features=4096, output_features=560)  # N % 64 != 0
    with pytest.raises(ValueError):
        compile_fitq2_plain8_rot64_decode_aot(input_features=4032, output_features=576)  # K % 128 != 0
    with pytest.raises(ValueError):
        compile_fitq2_plain8_rot64_decode_aot(input_features=4096, output_features=576, precision="a8", prerotated=True)
    with pytest.raises(ValueError):
        compile_fitq2_plain8_rot64_prefill_aot(input_features=4096, output_features=576, precision="a8", prerotated=True)
    with pytest.raises(ValueError):
        compile_fitq2_fq6_vision_aot(input_features=4304, output_features=1152, rot_in=128)  # 4304 % 128 != 0
    with pytest.raises(ValueError):
        compile_fitq2_fq6_vision_aot(input_features=1152, output_features=4300, rot_in=128)  # N % 16 != 0
    with pytest.raises(ValueError):
        compile_fitq2_fq6_vision_aot(input_features=1152, output_features=1152, rot_in=64)  # rot_in not in (16,128)


def test_fq6_rot64_geometry_cpu():
    from b12x.gemm.trellis_linear._fitq2_non128 import (
        Fitq2Fq6Rot64, fq6_rot64_scratch_bytes, fq6_vision_scratch_bytes,
    )

    for rows, k, n, phase, precision in (
        (0, 3072, 576, "decode", "a16"), (448, 3072, 560, "decode", "a16"),
        (448, 3008, 576, "decode", "a16"), (448, 3072, 576, "unknown", "a16"),
        (449, 3072, 576, "decode", "a16"), (449, 3072, 576, "decode", "a8"),
        (4096, 3072, 576, "prefill", "a4"),
    ):
        with pytest.raises(ValueError):
            fq6_rot64_scratch_bytes(rows, k, n, phase=phase, precision=precision)
        with pytest.raises(ValueError):
            Fitq2Fq6Rot64(k, n, rows, phase=phase, precision=precision)
    assert fq6_vision_scratch_bytes(448, 3072, 576, split_rows=64) == fq6_vision_scratch_bytes(448, 3072, 576)
    for phase, precision, rows, expected in (
        ("decode", "a16", 448, 7_913_472),
        ("decode", "a8", 1, 14_848),
        ("decode", "a8", 448, 6_580_224),
        ("prefill", "a16", 4096, 36_962_304),
        ("prefill", "a8", 4096, 24_772_608),
    ):
        assert fq6_rot64_scratch_bytes(rows, 3072, 576, phase=phase, precision=precision) == expected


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
def test_offline_aot_export_headers_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, header validation, and 0 STACK / 0 LOCAL spill audit."""
    code = rf"""
import subprocess
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import fitq2_non128 as fn

{_EXTRACT_CUBINS_SNIPPET}

describe_target({arch!r})
assert not torch.cuda.is_initialized()

def audit_res_usage(obj_path: Path, work_dir: Path):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no cubins in {{obj_path}}"
    rows = []
    for ci, cubin in enumerate(cubins):
        p = work_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        p.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(p)], text=True)
        fn_name = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                fn_name = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and fn_name is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((fn_name, int(vals["REG"]), int(vals.get("STACK", "0")),
                             int(vals.get("SHARED", "0")), int(vals.get("LOCAL", "0"))))
                fn_name = None
    assert rows, f"no kernel functions in {{obj_path}}"
    return rows

cases = [
    ("fq6_rot64_a8_exact", lambda: fn.compile_fitq2_fq6_rot64_aot(
        input_features=3072, output_features=576, max_rows=448, phase="decode", precision="a8")),
    ("fq6_rot64_a8_live", lambda: fn.compile_fitq2_fq6_rot64_aot(
        input_features=3072, output_features=576, max_rows=448, phase="decode", precision="a8", live_rows=True)),
    ("fq6_rot64_exact", lambda: fn.compile_fitq2_fq6_rot64_aot(
        input_features=3072, output_features=576, max_rows=448, phase="decode")),
    ("fq6_rot64_prefill_a16", lambda: fn.compile_fitq2_fq6_rot64_aot(
        input_features=3072, output_features=576, max_rows=4096, phase="prefill", precision="a16")),
    ("fq6_rot64_live", lambda: fn.compile_fitq2_fq6_rot64_aot(
        input_features=3072, output_features=576, max_rows=448, phase="decode", live_rows=True)),
    ("fq6_rot64_prefill", lambda: fn.compile_fitq2_fq6_rot64_aot(
        input_features=3072, output_features=576, max_rows=4096, phase="prefill", precision="a8")),
    ("kva_dec_a16", lambda: fn.compile_fitq2_plain8_rot64_decode_aot(
        input_features=4096, output_features=576, max_rows=64, precision="a16", output_dtype="bf16")),
    ("kva_dec_a16_live_prerot", lambda: fn.compile_fitq2_plain8_rot64_decode_aot(
        input_features=4096, output_features=576, max_rows=64, precision="a16", output_dtype="bf16",
        prerotated=True, live_rows=True)),
    ("kva_dec_a8_live", lambda: fn.compile_fitq2_plain8_rot64_decode_aot(
        input_features=4096, output_features=576, max_rows=64, precision="a8", output_dtype="bf16",
        live_rows=True)),
    ("kva_pre_a16", lambda: fn.compile_fitq2_plain8_rot64_prefill_aot(
        input_features=4096, output_features=576, max_rows=2048, precision="a16", output_dtype="bf16")),
    ("kva_pre_a8", lambda: fn.compile_fitq2_plain8_rot64_prefill_aot(
        input_features=4096, output_features=576, max_rows=2048, precision="a8", output_dtype="bf16")),
    ("vis_fc1_a8_bias", lambda: fn.compile_fitq2_fq6_vision_aot(
        input_features=1152, output_features=4304, rot_in=128, max_rows=4096, precision="a8",
        output_dtype="bf16", has_bias=True)),
    ("vis_fc2_a8_bias_live", lambda: fn.compile_fitq2_fq6_vision_aot(
        input_features=4304, output_features=1152, rot_in=16, max_rows=4096, precision="a8",
        output_dtype="bf16", has_bias=True, live_rows=True)),
    ("vis_fc2_a16_bias", lambda: fn.compile_fitq2_fq6_vision_aot(
        input_features=4304, output_features=1152, rot_in=16, max_rows=4096, precision="a16",
        output_dtype="bf16", has_bias=True)),
]

out_dir = Path({str(tmp_path)!r})
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(exist_ok=True)
for label, build in cases:
    with exportable_compilation():
        prog = build()
    prog.export_to_c(str(out_dir), label, label)
    validate_exported_header(prog, out_dir / f"{{label}}.h", label)
    res = audit_res_usage(out_dir / f"{{label}}.o", cubin_dir)
    for fn_name, reg, stk, smem, loc in res:
        print(f"RES {arch} {{label}} {{fn_name}} REG={{reg}} STACK={{stk}} SMEM={{smem}} LOCAL={{loc}}", flush=True)
        assert stk == 0, f"{arch} {{label}} {{fn_name}} STACK={{stk}} > 0"
        assert loc == 0, f"{arch} {{label}} {{fn_name}} LOCAL={{loc}} > 0"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"Offline AOT export failed ({arch}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    assert "RES " in proc.stdout


# ---------------------------------------------------------------------------
# 2. Class A GPU tests: plain8 (rot_in=128, rot_out=64)
# ---------------------------------------------------------------------------

@requires_sm12x
@pytest.mark.parametrize("k,n", [(128, 192), (1024, 320), (4096, 576)])
@pytest.mark.parametrize("precision", ["a16", "a8"])
@pytest.mark.parametrize("output_dtype", ["bf16", "f32"])
def test_plain8_rot64_decode_oracle_and_row_invariance(k, n, precision, output_dtype):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear._fitq2_non128 import plain8_rot64_decode_scratch_bytes
    from b12x.integration.cuteafd.fitq2_non128 import compile_fitq2_plain8_rot64_decode_aot

    rng = np.random.default_rng(1405 + k + n)
    max_rows = 64
    x, u8, s_row, payload, suh, svh = _make_plain8_case(rng, k, n, max_rows)
    exact_ref = _oracle_plain8_rot64(x, u8, s_row, suh, svh)

    prog = compile_fitq2_plain8_rot64_decode_aot(
        input_features=k, output_features=n, max_rows=max_rows,
        precision=precision, output_dtype=output_dtype,
    )
    prog_live = compile_fitq2_plain8_rot64_decode_aot(
        input_features=k, output_features=n, max_rows=max_rows,
        precision=precision, output_dtype=output_dtype, live_rows=True,
    )
    scratch = torch.empty(plain8_rot64_decode_scratch_bytes(max_rows, k, n, precision=precision),
                          device="cuda", dtype=torch.uint8)
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
    out = torch.empty((max_rows, n), device="cuda", dtype=out_dt)
    live_t = torch.zeros(1, device="cuda", dtype=torch.int32)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    with kernel_resolution_guard("plain8 rot64 decode compiled before launch"):
        # Reference at full bucket rows=64
        scratch.fill_(0xA5)
        out.fill_(float("nan"))
        prog.launch(x, payload, suh, svh, scratch, out, scalars=(max_rows, limit))
        torch.cuda.synchronize()
        ref64 = out.clone()

        cos, rel_l2, max_abs = _metrics(ref64, exact_ref)
        tol = 0.004 if precision == "a16" else 0.015
        assert cos > 0.9995 and rel_l2 < tol, (precision, output_dtype, cos, rel_l2, max_abs)

        # Strict bitwise row invariance across all representative decode row counts
        for rows in (1, 2, 7, 8, 9, 16, 17, 32, 33, 48, 49, 64):
            scratch.fill_(0xA5)
            out.fill_(float("nan"))
            prog.launch(x, payload, suh, svh, scratch, out, scalars=(rows, limit))
            torch.cuda.synchronize()
            assert torch.equal(_bits(out[:rows]), _bits(ref64[:rows])), (precision, rows)
            assert torch.isnan(out[rows:]).all(), (precision, rows)

        # live_rows sentinel guard, clamping, and bitwise identity
        for bucket in (1, 8, 16, 32, 64):
            for live in sorted({-3, 0, 1, bucket // 2, bucket - 1, bucket, bucket + 12}):
                clamped = max(0, min(live, bucket))
                live_t.fill_(live)
                scratch.fill_(0xA5)
                out.fill_(float("nan"))
                prog_live.launch(x, payload, suh, svh, scratch, out, live_t, scalars=(bucket, limit))
                torch.cuda.synchronize()
                if clamped > 0:
                    assert torch.equal(_bits(out[:clamped]), _bits(ref64[:clamped])), (precision, bucket, live)
                assert torch.isnan(out[clamped:]).all(), (precision, bucket, live)


@requires_sm12x
def test_plain8_rot64_decode_prerotated_matches_standalone_bitwise():
    """Shared ``q_a_proj``/``kv_a_proj_with_mqa`` H128 input matches standalone bit-for-bit."""
    from b12x.gemm.trellis_linear._fitq2_non128 import plain8_rot64_decode_scratch_bytes
    from b12x.integration.cuteafd.fitq2_non128 import compile_fitq2_plain8_rot64_decode_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    k, n, max_rows = 4096, 576, 64
    rng = np.random.default_rng(777)
    x, _, _, payload, suh, svh = _make_plain8_case(rng, k, n, max_rows)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    inp = compile_trellis_input_aot(features=k, input_dtype="bf16", max_rows=max_rows,
                                    output_dtype="bf16", fitq2_order=True)
    standalone = compile_fitq2_plain8_rot64_decode_aot(
        input_features=k, output_features=n, max_rows=max_rows, precision="a16", output_dtype="bf16")
    prerot = compile_fitq2_plain8_rot64_decode_aot(
        input_features=k, output_features=n, max_rows=max_rows, precision="a16", output_dtype="bf16",
        prerotated=True, live_rows=True)

    rotated = torch.empty((max_rows, k), device="cuda", dtype=torch.bfloat16)
    blocks = torch.empty(k // 128, device="cuda", dtype=torch.float16)
    sc_s = torch.empty(plain8_rot64_decode_scratch_bytes(max_rows, k, n, precision="a16", prerotated=False),
                       device="cuda", dtype=torch.uint8)
    sc_p = torch.empty(plain8_rot64_decode_scratch_bytes(max_rows, k, n, precision="a16", prerotated=True),
                       device="cuda", dtype=torch.uint8)
    out_s = torch.empty((max_rows, n), device="cuda", dtype=torch.bfloat16)
    out_p = torch.empty((max_rows, n), device="cuda", dtype=torch.bfloat16)
    live_t = torch.zeros(1, device="cuda", dtype=torch.int32)

    for rows in (1, 13, 32, 64):
        out_s.fill_(float("nan"))
        out_p.fill_(float("nan"))
        standalone.launch(x, payload, suh, svh, sc_s, out_s, scalars=(rows, limit))
        inp.launch(x, suh, rotated, blocks, scalars=(rows, limit))
        live_t.fill_(rows)
        prerot.launch(rotated, payload, svh, sc_p, out_p, live_t, scalars=(max_rows, limit))
        torch.cuda.synchronize()
        assert torch.equal(_bits(out_p[:rows]), _bits(out_s[:rows])), rows
        assert torch.isnan(out_p[rows:]).all(), rows


@requires_sm12x
@pytest.mark.parametrize("precision", ["a16", "a8"])
@pytest.mark.parametrize("output_dtype", ["bf16", "f32"])
def test_plain8_rot64_prefill_oracle_and_routes(precision, output_dtype):
    """Covers sk=4 (m=17,64,256), sk=2 (m=512), and sk=1 fused SMEM H64 epilogue (m=1024,2048)."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear._fitq2_non128 import plain8_rot64_prefill_scratch_bytes
    from b12x.integration.cuteafd.fitq2_non128 import compile_fitq2_plain8_rot64_prefill_aot

    k, n, max_rows = 4096, 576, 2048
    rng = np.random.default_rng(2405)
    x, u8, s_row, payload, suh, svh = _make_plain8_case(rng, k, n, max_rows)
    exact_all = _oracle_plain8_rot64(x, u8, s_row, suh, svh)

    prog = compile_fitq2_plain8_rot64_prefill_aot(
        input_features=k, output_features=n, max_rows=max_rows,
        precision=precision, output_dtype=output_dtype,
    )
    scratch = torch.empty(plain8_rot64_prefill_scratch_bytes(max_rows, k, n, precision=precision),
                          device="cuda", dtype=torch.uint8)
    out_dt = torch.bfloat16 if output_dtype == "bf16" else torch.float32
    out = torch.empty((max_rows, n), device="cuda", dtype=out_dt)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    tol = 0.004 if precision == "a16" else 0.015

    with kernel_resolution_guard("plain8 rot64 prefill compiled before launch"):
        for rows in (1, 17, 64, 129, 256, 512, 1024, 2048):
            out.fill_(float("nan"))
            prog.launch(x, payload, suh, svh, scratch, out, scalars=(rows, limit))
            torch.cuda.synchronize()
            cos, rel_l2, max_abs = _metrics(out[:rows], exact_all[:rows])
            assert cos > 0.9995 and rel_l2 < tol, (precision, output_dtype, rows, cos, rel_l2, max_abs)
            assert torch.isnan(out[rows:]).all(), rows


# ---------------------------------------------------------------------------
# 3. Class B GPU tests: fq6 vision (rot_in=16|128, rot_out=1)
# ---------------------------------------------------------------------------

VISION_SHAPES = (
    # Tiny edge cases (including prime tile count 17 = 272/16)
    (272, 16, 16),
    (128, 48, 128),
    # Real Ling-3.3-flash qwen3_moe_vit + linear_proj shapes
    (1152, 3456, 128),   # attn.qkv
    (1152, 1152, 128),   # attn.proj
    (1152, 4304, 128),   # mlp.linear_fc1 (N = 269 * 16!)
    (4304, 1152, 16),    # mlp.linear_fc2 (K = 269 * 16, rot_in = 16!)
    (4608, 4096, 128),   # linear_proj.0
    (4096, 4096, 128),   # linear_proj.2
)


@requires_sm12x
@pytest.mark.parametrize("k,n,rot_in", VISION_SHAPES)
@pytest.mark.parametrize("precision", ["a16", "a8"])
def test_fq6_vision_oracle_all_ling33_shapes(k, n, rot_in, precision):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear._fitq2_non128 import fq6_vision_scratch_bytes
    from b12x.integration.cuteafd.fitq2_non128 import compile_fitq2_fq6_vision_aot

    max_rows = 1024
    rng = np.random.default_rng(3405 + k + n + rot_in)
    x, streams, s_row, payload, suh, bias = _make_fq6_case(rng, k, n, max_rows, include_max_tile=True)
    exact_bias = _oracle_fq6_vision(x, streams, s_row, suh, rot_in, bias=bias)
    exact_nobias = _oracle_fq6_vision(x, streams, s_row, suh, rot_in, bias=None)

    prog_b = compile_fitq2_fq6_vision_aot(
        input_features=k, output_features=n, rot_in=rot_in, max_rows=max_rows,
        precision=precision, output_dtype="bf16", has_bias=True,
    )
    prog_nb = compile_fitq2_fq6_vision_aot(
        input_features=k, output_features=n, rot_in=rot_in, max_rows=max_rows,
        precision=precision, output_dtype="f32", has_bias=False,
    )
    scratch = torch.empty(fq6_vision_scratch_bytes(max_rows, k, n, precision=precision),
                          device="cuda", dtype=torch.uint8)
    out_bf16 = torch.empty((max_rows, n), device="cuda", dtype=torch.bfloat16)
    out_f32 = torch.empty((max_rows, n), device="cuda", dtype=torch.float32)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    tol = 0.005 if precision == "a16" else 0.02

    with kernel_resolution_guard("fq6 vision compiled before launch"):
        for rows in (1, 17, 64, 129, 256, 512, 1024):
            out_bf16.fill_(float("nan"))
            prog_b.launch(x, suh, payload, bias, scratch, out_bf16, scalars=(rows, limit))
            out_f32.fill_(float("nan"))
            prog_nb.launch(x, suh, payload, scratch, out_f32, scalars=(rows, limit))
            torch.cuda.synchronize()
            cos_b, rel_b, max_b = _metrics(out_bf16[:rows], exact_bias[:rows])
            cos_n, rel_n, max_n = _metrics(out_f32[:rows], exact_nobias[:rows])
            assert cos_b > 0.999 and rel_b < tol, (k, n, rot_in, precision, rows, cos_b, rel_b, max_b)
            assert cos_n > 0.999 and rel_n < tol, (k, n, rot_in, precision, rows, cos_n, rel_n, max_n)
            assert torch.isnan(out_bf16[rows:]).all() and torch.isnan(out_f32[rows:]).all()


# ---------------------------------------------------------------------------
# 4. CUDA Graph capture/replay + live_rows dynamic update under frozen resolution
# ---------------------------------------------------------------------------

@requires_sm12x
def test_cuda_graph_capture_and_replay_both_classes():
    """Proves fixed workspace, stable addresses, zero dynamic compile, and live_rows replay."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear._fitq2_non128 import (
        fq6_vision_scratch_bytes,
        plain8_rot64_decode_scratch_bytes,
    )
    from b12x.integration.cuteafd.fitq2_non128 import (
        compile_fitq2_fq6_vision_aot,
        compile_fitq2_plain8_rot64_decode_aot,
    )

    rng = np.random.default_rng(9999)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    # Class A: kv_a decode A16 & A8 with live_rows
    k_a, n_a, cap_a = 4096, 576, 64
    x_a, u8_a, srow_a, pay_a, suh_a, svh_a = _make_plain8_case(rng, k_a, n_a, cap_a)
    want_a = _oracle_plain8_rot64(x_a, u8_a, srow_a, suh_a, svh_a)
    prog_a = compile_fitq2_plain8_rot64_decode_aot(
        input_features=k_a, output_features=n_a, max_rows=cap_a,
        precision="a16", output_dtype="bf16", live_rows=True,
    )
    sc_a = torch.empty(plain8_rot64_decode_scratch_bytes(cap_a, k_a, n_a, precision="a16"),
                       device="cuda", dtype=torch.uint8)
    out_a = torch.empty((cap_a, n_a), device="cuda", dtype=torch.bfloat16)
    live_a = torch.tensor([16], device="cuda", dtype=torch.int32)

    # Class B: linear_fc2 (rot_in=16, K=4304, N=1152) A8 with bias & live_rows
    k_b, n_b, cap_b = 4304, 1152, 512
    x_b, st_b, srow_b, pay_b, suh_b, bias_b = _make_fq6_case(rng, k_b, n_b, cap_b)
    want_b = _oracle_fq6_vision(x_b, st_b, srow_b, suh_b, rot_in=16, bias=bias_b)
    prog_b = compile_fitq2_fq6_vision_aot(
        input_features=k_b, output_features=n_b, rot_in=16, max_rows=cap_b,
        precision="a8", output_dtype="bf16", has_bias=True, live_rows=True,
    )
    sc_b = torch.empty(fq6_vision_scratch_bytes(cap_b, k_b, n_b, precision="a8"),
                       device="cuda", dtype=torch.uint8)
    out_b = torch.empty((cap_b, n_b), device="cuda", dtype=torch.bfloat16)
    live_b = torch.tensor([128], device="cuda", dtype=torch.int32)

    # Warmup outside capture
    prog_a.launch(x_a, pay_a, suh_a, svh_a, sc_a, out_a, live_a, scalars=(cap_a, limit))
    prog_b.launch(x_b, suh_b, pay_b, bias_b, sc_b, out_b, live_b, scalars=(cap_b, limit))
    torch.cuda.synchronize()

    with kernel_resolution_guard("no compilation during capture or replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_a.launch(x_a, pay_a, suh_a, svh_a, sc_a, out_a, live_a, scalars=(cap_a, limit))
            prog_b.launch(x_b, suh_b, pay_b, bias_b, sc_b, out_b, live_b, scalars=(cap_b, limit))

        for la, lb in ((0, 0), (1, 17), (13, 256), (64, 512)):
            out_a.fill_(float("nan"))
            out_b.fill_(float("nan"))
            live_a.fill_(la)
            live_b.fill_(lb)
            graph.replay()
            torch.cuda.synchronize()
            if la > 0:
                cos_a, rel_a, _ = _metrics(out_a[:la], want_a[:la])
                assert cos_a > 0.9999 and rel_a < 0.004
            assert torch.isnan(out_a[la:]).all()
            if lb > 0:
                cos_b, rel_b, _ = _metrics(out_b[:lb], want_b[:lb])
                assert cos_b > 0.999 and rel_b < 0.02
            assert torch.isnan(out_b[lb:]).all()


# ---------------------------------------------------------------------------
# 5. Real stock fitq v2.0.1 + reader2 fixture verification (from #1404)
# ---------------------------------------------------------------------------

@requires_sm12x
def test_stock_fitq201_reader2_fixture_if_present():
    """Verify tolerance-bounded forward accuracy against stock ``fitq v2.0.1`` + ``reader2`` fixture tensors.

    Checks BF16-MMA (A16: ``rel_l2 < 0.004``) and dynamic INT8-IMMA (A8: ``rel_l2 < 0.015/0.02``)
    forward parity against FP64 matmuls using ``reader2``-decoded weights (distinct from bitwise
    row-invariance checks in ``test_plain8_rot64_decode_oracle_and_row_invariance``), and explicitly
    asserts that all expected ``#1404`` fixture forms are exercised with no silent skips.
    """
    fixture_dir = os.environ.get("FITQ2_DECODED_FIXTURE")
    if not fixture_dir:
        cuteafd_root = os.environ.get("CUTEAFD_SOURCE_ROOT")
        if cuteafd_root:
            cand = Path(cuteafd_root) / "rust/crates/cuteafd-loader-io/tests/fixtures/fitq2_decoded"
            if cand.is_dir():
                fixture_dir = str(cand)
    if not fixture_dir or not Path(fixture_dir).is_dir():
        pytest.skip("FITQ2_DECODED_FIXTURE not supplied")

    from safetensors.torch import load_file
    from b12x.gemm.trellis_linear._fitq2_non128 import (
        fq6_vision_scratch_bytes,
        plain8_rot64_decode_scratch_bytes,
        stage_fq6_input_major_payload,
        stage_plain8_n64_payload,
    )
    from b12x.integration.cuteafd.fitq2_non128 import (
        compile_fitq2_fq6_vision_aot,
        compile_fitq2_plain8_rot64_decode_aot,
    )

    root = Path(fixture_dir)
    manifest = json.loads((root / "fitq_manifest.json").read_text())["tensors"]
    packed = load_file(str(root / "model.safetensors"))
    decoded = load_file(str(root / "decoded_fp32.safetensors"))
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    rng = np.random.default_rng(201)

    def unpack_signs(bits_t: torch.Tensor, length: int) -> torch.Tensor:
        raw = bits_t.view(torch.uint8).cpu().numpy()
        vals = np.array([-1.0 if ((raw[i // 8] >> (i % 8)) & 1) else 1.0 for i in range(length)], dtype=np.float16)
        return torch.from_numpy(vals).cuda()

    exercised_forms: set[tuple[str, int, int]] = set()
    exercised_tensors: list[str] = []

    for name, entry in manifest.items():
        if entry["kind"] == "signs":
            continue
        n, k = entry["shape"]
        rot_in = int(entry["rot_in"])
        rot_out = int(entry["rot_out"])
        w_reader2 = decoded[name].double()  # [N, K] from stock fitq v2.0.1 reader2!
        suh = unpack_signs(packed[manifest[entry["sign_in"]]["parts"]["bits"]], k)
        s_row = packed[entry["parts"]["s_row"]].float().cpu().numpy()
        rows = 32
        x = torch.tensor(rng.normal(0.0, 0.1, (rows, k)), device="cuda", dtype=torch.bfloat16)
        want = x.cpu().double() @ w_reader2.T

        if entry["kind"] == "plain8":
            assert (rot_in, rot_out) == (128, 64), (name, rot_in, rot_out)
            u8 = packed[entry["parts"]["u8"]].view(torch.uint8).reshape(n, k).cpu().numpy()
            svh = unpack_signs(packed[entry["parts"]["out_signs"]], n)
            payload = torch.frombuffer(bytearray(stage_plain8_n64_payload(u8, s_row)), dtype=torch.uint8).cuda()
            # Tolerance-bounded forward accuracy (not bitwise equality: BF16 MMA / INT8 IMMA rounding).
            for prec, tol in (("a16", 0.004), ("a8", 0.015)):
                prog = compile_fitq2_plain8_rot64_decode_aot(
                    input_features=k, output_features=n, max_rows=64, precision=prec, output_dtype="f32")
                sc = torch.empty(plain8_rot64_decode_scratch_bytes(64, k, n, precision=prec),
                                 device="cuda", dtype=torch.uint8)
                out = torch.empty((64, n), device="cuda", dtype=torch.float32)
                prog.launch(x, payload, suh, svh, sc, out, scalars=(rows, limit))
                torch.cuda.synchronize()
                cos, rel, mx = _metrics(out[:rows], want)
                assert cos > 0.9995 and rel < tol, (
                    f"{name} ({prec}) exceeded tolerance: cos={cos:.6f}, rel_l2={rel:.6f} (tol={tol}), max_abs={mx:.6f}"
                )
            exercised_forms.add(("plain8", rot_in, rot_out))
            exercised_tensors.append(name)
        elif entry["kind"] == "packed" and entry["code"] == "fq6":
            assert rot_in in (16, 128) and rot_out == 1, (name, rot_in, rot_out)
            streams = packed[entry["parts"]["streams"]].view(torch.uint32).reshape(k // 16, n // 16, 48).cpu().numpy()
            payload = torch.frombuffer(bytearray(stage_fq6_input_major_payload(streams, s_row)), dtype=torch.uint8).cuda()
            # Tolerance-bounded forward accuracy (not bitwise equality: BF16 MMA / INT8 IMMA rounding).
            for prec, tol in (("a16", 0.004), ("a8", 0.02)):
                prog = compile_fitq2_fq6_vision_aot(
                    input_features=k, output_features=n, rot_in=rot_in, max_rows=64, precision=prec, output_dtype="f32")
                sc = torch.empty(fq6_vision_scratch_bytes(64, k, n, precision=prec),
                                 device="cuda", dtype=torch.uint8)
                out = torch.empty((64, n), device="cuda", dtype=torch.float32)
                prog.launch(x, suh, payload, sc, out, scalars=(rows, limit))
                torch.cuda.synchronize()
                cos, rel, mx = _metrics(out[:rows], want)
                assert cos > 0.999 and rel < tol, (
                    f"{name} (rot_in={rot_in}, {prec}) exceeded tolerance: "
                    f"cos={cos:.6f}, rel_l2={rel:.6f} (tol={tol}), max_abs={mx:.6f}"
                )
            exercised_forms.add(("fq6", rot_in, rot_out))
            exercised_tensors.append(name)
        else:
            raise AssertionError(f"Unhandled fixture weight entry {name!r}: {entry!r}")

    expected_forms = {
        ("plain8", 128, 64),
        ("fq6", 128, 1),
        ("fq6", 16, 1),
    }
    assert expected_forms.issubset(exercised_forms), (
        f"Expected #1404 fixture forms {sorted(expected_forms)} were not all exercised; "
        f"got {sorted(exercised_forms)} across tensors {exercised_tensors}"
    )
    assert len(exercised_tensors) >= 4, (
        f"Expected at least 4 #1404 fixture weight tensors to be verified, got {exercised_tensors}"
    )


@requires_sm12x
@pytest.mark.parametrize(("phase", "precision"), [("decode", "a16"), ("decode", "a8"), ("prefill", "a16"), ("prefill", "a8")])
def test_fq6_rot64(phase, precision):
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear._fitq2_non128 import fq6_rot64_scratch_bytes
    from b12x.integration.cuteafd.fitq2_non128 import compile_fitq2_fq6_rot64_aot

    k, n, cap = 3072, 576, 448 if phase == "decode" else 1024
    rng = np.random.default_rng(1708)
    x, streams, scales, payload, suh, _ = _make_fq6_case(rng, k, n, cap, include_max_tile=True)
    svh = torch.tensor(rng.choice([-1., 1.], n), dtype=torch.float16, device="cuda")
    raw = _oracle_fq6_vision(x, streams, scales, suh, 128)
    want = (raw.reshape(-1, 64) @ hrot.hadamard(64)).reshape(cap, n) * svh.cpu().double()
    params = dict(input_features=k, output_features=n, max_rows=cap, phase=phase, precision=precision)
    exact = compile_fitq2_fq6_rot64_aot(**params)
    scratch = torch.empty(fq6_rot64_scratch_bytes(cap, k, n, phase=phase, precision=precision), device="cuda", dtype=torch.uint8)
    out = torch.empty((cap, n), dtype=torch.bfloat16, device="cuda")
    args = x, payload, suh, svh, scratch, out
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    for rows in (1, 65, 257, cap) if phase == "prefill" else (cap,):
        out.fill_(float("nan"))
        exact.launch(*args, scalars=(rows, limit))
        cos, rel, _ = _metrics(out[:rows], want[:rows])
        assert cos > 0.999 and rel < (0.005 if precision == "a16" else 0.02)
        assert torch.isnan(out[rows:]).all()
    if phase == "prefill":
        return
    if precision == "a8":
        # The FP64 quality bound alone would also accept a silent A16 fallback.
        # Reconstruct H128 and quantize each block independently in the oracle.
        rotated = (x.cpu().double() * suh.cpu().double()).reshape(-1, 128) @ hrot.hadamard(128)
        scale = rotated.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127
        dequant = (rotated / scale).round() * scale
        weights = ref.rotated(streams, torch.from_numpy(scales), "fq6", (n, k)).double()
        linear = dequant.reshape(cap, k) @ weights.T
        quantized = (linear.reshape(-1, 64) @ hrot.hadamard(64)).reshape(cap, n) * svh.cpu().double()
        assert _metrics(out, quantized)[1] < 0.003
    expected = _bits(out).clone()
    for cta_limit in (170 * 4, 188 * 4):
        out.fill_(float("nan"))
        exact.launch(*args, scalars=(cap, cta_limit))
        assert torch.equal(_bits(out), expected), cta_limit
    live = torch.tensor([cap], dtype=torch.int32, device="cuda")
    masked = compile_fitq2_fq6_rot64_aot(**params, live_rows=True)
    masked.launch(*args, live, scalars=(cap, limit))
    torch.cuda.synchronize()
    with kernel_resolution_guard("fq6 rot64 replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            masked.launch(*args, live, scalars=(cap, limit))
        for count in range(cap + 1):
            live.fill_(count)
            for replay in (False, True):
                out.fill_(float("nan"))
                scratch.fill_(0xA5)
                if replay:
                    graph.replay()
                elif count:
                    exact.launch(*args, scalars=(count, limit))
                assert torch.equal(_bits(out[:count]), expected[:count]), (count, replay)
                assert torch.isnan(out[count:]).all(), (count, replay)
