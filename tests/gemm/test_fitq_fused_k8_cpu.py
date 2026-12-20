"""CPU guards for FITQ 2.0 ``fitq_plain8`` on the fused K8 program and the GLM Flash K8 routes."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]
GLMF_K8 = (
    (4096, 4096, 1), (4096, 4096, 2), (4096, 1536, 1), (4096, 512, 1), (1536, 8192, 1),
    (8192, 4096, 2), (4096, 1024, 1), (1024, 4096, 2), (4096, 6144, 1), (6144, 4096, 2),
)


def test_fused_geometry_admits_plain8_only():
    from b12x.integration.cuteafd.trellis_linear import fused_geometry

    g = fused_geometry(4096, 512, bits=8, codebook="fitq_plain8")
    assert g["codebook"] == "fitq_plain8" and g["fused_transform"] is True
    for codebook in ("fitq_t4", "fitq_q4k6"):
        with pytest.raises(ValueError, match="fitq_plain8"):
            fused_geometry(4096, 512, bits=8, codebook=codebook)
    for codebook, bits in (("fitq_t4", 4), ("fitq_q4k6", 6), ("fitq_plain8", 6)):
        with pytest.raises(ValueError):
            fused_geometry(4096, 512, bits=bits, codebook=codebook)


def test_fused_engine_applies_row_scales_in_the_egress():
    from b12x.gemm.trellis_linear._fused_k8 import FusedK8TrellisDecode
    from b12x.integration.cuteafd.trellis_linear import fused_geometry

    for side in (1, 2):
        raw = FusedK8TrellisDecode(fused_geometry(1024, 4096, codebook="fitq_plain8", sharded_side=side,
                                                  output_dtype="raw_f32"))
        assert raw.fitq == "fitq_plain8" and raw.codec == "fitq_plain8"
        # FITQ 2.0 epilogue (#1030 option C): a lane stores outputs 4c .. 4c+3 per n16 tile; MCG/MUL1 keep 2c, 2c+1.
        assert raw.lane_cols == 4
        # splits == 1 raw F32 still runs the egress, which applies the row scales.
        assert raw.splits == 1 and not raw.direct_raw_f32
        assert raw.row_scale_offset == 1024 * 4096
        assert raw.output_unit_bits == 0x3F800000
        mcg = FusedK8TrellisDecode(fused_geometry(1024, 4096, codebook="mcg", sharded_side=side,
                                                  output_dtype="raw_f32"))
        assert mcg.fitq is None and mcg.codec is False and mcg.direct_raw_f32 and mcg.lane_cols == 2


def test_glmf_k8_routes_and_live_programs():
    from b12x.gemm.trellis_linear._glmf_k8 import GlmfK8Decode, is_glmf_k8_mcg
    from b12x.gemm.trellis_linear._native import decode_route_thresholds, live_rows_unsupported
    from b12x.integration.cuteafd.trellis_linear import geometry

    for k, n, side in GLMF_K8:
        common = dict(sharded_side=side, rotation_count=1, max_rows=64, input_dtype="bf16")
        fitq = geometry(k, n, bits=8, codebook="fitq_plain8", **common)
        mcg = geometry(k, n, bits=8, codebook="mcg", **common)
        mul1 = geometry(k, n, bits=8, codebook="mul1", **common)
        assert is_glmf_k8_mcg(mul1) and GlmfK8Decode(mul1).codec is True
        assert not is_glmf_k8_mcg({**mul1, "rotation_count": 2})
        assert is_glmf_k8_mcg(fitq) and is_glmf_k8_mcg(mcg)
        assert GlmfK8Decode(fitq).codec == "fitq_plain8" and GlmfK8Decode(fitq).lane_cols == 4
        assert GlmfK8Decode(mcg).codec is False and GlmfK8Decode(mcg).lane_cols == 2
        # Same routing as MCG/MUL1: the GLM Flash K8 decode routes and the fused live program.
        assert decode_route_thresholds(fitq) == decode_route_thresholds(mcg) == (8, 16, 32, 48)
        assert live_rows_unsupported(fitq) == live_rows_unsupported(mcg)
        assert "fused K8 live program" in live_rows_unsupported(fitq)
        for codebook, bits in (("fitq_t4", 4), ("fitq_q4k6", 6)):
            assert not is_glmf_k8_mcg(geometry(k, n, bits=bits, codebook=codebook, **common))
    # Other FITQ K8 shapes keep their unfused live programs.
    generic = geometry(1152, 256, bits=8, codebook="fitq_plain8", rotation_count=1, max_rows=64, input_dtype="bf16")
    assert not is_glmf_k8_mcg(generic) and live_rows_unsupported(generic) is None


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_fused_plain8_offline_export(tmp_path: Path, arch: str):
    """Offline AOT export: payload operand carries the row scales; ABI matches MCG/MUL1."""
    code = f"""
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
describe_target({120 if arch == "sm120" else 121})
from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot, compile_trellis_linear_fused_aot

out = Path({str(tmp_path)!r})
for index, (k, n, side, odt, live, args) in enumerate((
        (4096, 512, 1, "bf16", False, 9), (4096, 512, 1, "bf16", True, 10),
        (1024, 4096, 2, "raw_f32", False, 8), (1024, 4096, 2, "raw_f32", True, 9),
        (6144, 4096, 2, "f32", False, 9))):
    with exportable_compilation():
        fitq = compile_trellis_linear_fused_aot(input_features=k, output_features=n, bits=8, codebook="fitq_plain8",
                                                sharded_side=side, max_rows=64, output_dtype=odt, live_rows=live)
        mcg = compile_trellis_linear_fused_aot(input_features=k, output_features=n, bits=8, codebook="mcg",
                                               sharded_side=side, max_rows=64, output_dtype=odt, live_rows=live)
    names = [o.name for o in fitq.operands]
    assert names == [o.name for o in mcg.operands], names
    payload = {{o.name: o for o in fitq.operands}}["payload"]
    assert payload.shape == f"[{{k * n + 2 * n}}]", payload.shape
    assert {{o.name: o for o in mcg.operands}}["payload"].shape == f"[{{k * n}}]"
    assert fitq.geometry["codebook"] == "fitq_plain8" and fitq.geometry["decode_route_thresholds"] == []
    assert fitq.geometry.get("live_rows", False) == live
    stem = f"fitq{{index}}"
    fitq.export_to_c(str(out), stem, "cuteafd_" + stem)
    assert validate_exported_header(fitq, out / f"{{stem}}.h", "cuteafd_" + stem)["argument_count"] == args
with exportable_compilation():
    core = compile_trellis_linear_aot(input_features=4096, output_features=512, bits=8, codebook="fitq_plain8",
                                      rotation_count=1, max_rows=64, input_dtype="bf16")
assert core.geometry["decode_route_thresholds"] == [8, 16, 32, 48]
try:
    with exportable_compilation():
        compile_trellis_linear_aot(input_features=4096, output_features=512, bits=8, codebook="fitq_plain8",
                                   rotation_count=1, max_rows=64, input_dtype="bf16", live_rows=True)
except ValueError as error:
    assert "fused K8 live program" in str(error)
else:
    raise AssertionError("GLM Flash FITQ K8 shapes have no unfused live program")
assert not torch.cuda.is_initialized()
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                            timeout=900)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


@pytest.mark.parametrize("arch", [120, 121])
def test_fp32_srow_offline_export(tmp_path: Path, arch: int):
    """Exercise native FP32 fused, A16 prefill/decode, and A8 programs without a GPU."""
    code = f"""
from b12x._lib.aot_target import describe_target
describe_target({arch})
from b12x.integration.cuteafd import exportable_compilation
from b12x.integration.cuteafd import trellis_linear as tl

k, n = 1152, 256
with exportable_compilation():
    for build, bits, codebook, rows in (
        (tl.compile_trellis_linear_aot, 6, "fitq_q4k6", 256),
        (tl.compile_trellis_linear_fused_aot, 8, "fitq_plain8", 64),
        (tl.compile_trellis_linear_a8_aot, 4, "fitq_t4", 256),
        (tl.compile_trellis_linear_h128_a8_aot, 6, "fitq_q4k6", 256),
        (tl.compile_trellis_linear_a8_prequant_aot, 8, "fitq_plain8", 256),
        (tl.compile_trellis_linear_aot, 10345, "fitq_q3k4p5", 256),
        (tl.compile_trellis_linear_h128_a8_aot, 1035, "fitq_q3k5", 256),
        (tl.compile_trellis_linear_a8_prequant_aot, 10355, "fitq_q3k5p5", 256),
    ):
        program = build(input_features=k, output_features=n, bits=bits, codebook=codebook,
                        input_dtype="bf16", fitq_srow_bytes=4, max_rows=rows)
        assert program.geometry["fitq_srow_bytes"] == 4
        payload = next(o for o in program.operands if o.name == "payload")
        tile_bytes = {{10345: 144, 1035: 160, 10355: 176}}.get(bits, 32 * bits)
        assert payload.shape == f"[{{k * n // 256 * tile_bytes + 4 * n}}]"
        stem = build.__name__ + "_" + codebook
        program.export_to_c({str(tmp_path)!r}, stem, "cuteafd_" + stem)
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                            timeout=900)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def test_live_128_only_for_fitq_decode():
    from b12x.gemm.trellis_linear._fitq import FITQ_BITS
    from b12x.gemm.trellis_linear._native import live_rows_unsupported
    from b12x.integration.cuteafd.trellis_linear import geometry

    for codebook, bits in {**FITQ_BITS, "mcg": 6, "mul1": 8}.items():
        limit = 128 if codebook in FITQ_BITS else 64
        for groups in (1, 4):
            g = geometry(1152, 256, codebook=codebook, bits=bits, max_rows=limit, groups=groups)
            assert live_rows_unsupported(g) is None
            reason = live_rows_unsupported(dict(g, max_rows=limit + 1))
            assert f"max_rows <= {limit}" in reason
