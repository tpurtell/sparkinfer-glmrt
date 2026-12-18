"""CPU offline AOT contract + real Blackwell GPU parity/invariance/Int64 tests for NemoChonk M3-AOT.

Validates every additive AOT program in ``b12x.integration.cuteafd.nemochonk_attn``:
- CPU offline compile, C header ABI verification (``export_to_c`` + ``validate_exported_header``),
  and ``cuobjdump --dump-resource-usage`` zero-spill verification (``STACK=0, LOCAL=0``) on both
  ``sm120`` and ``sm121`` for all Nano-95B and Flash-422B shapes (decode ``m64``/``m128`` + prefill).
- Fail-closed argument & scalar validation rejections.
- Real Blackwell GPU parity of every AOT program (launched strictly via ``AotProgram.launch``)
  against M2-C PyTorch APIs (``wide_residual``, ``dsa_indexer``, ``sparse_mqa``) AND the
  authoritative ``families.nemochonk.ops`` reference.
- Strict ``m64 == m128`` bitwise invariance across live row counts ``(1, 4, 17, 64)`` under
  ``live_rows=True`` with poisoned OOB tails, plus ``live_rows=0`` and ``rows=0`` no-op safety
  and ``live_rows=128`` on ``m128``.
- Exhaustive all-65,536 BF16 bit-exact validation of ``compile_nemochonk_clamped_relu2_aot``.
- Full-chain CUDA graph capture/replay under ``kernel_resolution_guard("frozen")`` with zero
  replay allocation.
- Big-PID ``Int64`` overflow tests past ``2^31 / stride`` AND ``> 8 GiB`` offset on FP8/BF16 KV
  write, Indexer K write, Indexer score+topk (decode & prefill), and Sparse MQA (FP8 & BF16).
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import dsa_indexer, sparse_mqa
from b12x.integration import cuteafd
from b12x.integration.cuteafd import (
    NEMOCHONK_FLASH,
    NEMOCHONK_FLASH_ATTN,
    NEMOCHONK_NANO,
    NEMOCHONK_NANO_ATTN,
    NemoChonkAttnGeometry,
    compile_nemochonk_add_rmsnorm_aot,
    compile_nemochonk_clamped_relu2_aot,
    compile_nemochonk_index_k_write_aot,
    compile_nemochonk_index_q_quant_aot,
    compile_nemochonk_index_topk_aot,
    compile_nemochonk_kv_cache_write_aot,
    compile_nemochonk_layernorm_bf16_aot,
    compile_nemochonk_sparse_mqa_aot,
    compile_nemochonk_wide_residual_read_norm_aot,
    compile_nemochonk_wide_residual_write_aot,
    compile_nemochonk_wide_residual_write_read_norm_aot,
    nemochonk_index_topk_scratch_bytes,
    nemochonk_sparse_mqa_scratch_bytes,
)
from b12x.integration.cuteafd import nemochonk_attn
from b12x.norm import wide_residual
from b12x.preparation import PreparationSession, PreparedCall

ROOT = Path(__file__).resolve().parents[2]
_LOGGED_REF_PATH: str | None = None

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not sparse_mqa.is_supported()
    or not wide_residual.is_supported(),
    reason="requires SM120/SM121 CUDA and CuTe DSL",
)


# ---------------------------------------------------------------------------
# Authoritative reference loader (no hardcoded user paths; fails closed)
# ---------------------------------------------------------------------------


def _candidate_ref_dirs() -> list[Path]:
    cands: list[Path] = []
    for env_key in ("NEMOCHONK_REF_ROOT", "CUTEAFD_PYTHON_PATH"):
        raw = os.environ.get(env_key)
        if raw:
            for item in raw.split(os.pathsep):
                if not item:
                    continue
                p = Path(item)
                cands.append(p)
                cands.append(p / "reference")
    if not os.environ.get("NEMOCHONK_REF_ROOT"):
        cands.extend(
            [
                Path("/workspace/cuteafd/python/reference"),
                ROOT.parent / "cuteafd" / "python" / "reference",
                ROOT.parent.parent / "cuteafd" / "python" / "reference",
                ROOT.parent / "main" / "python" / "reference",
            ]
        )
    return cands


def _load_nemochonk_ops():
    global _LOGGED_REF_PATH
    explicit_root = os.environ.get("NEMOCHONK_REF_ROOT")
    if explicit_root:
        matched = None
        for item in explicit_root.split(os.pathsep):
            if not item:
                continue
            for cand in (Path(item), Path(item) / "reference"):
                if (cand / "families" / "nemochonk" / "ops.py").is_file():
                    matched = cand.resolve()
                    break
            if matched is not None:
                break
        if matched is None:
            raise ImportError(
                f"NEMOCHONK_REF_ROOT={explicit_root!r} does not contain families/nemochonk/ops.py "
                "(failing closed; inline fallback is forbidden)"
            )
        if str(matched) not in sys.path:
            sys.path.insert(0, str(matched))
    else:
        for cand in _candidate_ref_dirs():
            if (cand / "families" / "nemochonk" / "ops.py").is_file():
                resolved = str(cand.resolve())
                if resolved not in sys.path:
                    sys.path.insert(0, resolved)
                break
    try:
        ref_ops = importlib.import_module("families.nemochonk.ops")
    except ImportError as exc:
        raise ImportError(
            "Authoritative families.nemochonk.ops could not be imported. "
            "Set NEMOCHONK_REF_ROOT or CUTEAFD_PYTHON_PATH to a directory containing "
            "families/nemochonk/ops.py. Failing closed."
        ) from exc
    ref_file = getattr(ref_ops, "__file__", "<unknown>")
    if _LOGGED_REF_PATH != ref_file:
        print(f"\n[nemochonk-aot-oracle] authoritative reference loaded: {ref_file}")
        _LOGGED_REF_PATH = ref_file
    return ref_ops


def _bf16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 BF16 ULP distance between finite BF16 tensors (-0.0 == +0.0)."""
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    ua = a.view(torch.int16).to(torch.int32) & 0xFFFF
    ub = b.view(torch.int16).to(torch.int32) & 0xFFFF
    ma = ua & 0x7FFF
    mb = ub & 0x7FFF
    oa = torch.where((ua & 0x8000) != 0, -ma, ma)
    ob = torch.where((ub & 0x8000) != 0, -mb, mb)
    return (oa - ob).abs()


def _assert_bf16_within_1ulp(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_mismatch_frac: float = 0.02,
    min_cos: float = 0.999999,
    label: str = "",
) -> None:
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all(), f"{label}: non-finite actual"
    assert torch.isfinite(expected).all(), f"{label}: non-finite expected"
    ulp = _bf16_ulp_distance(actual, expected)
    max_ulp = int(ulp.max().item()) if ulp.numel() else 0
    mismatch_frac = float((ulp > 0).float().mean().item()) if ulp.numel() else 0.0
    assert max_ulp <= 1, f"{label}: max BF16 ULP diff {max_ulp} > 1 (mismatch_frac={mismatch_frac:.4f})"
    assert mismatch_frac <= max_mismatch_frac, (
        f"{label}: BF16 ULP mismatch fraction {mismatch_frac:.4f} > {max_mismatch_frac}"
    )
    if expected.numel() > 0 and torch.count_nonzero(expected).item() > 0:
        cos = float(
            torch.nn.functional.cosine_similarity(
                actual.double().flatten(), expected.double().flatten(), dim=0
            ).item()
        )
        assert cos >= min_cos, f"{label}: cosine {cos:.9f} < {min_cos}"


def _assert_write_matches_ops(
    actual: torch.Tensor,
    expected_ops: torch.Tensor,
    *,
    label: str = "",
) -> None:
    """Match ``test_wide_residual.py`` FMA-vs-mul+add tolerance against ``ops.wide_residual_write``."""
    assert actual.shape == expected_ops.shape
    assert torch.isfinite(actual).all(), f"{label}: non-finite write output"
    assert torch.isfinite(expected_ops).all(), f"{label}: non-finite expected output"
    if not torch.equal(actual, expected_ops):
        ulp = _bf16_ulp_distance(actual, expected_ops)
        abs_diff = (actual.float() - expected_ops.float()).abs()
        bad = (ulp > 1) & (abs_diff > 1e-5)
        diff_frac = float((actual != expected_ops).float().mean().item())
        cos = float(
            torch.nn.functional.cosine_similarity(
                actual.double().flatten(), expected_ops.double().flatten(), dim=0
            ).item()
        )
        assert int(bad.sum().item()) == 0, (
            f"{label}: {int(bad.sum().item())} elements exceeded 1 BF16 ULP & 1e-5 abs"
        )
        assert diff_frac <= 5e-4, f"{label}: write diff_frac {diff_frac:.6f} > 5e-4"
        assert cos >= 0.9999999, f"{label}: write cosine {cos:.9f} < 0.9999999"


def _assert_row_cos_rel(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    min_cos: float = 0.9999,
    max_rel_l2: float = 1.5e-2,
    label: str = "",
) -> None:
    assert actual.shape == ref.shape
    assert torch.isfinite(actual).all(), f"{label}: non-finite actual"
    assert torch.isfinite(ref).all(), f"{label}: non-finite ref"
    for r in range(int(actual.shape[0])):
        a = actual[r].float().flatten()
        b = ref[r].float().flatten()
        b_norm = float(b.norm().item())
        if b_norm == 0.0:
            assert (a == 0.0).all(), f"{label} row {r}: expected exact zero output"
            continue
        cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
        rel_l2 = float((a - b).norm().item() / b_norm)
        assert cos >= min_cos, f"{label} row {r}: cosine {cos:.6f} < {min_cos} (rel_l2={rel_l2:.5f})"
        assert rel_l2 <= max_rel_l2, f"{label} row {r}: rel_l2 {rel_l2:.5f} > {max_rel_l2} (cos={cos:.6f})"


# ---------------------------------------------------------------------------
# 1. CPU contract, lazy-export, and invalid-argument tests (no GPU needed)
# ---------------------------------------------------------------------------


def test_geometry_and_package_lazy_exports():
    assert NEMOCHONK_NANO_ATTN.hidden == 3072
    assert NEMOCHONK_NANO_ATTN.wide_streams == 3
    assert NEMOCHONK_NANO_ATTN.wide_width == 9216
    assert NEMOCHONK_NANO_ATTN.dsa_q_heads == 16
    assert NEMOCHONK_NANO_ATTN.index_heads == 4
    assert NEMOCHONK_NANO_ATTN.index_topk == 2048
    assert NEMOCHONK_NANO_ATTN.dense_inter == 12288
    assert NEMOCHONK_NANO_ATTN.shared_inter == 4096
    assert NEMOCHONK_NANO_ATTN.fp8_kv_page_bytes == 64 * 528 == 33792
    assert NEMOCHONK_NANO_ATTN.bf16_kv_page_bytes == 64 * 1024 == 65536
    assert NEMOCHONK_NANO_ATTN.index_page_bytes == 64 * 132 == 8448
    assert math.isclose(NEMOCHONK_NANO_ATTN.softmax_scale, 256.0 ** -0.5)
    assert math.isclose(NEMOCHONK_NANO_ATTN.index_weights_scale, 512.0 ** -0.5)

    assert NEMOCHONK_FLASH_ATTN.hidden == 5632
    assert NEMOCHONK_FLASH_ATTN.wide_streams == 3
    assert NEMOCHONK_FLASH_ATTN.wide_width == 16896
    assert NEMOCHONK_FLASH_ATTN.dsa_q_heads == 32
    assert NEMOCHONK_FLASH_ATTN.index_heads == 8
    assert NEMOCHONK_FLASH_ATTN.dense_inter == 22528
    assert NEMOCHONK_FLASH_ATTN.shared_inter == 7168
    assert math.isclose(NEMOCHONK_FLASH_ATTN.index_weights_scale, 1024.0 ** -0.5)

    # Existing NemoChonkGeometry for GDP must stay untouched.
    assert NEMOCHONK_NANO.hidden == 3072 and NEMOCHONK_NANO.gdp_heads == 24
    assert NEMOCHONK_FLASH.hidden == 5632 and NEMOCHONK_FLASH.gdp_heads == 40

    # Lazy exports in b12x.integration.cuteafd match nemochonk_attn.__all__.
    for sym in nemochonk_attn.__all__:
        assert getattr(cuteafd, sym) is getattr(nemochonk_attn, sym)
    with pytest.raises(AttributeError):
        getattr(cuteafd, "does_not_exist_nemochonk_symbol")


def test_invalid_arguments_fail_closed():
    with pytest.raises(ValueError):
        NemoChonkAttnGeometry(hidden=100)
    with pytest.raises(ValueError):
        NemoChonkAttnGeometry(dsa_kv_heads=2)
    with pytest.raises(ValueError):
        NemoChonkAttnGeometry(index_topk=123)
    for bad_scale in (1e-50, 1e-44, 1e40, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            NemoChonkAttnGeometry(clamp_scale=bad_scale)  # type: ignore[arg-type]
    for bad_eps in (1e-50, 1e40, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            NemoChonkAttnGeometry(norm_eps=bad_eps)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            NemoChonkAttnGeometry(index_norm_eps=bad_eps)  # type: ignore[arg-type]

    # Wide residual
    with pytest.raises(ValueError):
        compile_nemochonk_wide_residual_write_aot(hidden=0)
    with pytest.raises(ValueError):
        compile_nemochonk_wide_residual_write_aot(hidden=3072, streams=0)
    with pytest.raises(ValueError):
        compile_nemochonk_wide_residual_write_aot(hidden=3072, live_rows=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compile_nemochonk_wide_residual_write_aot(hidden=3072, logit_dtype=torch.float16)
    with pytest.raises(ValueError):
        compile_nemochonk_wide_residual_read_norm_aot(hidden=3072, store_normed=False, quantize=False)
    with pytest.raises(ValueError):
        compile_nemochonk_wide_residual_read_norm_aot(hidden=100, quantize=True)
    with pytest.raises(ValueError):
        compile_nemochonk_wide_residual_read_norm_aot(
            hidden=3072, quantize=True, store_scale_rows=False, store_scale_mma=False
        )
    with pytest.raises(ValueError):
        compile_nemochonk_wide_residual_write_read_norm_aot(hidden=3072, has_extra_update="yes")  # type: ignore[arg-type]

    # Add + RMSNorm
    with pytest.raises(ValueError):
        compile_nemochonk_add_rmsnorm_aot(hidden=0)
    with pytest.raises(ValueError):
        compile_nemochonk_add_rmsnorm_aot(hidden=3072, has_extra_delta=1)  # type: ignore[arg-type]

    # Indexer prep & topk
    with pytest.raises(ValueError):
        compile_nemochonk_layernorm_bf16_aot(hidden=-1)
    with pytest.raises(ValueError):
        compile_nemochonk_index_q_quant_aot(num_heads=0)
    with pytest.raises(ValueError):
        compile_nemochonk_index_q_quant_aot(num_heads=65)
    with pytest.raises(TypeError):
        compile_nemochonk_index_q_quant_aot(num_heads=4, weights_dtype=torch.float16)
    with pytest.raises(ValueError):
        compile_nemochonk_index_k_write_aot(page_size=0)
    with pytest.raises(TypeError):
        compile_nemochonk_index_k_write_aot(slot_dtype=torch.float32)
    with pytest.raises(ValueError):
        compile_nemochonk_index_topk_aot(num_heads=4, max_rows=64, max_pages=16, mode="prefill", live_rows=True)
    with pytest.raises(ValueError):
        compile_nemochonk_index_topk_aot(num_heads=4, max_rows=64, max_pages=16, topk=256)
    with pytest.raises(ValueError):
        compile_nemochonk_index_topk_aot(
            num_heads=4, max_rows=64, max_pages=16, output_index_space="weird"
        )
    with pytest.raises(ValueError):
        nemochonk_index_topk_scratch_bytes(num_heads=0, max_rows=64, max_pages=16)

    # Sparse MQA & KV write
    with pytest.raises(ValueError):
        compile_nemochonk_kv_cache_write_aot(kv_format="int8")
    with pytest.raises(TypeError):
        compile_nemochonk_kv_cache_write_aot(slot_dtype=torch.int16)
    with pytest.raises(ValueError):
        compile_nemochonk_sparse_mqa_aot(num_q_heads=0, max_rows=64)
    with pytest.raises(ValueError):
        compile_nemochonk_sparse_mqa_aot(num_q_heads=129, max_rows=64)
    with pytest.raises(ValueError):
        compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=64, kv_format="int4")
    with pytest.raises(ValueError):
        compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=64, selection_mode="window")
    with pytest.raises(ValueError):
        compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=64, tile_n=128)
    with pytest.raises(ValueError):
        nemochonk_sparse_mqa_scratch_bytes(num_q_heads=16, max_rows=64, mode="invalid")
    for bad_splits in (65536, 0, -1, True):
        with pytest.raises(ValueError):
            nemochonk_sparse_mqa_scratch_bytes(
                num_q_heads=16, max_rows=64, num_splits=bad_splits  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            compile_nemochonk_sparse_mqa_aot(
                num_q_heads=16, max_rows=64, num_splits=bad_splits  # type: ignore[arg-type]
            )
    assert nemochonk_sparse_mqa_scratch_bytes(
        num_q_heads=16, max_rows=64, mode="decode", num_splits=None
    ) == nemochonk_sparse_mqa_scratch_bytes(
        num_q_heads=16, max_rows=64, mode="decode", num_splits=8
    )
    assert nemochonk_sparse_mqa_scratch_bytes(num_q_heads=16, max_rows=64, mode="prefill") == 0
    assert (
        nemochonk_sparse_mqa_scratch_bytes(num_q_heads=16, max_rows=64, mode="decode", num_splits=1)
        == 0
    )
    assert (
        nemochonk_sparse_mqa_scratch_bytes(
            num_q_heads=16, max_rows=1, mode="decode", num_splits=65535
        )
        > 0
    )

    # clamped_relu2
    with pytest.raises(ValueError):
        compile_nemochonk_clamped_relu2_aot(width=0)
    with pytest.raises(ValueError):
        compile_nemochonk_clamped_relu2_aot(width=65535 * 256 * 8 + 8)
    with pytest.raises(ValueError):
        compile_nemochonk_clamped_relu2_aot(width=65535 * 256 + 1)
    for bad_scale in (1e-50, 1e-44, 1e40, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            compile_nemochonk_clamped_relu2_aot(width=4096, clamp_scale=bad_scale)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compile_nemochonk_clamped_relu2_aot(width=4096, round_before_relu=1)  # type: ignore[arg-type]


_OFFLINE_COMPILE_SCRIPT = r"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import (
    exportable_compilation,
    validate_exported_header,
)
from b12x.integration.cuteafd import nemochonk_attn as na
from b12x.integration.cuteafd.dense_mxfp8 import compile_dense_mxfp8_quant_aot
from b12x.integration.cuteafd.native_projection import compile_bf16_projection_aot
from b12x.integration.cuteafd.nemochonk_router import compile_nemochonk_latent_rmsnorm_aot

arch = sys.argv[1]
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
describe_target(arch)

cuobjdump = shutil.which("cuobjdump") or (
    "/usr/local/cuda/bin/cuobjdump" if Path("/usr/local/cuda/bin/cuobjdump").is_file() else None
)

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf64_le = b"\x7fELF\x02\x01"
    images = []
    offset = 0
    while True:
        start = blob.find(elf64_le, offset)
        if start < 0:
            break
        offset = start + 4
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

def check_program(stem, prog, bad_scalar_cases=(), *, allow_local=False):
    prog.export_to_c(str(out_dir), stem, "cuteafd_" + stem)
    hdr = out_dir / f"{stem}.h"
    meta = validate_exported_header(prog, hdr, "cuteafd_" + stem)
    assert meta["argument_count"] == len(prog.operands) + len(prog.scalars) + 1

    for bad in bad_scalar_cases:
        try:
            assert prog.validate_scalars is not None
            prog.validate_scalars(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{stem}: validate_scalars failed to reject {bad!r}")

    fn_stats = []
    obj_path = out_dir / f"{stem}.o"
    if cuobjdump and obj_path.is_file():
        cubins = extract_cuda_cubins(obj_path.read_bytes())
        assert cubins, f"{stem}: no embedded CUDA cubins found in {obj_path}"
        for idx, cubin in enumerate(cubins):
            cubin_path = out_dir / f"{stem}_{idx}.cubin"
            cubin_path.write_bytes(cubin)
            out = subprocess.check_output([cuobjdump, "-res-usage", str(cubin_path)], text=True)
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
                    fn_stats.append((cur_fn, reg, stack, shared, local))
                    if stack > 0 or (not allow_local and local > 0):
                        raise AssertionError(
                            f"{stem} ({arch}) kernel {cur_fn} spilled: "
                            f"REG={reg} STACK={stack} LOCAL={local} SHARED={shared}"
                        )
                    cur_fn = None
        assert fn_stats, f"{stem}: no GPU functions parsed from cubins"
    return {
        "name": prog.name,
        "pointers": len(prog.operands),
        "scalars": len(prog.scalars),
        "scratch": prog.scratch_bytes(64),
        "max_reg": max((r[1] for r in fn_stats), default=0),
        "kernels": len(fn_stats),
    }

summary = {}
with exportable_compilation():
    # Nano (3072, H_q=16, H_idx=4, dense=12288, shared=4096) & Flash (5632, H_q=32, H_idx=8, dense=22528, shared=7168)
    for tag, g in (("nano", na.NEMOCHONK_NANO_ATTN), ("flash", na.NEMOCHONK_FLASH_ATTN)):
        # 1. Wide Residual (single, dual, MXFP8, write, extra write, fused write+read_norm)
        p = na.compile_nemochonk_wide_residual_read_norm_aot(hidden=g.hidden, live_rows=True)
        summary[f"{tag}_wr_read_live"] = check_program(
            f"{tag}_wr_read_live", p, [(-1, 1e-5), (4, 0.0), (4, 1e-50), (4, 1e40)]
        )

        p = na.compile_nemochonk_wide_residual_read_norm_aot(hidden=g.hidden, dual_read=True, live_rows=False)
        summary[f"{tag}_wr_read2"] = check_program(f"{tag}_wr_read2", p, [(4, 1e-5, -1.0)])

        p = na.compile_nemochonk_wide_residual_read_norm_aot(
            hidden=g.hidden, quantize=True, store_scale_rows=True, store_scale_mma=True, live_rows=True
        )
        summary[f"{tag}_wr_read_mxfp8_live"] = check_program(f"{tag}_wr_read_mxfp8_live", p)

        p = na.compile_nemochonk_wide_residual_write_aot(hidden=g.hidden, has_extra_update=False, live_rows=True)
        summary[f"{tag}_wr_write_live"] = check_program(f"{tag}_wr_write_live", p, [(-1, 0.05), (4, 1.5)])

        p = na.compile_nemochonk_wide_residual_write_aot(hidden=g.hidden, has_extra_update=True, live_rows=False)
        summary[f"{tag}_wr_write_extra"] = check_program(f"{tag}_wr_write_extra", p)

        p = na.compile_nemochonk_wide_residual_write_read_norm_aot(
            hidden=g.hidden, has_extra_update=True, dual_read=True, live_rows=True
        )
        summary[f"{tag}_wr_wer2_live"] = check_program(f"{tag}_wr_wer2_live", p)

        p = na.compile_nemochonk_add_rmsnorm_aot(hidden=g.hidden, has_extra_delta=True, live_rows=True)
        summary[f"{tag}_add_rmsnorm_live"] = check_program(
            f"{tag}_add_rmsnorm_live", p, [(-1, 1e-5), (4, 0.0), (4, 1e-50), (4, 1e40)]
        )

        # 2. DSA FP8 Indexer
        p = na.compile_nemochonk_layernorm_bf16_aot(hidden=g.hidden, live_rows=True)
        summary[f"{tag}_ln_bf16_live"] = check_program(
            f"{tag}_ln_bf16_live", p, [(-1, 1e-6), (4, 0.0), (4, 1e-50), (4, 1e40)]
        )

        p = na.compile_nemochonk_index_q_quant_aot(num_heads=g.index_heads, live_rows=True)
        summary[f"{tag}_idx_q_live"] = check_program(f"{tag}_idx_q_live", p, [(4, 1.0, -1.0)])

        for cap in (64, 128):
            p = na.compile_nemochonk_index_topk_aot(
                num_heads=g.index_heads, max_rows=cap, max_pages=128, mode="decode",
                topk=2048, output_index_space="logical", live_rows=True
            )
            assert p.scratch_bytes(cap)["scratch"] == na.nemochonk_index_topk_scratch_bytes(
                num_heads=g.index_heads, max_rows=cap, max_pages=128, mode="decode",
                topk=2048, output_index_space="logical"
            )
            summary[f"{tag}_idx_topk_m{cap}"] = check_program(
                f"{tag}_idx_topk_m{cap}", p, [(cap + 1, 4, 4), (4, 0, 4), (4, 8, 4)]
            )

        p = na.compile_nemochonk_index_topk_aot(
            num_heads=g.index_heads, max_rows=4096, max_pages=128, mode="prefill",
            topk=2048, output_index_space="logical", live_rows=False
        )
        summary[f"{tag}_idx_topk_prefill"] = check_program(f"{tag}_idx_topk_prefill", p)

        # 3. NoPE Sparse MQA (both FP8 and BF16, m64/m128 decode + prefill)
        for kv_fmt in ("fp8", "bf16"):
            for cap in (64, 128):
                p = na.compile_nemochonk_sparse_mqa_aot(
                    num_q_heads=g.dsa_q_heads, max_rows=cap, kv_format=kv_fmt,
                    mode="decode", selection_mode="sparse", live_rows=True
                )
                assert p.geometry["num_splits"] == 8
                assert p.scratch_bytes(cap)["scratch"] == na.nemochonk_sparse_mqa_scratch_bytes(
                    num_q_heads=g.dsa_q_heads, max_rows=cap, mode="decode"
                )
                summary[f"{tag}_mqa_{kv_fmt}_m{cap}"] = check_program(
                    f"{tag}_mqa_{kv_fmt}_m{cap}", p, [(cap + 1, 16, 1, 1, 2048, 0.0625)]
                )
            p = na.compile_nemochonk_sparse_mqa_aot(
                num_q_heads=g.dsa_q_heads, max_rows=4096, kv_format=kv_fmt,
                mode="prefill", selection_mode="sparse", live_rows=False
            )
            assert p.geometry["num_splits"] == 1
            assert p.scratch_bytes(4096)["scratch"] == 0
            summary[f"{tag}_mqa_{kv_fmt}_prefill"] = check_program(f"{tag}_mqa_{kv_fmt}_prefill", p)

        # 4. Dense & Shared FFN clamped_relu2
        for w_name, width in (("dense", g.dense_inter), ("shared", g.shared_inter)):
            p = na.compile_nemochonk_clamped_relu2_aot(width=width, clamp_scale=16.0, live_rows=True)
            summary[f"{tag}_crelu2_{w_name}"] = check_program(f"{tag}_crelu2_{w_name}", p, [(-1,)])

    # Shared index_k_write & kv_cache_write (both fp8 & bf16)
    p = na.compile_nemochonk_index_k_write_aot(page_size=64, live_rows=True)
    summary["idx_k_write_live"] = check_program(
        "idx_k_write_live", p, [(4, 0.0, 0.0), (4, 1e-50, 0.0), (4, 1e40, 0.0), (4, 1e-6, -1.0)]
    )
    for kv_fmt in ("fp8", "bf16"):
        p = na.compile_nemochonk_kv_cache_write_aot(kv_format=kv_fmt, page_size=64, live_rows=True)
        bad = [(4, -1.0)] if kv_fmt == "fp8" else [(-1,)]
        summary[f"kv_write_{kv_fmt}_live"] = check_program(f"kv_write_{kv_fmt}_live", p, bad)

    # Verify reusable existing AOT compilers cover Nano weights_proj [4, 3072], F32 lm_head, MTP RMSNorm, MXFP8 quant!
    p_wproj = compile_bf16_projection_aot(input_features=3072, output_features=4, output="bf16", live_rows=True)
    summary["reuse_nano_weights_proj"] = check_program("reuse_nano_weights_proj", p_wproj)
    p_lmhead = compile_bf16_projection_aot(input_features=3072, output_features=262144, output="f32", live_rows=True)
    summary["reuse_nano_lm_head_f32"] = check_program("reuse_nano_lm_head_f32", p_lmhead)
    p_mtp_norm = compile_nemochonk_latent_rmsnorm_aot(hidden=5632, live_rows=True)
    summary["reuse_flash_mtp_rmsnorm"] = check_program("reuse_flash_mtp_rmsnorm", p_mtp_norm)
    p_mxfp8_q = compile_dense_mxfp8_quant_aot(input_features=3072, input_dtype="bf16", max_rows=4096, live_rows=True)
    summary["reuse_nano_dense_mxfp8_quant"] = check_program("reuse_nano_dense_mxfp8_quant", p_mxfp8_q)

print(json.dumps({"arch": arch, "cuobjdump": bool(cuobjdump), "count": len(summary)}))
"""


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_offline_compile_header_and_zero_spills(arch: str, tmp_path: Path):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", _OFFLINE_COMPILE_SCRIPT, arch, str(tmp_path / arch)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"Offline AOT compile/spill check failed for {arch}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["arch"] == arch
    assert payload["count"] >= 35


# ---------------------------------------------------------------------------
# 2. Real Blackwell GPU parity, m64==m128 invariance, CUDA graph & Int64 tests
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("hidden", [3072, 5632])
@pytest.mark.parametrize("logit_dtype", [torch.bfloat16, torch.float32])
def test_gpu_wide_residual_parity_and_invariance(hidden: int, logit_dtype: torch.dtype):
    ops = _load_nemochonk_ops()
    dev = torch.device("cuda")
    torch.manual_seed(100 + hidden)

    rows = 19
    streams = 3
    eps = 1e-5
    eps2 = 2e-5
    max_forget = 0.05

    x_streams = torch.randn((rows, streams * hidden), device=dev, dtype=torch.bfloat16)
    upd = torch.randn((rows, hidden), device=dev, dtype=torch.bfloat16)
    extra = torch.randn((rows, hidden), device=dev, dtype=torch.bfloat16)
    w_logit = torch.randn((streams,), device=dev, dtype=logit_dtype)
    r_logit = torch.randn((streams,), device=dev, dtype=logit_dtype)
    rd_logit1 = torch.randn((streams,), device=dev, dtype=logit_dtype)
    rd_logit2 = torch.randn((streams,), device=dev, dtype=logit_dtype)
    nw1 = torch.randn((hidden,), device=dev, dtype=torch.bfloat16)
    nw2 = torch.randn((hidden,), device=dev, dtype=torch.bfloat16)

    # --- 1) Standalone write (single & extra_update, out-of-place & in-place) ---
    for has_extra in (False, True):
        prog = compile_nemochonk_wide_residual_write_aot(
            hidden=hidden, streams=streams, has_extra_update=has_extra, logit_dtype=logit_dtype
        )
        out_aot = torch.empty_like(x_streams)
        if has_extra:
            prog.launch(
                x_streams, upd, extra, w_logit, r_logit, out_aot,
                scalars=(rows, max_forget),
            )
            upd_ref = upd.float() + extra.float()
        else:
            prog.launch(
                x_streams, upd, w_logit, r_logit, out_aot,
                scalars=(rows, max_forget),
            )
            upd_ref = upd

        # Compare against authoritative families.nemochonk.ops
        ref_ops_out = ops.wide_residual_write(
            x_streams, upd_ref, w_logit.float(), r_logit.float(), max_forget, streams
        )
        _assert_write_matches_ops(out_aot, ref_ops_out, label=f"wr_write/{hidden}/{has_extra}")

        # In-place aliasing check (new_streams == streams)
        inplace = x_streams.clone()
        if has_extra:
            prog.launch(inplace, upd, extra, w_logit, r_logit, inplace, scalars=(rows, max_forget))
        else:
            prog.launch(inplace, upd, w_logit, r_logit, inplace, scalars=(rows, max_forget))
        assert torch.equal(inplace, out_aot)

        # rows=0 no-op safety
        sentinel = torch.full_like(x_streams, 3.25)
        if has_extra:
            prog.launch(x_streams, upd, extra, w_logit, r_logit, sentinel, scalars=(0, max_forget))
        else:
            prog.launch(x_streams, upd, w_logit, r_logit, sentinel, scalars=(0, max_forget))
        assert torch.equal(sentinel, torch.full_like(x_streams, 3.25))

    # --- 2) Read+Norm (single, dual, MXFP8 scale_rows + scale_mma) ---
    prog_r2 = compile_nemochonk_wide_residual_read_norm_aot(
        hidden=hidden, streams=streams, dual_read=True, logit_dtype=logit_dtype
    )
    out1 = torch.empty((rows, hidden), device=dev, dtype=torch.bfloat16)
    out2 = torch.empty((rows, hidden), device=dev, dtype=torch.bfloat16)
    prog_r2.launch(
        x_streams, rd_logit1, nw1, out1, rd_logit2, nw2, out2,
        scalars=(rows, eps, eps2),
    )
    ref1 = ops.wide_residual_read_normed(x_streams, rd_logit1.float(), nw1, eps, streams)
    ref2 = ops.wide_residual_read_normed(x_streams, rd_logit2.float(), nw2, eps2, streams)
    _assert_bf16_within_1ulp(out1, ref1, label=f"wr_read1/{hidden}")
    _assert_bf16_within_1ulp(out2, ref2, label=f"wr_read2/{hidden}")

    # MXFP8 read_norm vs M2-C wide_residual prepared API + ops.quantize_activations_mxfp8
    prog_rq = compile_nemochonk_wide_residual_read_norm_aot(
        hidden=hidden,
        streams=streams,
        quantize=True,
        store_normed=True,
        store_scale_rows=True,
        store_scale_mma=True,
        logit_dtype=logit_dtype,
    )
    out_q_bf16 = torch.empty((rows, hidden), device=dev, dtype=torch.bfloat16)
    q_fp8 = torch.empty((rows, hidden), device=dev, dtype=torch.float8_e4m3fn)
    scale_rows = torch.empty((rows, hidden // 32), device=dev, dtype=torch.uint8)
    padded_rows = ((rows + 127) // 128) * 128
    scale_mma = torch.full((padded_rows * (hidden // 32),), 0xAB, device=dev, dtype=torch.uint8)
    prog_rq.launch(
        x_streams, rd_logit1, nw1, out_q_bf16, q_fp8, scale_rows, scale_mma,
        scalars=(rows, eps),
    )
    assert torch.equal(out_q_bf16, out1)
    ref_q, ref_sr = ops.quantize_activations_mxfp8(out_q_bf16)
    assert torch.equal(q_fp8.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(scale_rows, ref_sr)

    # Match M2-C wide_residual prepared API bit-for-bit (including swizzled scale_mma)
    plan_wr = wide_residual.plan(
        wide_residual.Caps(
            device=dev,
            streams=streams,
            hidden_size=hidden,
            dtype=torch.bfloat16,
            logit_dtype=logit_dtype,
        ),
        invocation={
            "operation": "read_norm",
            "dual_read": False,
            "store_normed": True,
            "quantize": True,
            "store_scale_rows": True,
            "store_scale_mma": True,
        },
    )
    req_wr = plan_wr.request(name="wr_rq", prepare_call=lambda _s: PreparedCall(run=lambda: None))
    m2c_out = torch.empty_like(out_q_bf16)
    m2c_q = torch.empty_like(q_fp8)
    m2c_sr = torch.empty_like(scale_rows)
    m2c_smma = torch.full_like(scale_mma, 0xAB)
    with PreparationSession(device=dev, autotune=False) as sess:
        sess.prepare((req_wr,))
        wide_residual.read_norm(
            x_streams,
            rd_logit1,
            nw1,
            eps=eps,
            out=m2c_out,
            q=m2c_q,
            scale_rows=m2c_sr,
            scale_mma=m2c_smma,
            plan=plan_wr,
        )
    assert torch.equal(out_q_bf16, m2c_out)
    assert torch.equal(q_fp8.view(torch.uint8), m2c_q.view(torch.uint8))
    assert torch.equal(scale_rows, m2c_sr)
    assert torch.equal(scale_mma, m2c_smma)

    # --- 3) Fused write (+extra) + dual read_norm (+MXFP8) ---
    prog_wer2 = compile_nemochonk_wide_residual_write_read_norm_aot(
        hidden=hidden,
        streams=streams,
        has_extra_update=True,
        dual_read=True,
        quantize=True,
        store_normed=True,
        store_scale_rows=True,
        store_scale_mma=False,
        logit_dtype=logit_dtype,
    )
    ns_aot = torch.empty_like(x_streams)
    o1_aot = torch.empty((rows, hidden), device=dev, dtype=torch.bfloat16)
    o2_aot = torch.empty((rows, hidden), device=dev, dtype=torch.bfloat16)
    q1_aot = torch.empty((rows, hidden), device=dev, dtype=torch.float8_e4m3fn)
    sr1_aot = torch.empty((rows, hidden // 32), device=dev, dtype=torch.uint8)
    prog_wer2.launch(
        x_streams, upd, extra, w_logit, r_logit, ns_aot,
        rd_logit1, nw1, o1_aot, q1_aot, sr1_aot, None,
        rd_logit2, nw2, o2_aot,
        scalars=(rows, max_forget, eps, eps2),
    )
    ns_ref = ops.wide_residual_write(
        x_streams, upd.float() + extra.float(), w_logit.float(), r_logit.float(), max_forget, streams
    )
    o1_ref = ops.wide_residual_read_normed(ns_aot, rd_logit1.float(), nw1, eps, streams)
    o2_ref = ops.wide_residual_read_normed(ns_aot, rd_logit2.float(), nw2, eps2, streams)
    q1_ref, sr1_ref = ops.quantize_activations_mxfp8(o1_aot)
    _assert_write_matches_ops(ns_aot, ns_ref, label=f"wr_wer2_ns/{hidden}")
    _assert_bf16_within_1ulp(o1_aot, o1_ref, label=f"wr_wer2_o1/{hidden}")
    _assert_bf16_within_1ulp(o2_aot, o2_ref, label=f"wr_wer2_o2/{hidden}")
    assert torch.equal(q1_aot.view(torch.uint8), q1_ref.view(torch.uint8))
    assert torch.equal(sr1_aot, sr1_ref)

    # --- 4) m64 == m128 bitwise invariance under live_rows=True + live_rows=0 no-op ---
    if logit_dtype == torch.bfloat16:
        prog_live = compile_nemochonk_wide_residual_write_read_norm_aot(
            hidden=hidden, streams=streams, has_extra_update=True, dual_read=False, live_rows=True
        )
        full_streams = torch.randn((128, streams * hidden), device=dev, dtype=torch.bfloat16)
        full_upd = torch.randn((128, hidden), device=dev, dtype=torch.bfloat16)
        full_extra = torch.randn((128, hidden), device=dev, dtype=torch.bfloat16)
        live_t = torch.zeros((1,), device=dev, dtype=torch.int32)

        # live_rows=0 no-op
        ns0 = torch.full((64, streams * hidden), -7.5, device=dev, dtype=torch.bfloat16)
        o0 = torch.full((64, hidden), -7.5, device=dev, dtype=torch.bfloat16)
        prog_live.launch(
            full_streams[:64], full_upd[:64], full_extra[:64], w_logit, r_logit, ns0,
            rd_logit1, nw1, o0, live_t, scalars=(64, max_forget, eps),
        )
        assert torch.equal(ns0, torch.full_like(ns0, -7.5))
        assert torch.equal(o0, torch.full_like(o0, -7.5))

        for live in (1, 4, 17, 64):
            live_t.fill_(live)
            s64 = full_streams[:64].clone()
            s128 = full_streams.clone()
            u64 = full_upd[:64].clone()
            u128 = full_upd.clone()
            e64 = full_extra[:64].clone()
            e128 = full_extra.clone()
            # Poison OOB rows with NaNs to prove live_rows never touches tail rows.
            if live < 64:
                s64[live:] = float("nan")
                u64[live:] = float("nan")
                e64[live:] = float("nan")
            s128[live:] = float("nan")
            u128[live:] = float("nan")
            e128[live:] = float("nan")

            ns64 = torch.full_like(s64, 1.25)
            ns128 = torch.full_like(s128, 1.25)
            o64 = torch.full((64, hidden), 1.25, device=dev, dtype=torch.bfloat16)
            o128 = torch.full((128, hidden), 1.25, device=dev, dtype=torch.bfloat16)
            prog_live.launch(
                s64, u64, e64, w_logit, r_logit, ns64, rd_logit1, nw1, o64, live_t,
                scalars=(64, max_forget, eps),
            )
            prog_live.launch(
                s128, u128, e128, w_logit, r_logit, ns128, rd_logit1, nw1, o128, live_t,
                scalars=(128, max_forget, eps),
            )
            assert torch.equal(ns64[:live], ns128[:live])
            assert torch.equal(o64[:live], o128[:live])
            if live < 64:
                assert torch.equal(o64[live:], torch.full_like(o64[live:], 1.25))
            assert torch.equal(o128[live:], torch.full_like(o128[live:], 1.25))

        # Full live_rows=128 on m128
        live_t.fill_(128)
        ns128 = torch.empty_like(full_streams)
        o128 = torch.empty((128, hidden), device=dev, dtype=torch.bfloat16)
        prog_live.launch(
            full_streams, full_upd, full_extra, w_logit, r_logit, ns128, rd_logit1, nw1, o128, live_t,
            scalars=(128, max_forget, eps),
        )
        ns128_ref = ops.wide_residual_write(
            full_streams, full_upd.float() + full_extra.float(), w_logit.float(), r_logit.float(), max_forget, streams
        )
        o128_ref = ops.wide_residual_read_normed(ns128, rd_logit1.float(), nw1, eps, streams)
        _assert_write_matches_ops(ns128, ns128_ref, label=f"wr_live128_ns/{hidden}")
        _assert_bf16_within_1ulp(o128, o128_ref, label=f"wr_live128_o/{hidden}")


@requires_cuda
@pytest.mark.parametrize("hidden", [3072, 5632])
@pytest.mark.parametrize("has_extra_delta", [False, True])
def test_gpu_add_rmsnorm_mtp_parity_and_invariance(hidden: int, has_extra_delta: bool):
    ops = _load_nemochonk_ops()
    dev = torch.device("cuda")
    torch.manual_seed(200 + hidden + int(has_extra_delta))
    eps = 1e-5

    res_in = torch.randn((128, hidden), device=dev, dtype=torch.bfloat16)
    delta = torch.randn((128, hidden), device=dev, dtype=torch.bfloat16)
    extra = torch.randn((128, hidden), device=dev, dtype=torch.bfloat16)
    weight = torch.randn((hidden,), device=dev, dtype=torch.bfloat16)

    prog = compile_nemochonk_add_rmsnorm_aot(
        hidden=hidden, has_extra_delta=has_extra_delta, live_rows=False
    )
    res_out = res_in.clone()
    norm_out = torch.empty_like(res_in)
    if has_extra_delta:
        prog.launch(res_out, delta, extra, weight, norm_out, scalars=(128, eps))
        combined = (delta.float() + extra.float()).to(torch.bfloat16)
        res_ref = (res_in.float() + combined.float()).to(torch.bfloat16)
    else:
        prog.launch(res_out, delta, weight, norm_out, scalars=(128, eps))
        res_ref = (res_in.float() + delta.float()).to(torch.bfloat16)
    norm_ref = ops.rms_norm(res_ref, weight, eps)
    assert torch.equal(res_out, res_ref)
    _assert_bf16_within_1ulp(norm_out, norm_ref, label=f"add_rmsnorm/{hidden}/{has_extra_delta}")

    # live_rows=True: m64 == m128 + live_rows=0 no-op
    prog_live = compile_nemochonk_add_rmsnorm_aot(
        hidden=hidden, has_extra_delta=has_extra_delta, live_rows=True
    )
    live_t = torch.zeros((1,), device=dev, dtype=torch.int32)
    r0 = torch.full((64, hidden), 2.5, device=dev, dtype=torch.bfloat16)
    n0 = torch.full((64, hidden), 2.5, device=dev, dtype=torch.bfloat16)
    if has_extra_delta:
        prog_live.launch(r0, delta[:64], extra[:64], weight, n0, live_t, scalars=(64, eps))
    else:
        prog_live.launch(r0, delta[:64], weight, n0, live_t, scalars=(64, eps))
    assert torch.equal(r0, torch.full_like(r0, 2.5))
    assert torch.equal(n0, torch.full_like(n0, 2.5))

    for live in (1, 4, 17, 64):
        live_t.fill_(live)
        r64, r128 = res_in[:64].clone(), res_in.clone()
        n64 = torch.full((64, hidden), -3.0, device=dev, dtype=torch.bfloat16)
        n128 = torch.full((128, hidden), -3.0, device=dev, dtype=torch.bfloat16)
        if has_extra_delta:
            prog_live.launch(r64, delta[:64], extra[:64], weight, n64, live_t, scalars=(64, eps))
            prog_live.launch(r128, delta, extra, weight, n128, live_t, scalars=(128, eps))
        else:
            prog_live.launch(r64, delta[:64], weight, n64, live_t, scalars=(64, eps))
            prog_live.launch(r128, delta, weight, n128, live_t, scalars=(128, eps))
        assert torch.equal(r64[:live], r128[:live])
        assert torch.equal(n64[:live], n128[:live])
        assert torch.equal(n64[:live], norm_out[:live])


@requires_cuda
@pytest.mark.parametrize("geom", [NEMOCHONK_NANO_ATTN, NEMOCHONK_FLASH_ATTN], ids=["nano", "flash"])
def test_gpu_dsa_indexer_prep_and_topk_parity_and_invariance(geom: NemoChonkAttnGeometry):
    ops = _load_nemochonk_ops()
    dev = torch.device("cuda")
    torch.manual_seed(300 + geom.hidden)

    rows = 37
    eps = geom.index_norm_eps
    amax_floor = 1e-10
    w_scale = geom.index_weights_scale

    # --- 1) q_input_norm LayerNorm BF16 ---
    x = torch.randn((rows, geom.hidden), device=dev, dtype=torch.bfloat16)
    ln_w = torch.randn((geom.hidden,), device=dev, dtype=torch.bfloat16)
    ln_b = torch.randn((geom.hidden,), device=dev, dtype=torch.bfloat16)
    prog_ln = compile_nemochonk_layernorm_bf16_aot(hidden=geom.hidden, live_rows=False)
    out_ln = torch.empty_like(x)
    prog_ln.launch(x, ln_w, ln_b, out_ln, scalars=(rows, eps))
    m2c_ln = dsa_indexer.layernorm_bf16(x, ln_w, ln_b, eps=eps)
    ref_ln = ops.layer_norm(x, ln_w, ln_b, eps=eps)
    assert torch.equal(out_ln, m2c_ln)
    assert (out_ln.float() - ref_ln.float()).abs().max().item() <= 1e-2

    # In-place LayerNorm + rows=0 no-op
    x_ip = x.clone()
    prog_ln.launch(x_ip, ln_w, ln_b, x_ip, scalars=(rows, eps))
    assert torch.equal(x_ip, out_ln)

    # --- 2) Index Q FP8 quant + weight scaling ---
    q_bf16 = torch.randn((rows, geom.index_heads, 128), device=dev, dtype=torch.bfloat16)
    w_bf16 = torch.randn((rows, geom.index_heads), device=dev, dtype=torch.bfloat16)
    prog_q = compile_nemochonk_index_q_quant_aot(
        num_heads=geom.index_heads, weights_dtype=torch.bfloat16, live_rows=False
    )
    q_fp8 = torch.empty((rows, geom.index_heads, 128), device=dev, dtype=torch.float8_e4m3fn)
    w_f32 = torch.empty((rows, geom.index_heads), device=dev, dtype=torch.float32)
    prog_q.launch(q_bf16, w_bf16, q_fp8, w_f32, scalars=(rows, w_scale, amax_floor))
    m2c_q, m2c_w = dsa_indexer.quantize_nope_q_fp8(
        q_bf16, w_bf16, weights_scale=w_scale, amax_floor=amax_floor
    )
    assert torch.equal(q_fp8.view(torch.uint8), m2c_q.view(torch.uint8))
    assert torch.equal(w_f32, m2c_w)

    # --- 3) Index K LayerNorm + FP8 quant + planar 132B paged write (incl. slot=-1 skip) ---
    num_pages = 48
    page_size = 64
    total_k = 2600  # > 2048 so sparse top-k actually selects!
    keys = torch.randn((total_k, 128), device=dev, dtype=torch.bfloat16)
    kn_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)
    kn_b = torch.randn((128,), device=dev, dtype=torch.bfloat16)

    # Permuted physical page mapping so logical != physical
    perm_pages = torch.randperm(num_pages, device=dev, dtype=torch.int32)
    logical_pos = torch.arange(total_k, device=dev, dtype=torch.int32)
    slots = perm_pages[logical_pos // page_size] * page_size + (logical_pos % page_size)
    # Append 2 sentinel negative slots to verify skip safety
    keys_ext = torch.cat([keys, torch.randn((2, 128), device=dev, dtype=torch.bfloat16)], dim=0)
    slots_ext = torch.cat([slots, torch.tensor([-1, -7], device=dev, dtype=torch.int32)], dim=0)

    cache_aot = torch.full((num_pages, page_size * 132), 0x5A, device=dev, dtype=torch.uint8)
    cache_m2c = cache_aot.clone()
    prog_kw = compile_nemochonk_index_k_write_aot(page_size=page_size, live_rows=False)
    prog_kw.launch(
        keys_ext, kn_w, kn_b, cache_aot, slots_ext, scalars=(total_k + 2, eps, amax_floor)
    )
    dsa_indexer.layernorm_quantize_write_index_k_fp8(
        keys_ext,
        kn_w,
        kn_b,
        index_k_cache=cache_m2c,
        slot_mapping=slots_ext,
        page_size=page_size,
        eps=eps,
        amax_floor=amax_floor,
    )
    assert torch.equal(cache_aot, cache_m2c)

    # Verify byte-exact cache.rs 132B planar layout for sample slots
    for t in (0, 63, 64, 1500, total_k - 1):
        sl = int(slots[t].item())
        pid, sip = sl // page_size, sl % page_size
        row_data = cache_aot[pid, sip * 128 : (sip + 1) * 128].view(torch.float8_e4m3fn)
        row_scale = cache_aot[pid, page_size * 128 + sip * 4 : page_size * 128 + (sip + 1) * 4].view(
            torch.float32
        )
        assert torch.isfinite(row_scale).all() and row_scale.item() > 0.0
        assert torch.isfinite(row_data.float()).all()

    # --- 4) Indexer scoring + deterministic Top-2048 (decode m64/m128 + prefill) ---
    max_pages = num_pages
    table_width = (total_k + page_size - 1) // page_size

    # Decode logical + physical vs M2-C dsa_indexer prepared API
    for out_space in ("logical", "physical"):
        prog_d64 = compile_nemochonk_index_topk_aot(
            num_heads=geom.index_heads,
            max_rows=64,
            max_pages=max_pages,
            mode="decode",
            topk=2048,
            output_index_space=out_space,
            live_rows=True,
        )
        prog_d128 = compile_nemochonk_index_topk_aot(
            num_heads=geom.index_heads,
            max_rows=128,
            max_pages=max_pages,
            mode="decode",
            topk=2048,
            output_index_space=out_space,
            live_rows=True,
        )
        scratch64 = torch.zeros(
            (prog_d64.scratch_bytes(64)["scratch"],), device=dev, dtype=torch.uint8
        )
        scratch128 = torch.zeros(
            (prog_d128.scratch_bytes(128)["scratch"],), device=dev, dtype=torch.uint8
        )

        # Build 128-row decode batch mixing <=2048 dense causal (including 0, 1, 512, 2048) and >2048 sparse
        q_all = torch.randn((128, geom.index_heads, 128), device=dev, dtype=torch.bfloat16)
        w_all = torch.randn((128, geom.index_heads), device=dev, dtype=torch.bfloat16)
        q_all_fp8, w_all_f32 = dsa_indexer.quantize_nope_q_fp8(
            q_all, w_all, weights_scale=w_scale, amax_floor=amax_floor
        )
        pt_all = perm_pages[:table_width].unsqueeze(0).expand(128, table_width).contiguous()
        lens_list = [0, 1, 17, 512, 2048, 2049, total_k] * 19
        lens_all = torch.tensor(lens_list[:128], device=dev, dtype=torch.int32)
        live_t = torch.zeros((1,), device=dev, dtype=torch.int32)

        # live_rows=0 no-op safety
        out0 = torch.full((64, 2048), -99, device=dev, dtype=torch.int32)
        prog_d64.launch(
            q_all_fp8[:64], w_all_f32[:64], cache_aot, pt_all[:64], lens_all[:64], out0, scratch64, live_t,
            scalars=(64, table_width, table_width),
        )
        assert torch.equal(out0, torch.full_like(out0, -99))

        # m64 == m128 bitwise invariance across (1, 4, 17, 64) + poisoned OOB tails
        for live in (1, 4, 17, 64):
            live_t.fill_(live)
            pt64 = pt_all[:64].clone()
            pt128 = pt_all.clone()
            l64 = lens_all[:64].clone()
            l128 = lens_all.clone()
            if live < 64:
                pt64[live:] = -999999
                l64[live:] = 999999
            pt128[live:] = -999999
            l128[live:] = 999999
            o64 = torch.full((64, 2048), -77, device=dev, dtype=torch.int32)
            o128 = torch.full((128, 2048), -77, device=dev, dtype=torch.int32)
            prog_d64.launch(
                q_all_fp8[:64], w_all_f32[:64], cache_aot, pt64, l64, o64, scratch64, live_t,
                scalars=(64, table_width, table_width),
            )
            prog_d128.launch(
                q_all_fp8, w_all_f32, cache_aot, pt128, l128, o128, scratch128, live_t,
                scalars=(128, table_width, table_width),
            )
            assert torch.equal(o64[:live], o128[:live]), f"{out_space} live={live}: m64 != m128"
            if live < 64:
                assert torch.equal(o64[live:], torch.full_like(o64[live:], -77))
            assert torch.equal(o128[live:], torch.full_like(o128[live:], -77))

        # Full live=128 on m128 + compare against M2-C dsa_indexer prepared API
        live_t.fill_(128)
        o128 = torch.empty((128, 2048), device=dev, dtype=torch.int32)
        prog_d128.launch(
            q_all_fp8, w_all_f32, cache_aot, pt_all, lens_all, o128, scratch128, live_t,
            scalars=(128, table_width, table_width),
        )
        # Verify <=2048 dense causal exactness (row 0 -> all -1, row 4 -> 0..2047 logical)
        assert (o128[0] == -1).all()
        if out_space == "logical":
            assert torch.equal(o128[4], torch.arange(2048, device=dev, dtype=torch.int32))
            assert torch.equal(o128[2, :17], torch.arange(17, device=dev, dtype=torch.int32))
            assert (o128[2, 17:] == -1).all()

        # Compare against M2-C prepared dsa_indexer Plan
        caps = dsa_indexer.Caps(
            device=dev,
            num_q_heads=geom.index_heads,
            max_q_rows=128,
            max_page_table_width=max_pages,
            topk=2048,
            mode="decode",
            output_index_space=out_space,
            route="paged_tiled",
        )
        ref_out = torch.empty((128, 2048), device=dev, dtype=torch.int32)
        act_w = torch.tensor([table_width * page_size], device=dev, dtype=torch.int32)
        inv = dsa_indexer.invocation_from_tensors(
            caps,
            q_fp8=q_all_fp8,
            query_weights=w_all_f32,
            index_k_cache=cache_aot,
            page_table=pt_all,
            cache_lengths=lens_all,
            active_width=act_w,
            output_indices=ref_out,
        )
        plan_idx = dsa_indexer.plan(caps, invocation=inv)
        req_idx = plan_idx.request(
            name=f"idx_ref_{geom.name}_{out_space}",
            prepare_call=lambda _s: PreparedCall(run=lambda: None),
        )
        with PreparationSession(device=dev, autotune=False) as sess:
            sess.prepare((req_idx,))
            idx_specs = dsa_indexer.scratch_specs(plan_idx, device=q_all_fp8.device)
            ref_scratch = torch.zeros(idx_specs[0].shape, device=dev, dtype=idx_specs[0].dtype)
            dsa_indexer.run(
                dsa_indexer.bind(
                    plan_idx,
                    scratch=ref_scratch,
                    q_fp8=q_all_fp8,
                    query_weights=w_all_f32,
                    index_k_cache=cache_aot,
                    page_table=pt_all,
                    cache_lengths=lens_all,
                    active_width=act_w,
                    output_indices=ref_out,
                )
            )
        assert torch.equal(o128, ref_out)

    # --- 5) Prefill index_topk (shared page table) + exact lower-ID tie-break test ---
    prog_pf = compile_nemochonk_index_topk_aot(
        num_heads=geom.index_heads,
        max_rows=256,
        max_pages=max_pages,
        mode="prefill",
        topk=2048,
        output_index_space="logical",
        live_rows=False,
    )
    pf_scratch = torch.zeros((prog_pf.scratch_bytes(256)["scratch"],), device=dev, dtype=torch.uint8)
    # Zero Q -> all scores == 0.0 -> exact lower-ID tie-break MUST pick 0..2047 in ascending order!
    q_zero = torch.zeros((16, geom.index_heads, 128), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    w_ones = torch.ones((16, geom.index_heads), device=dev, dtype=torch.float32)
    pf_lens = torch.full((16,), total_k, device=dev, dtype=torch.int32)
    pf_out = torch.empty((16, 2048), device=dev, dtype=torch.int32)
    prog_pf.launch(
        q_zero, w_ones, cache_aot, perm_pages[:table_width].contiguous(), pf_lens, pf_out, pf_scratch,
        scalars=(16, table_width, 0),
    )
    expected_tie = torch.arange(2048, device=dev, dtype=torch.int32).unsqueeze(0).expand(16, 2048)
    assert torch.equal(pf_out, expected_tie)

    # Non-zero prefill matches decode bit-for-bit on same queries & lengths
    pf_out2 = torch.empty((64, 2048), device=dev, dtype=torch.int32)
    prog_pf.launch(
        q_all_fp8[:64], w_all_f32[:64], cache_aot, perm_pages[:table_width].contiguous(),
        lens_all[:64], pf_out2, pf_scratch, scalars=(64, table_width, 0),
    )
    prog_d64_log = compile_nemochonk_index_topk_aot(
        num_heads=geom.index_heads, max_rows=64, max_pages=max_pages,
        mode="decode", topk=2048, output_index_space="logical", live_rows=False,
    )
    d_scratch = torch.zeros((prog_d64_log.scratch_bytes(64)["scratch"],), device=dev, dtype=torch.uint8)
    d_out2 = torch.empty((64, 2048), device=dev, dtype=torch.int32)
    prog_d64_log.launch(
        q_all_fp8[:64], w_all_f32[:64], cache_aot, pt_all[:64], lens_all[:64], d_out2, d_scratch,
        scalars=(64, table_width, table_width),
    )
    assert torch.equal(pf_out2, d_out2)


@requires_cuda
@pytest.mark.parametrize("geom", [NEMOCHONK_NANO_ATTN, NEMOCHONK_FLASH_ATTN], ids=["nano", "flash"])
@pytest.mark.parametrize("kv_format", ["fp8", "bf16"])
def test_gpu_kv_cache_write_and_sparse_mqa_parity_and_invariance(
    geom: NemoChonkAttnGeometry, kv_format: str
):
    ops = _load_nemochonk_ops()
    dev = torch.device("cuda")
    torch.manual_seed(400 + geom.hidden + (1 if kv_format == "fp8" else 0))

    page_size = 64
    num_pages = 48
    total_k = 2400
    sm_scale = geom.softmax_scale
    scale_floor = 1e-4

    # High-signal Q/K (std ~ 2.5 nats on QK^T) so softmax is sharp and catches any addressing/scale bug.
    k_bf16 = (torch.randn((total_k, 256), device=dev, dtype=torch.bfloat16) * 1.1).contiguous()
    v_bf16 = torch.randn((total_k, 256), device=dev, dtype=torch.bfloat16).contiguous()
    perm_pages = torch.randperm(num_pages, device=dev, dtype=torch.int32)
    pos = torch.arange(total_k, device=dev, dtype=torch.int32)
    slots = perm_pages[pos // page_size] * page_size + (pos % page_size)
    # Include negative sentinel slot to verify skip safety
    k_ext = torch.cat([k_bf16, torch.randn((1, 256), device=dev, dtype=torch.bfloat16)], dim=0)
    v_ext = torch.cat([v_bf16, torch.randn((1, 256), device=dev, dtype=torch.bfloat16)], dim=0)
    slots_ext = torch.cat([slots, torch.tensor([-1], device=dev, dtype=torch.int32)], dim=0)

    # --- 1) KV cache write parity vs M2-C API + ops.quantize_fp8_kv_rows + cache.rs ---
    prog_kw = compile_nemochonk_kv_cache_write_aot(
        kv_format=kv_format, page_size=page_size, live_rows=False
    )
    if kv_format == "fp8":
        kv_aot = torch.full((num_pages, page_size, 528), 0x3C, device=dev, dtype=torch.uint8)
        kv_m2c = kv_aot.clone()
        prog_kw.launch(k_ext, v_ext, kv_aot, slots_ext, scalars=(total_k + 1, scale_floor))
        sparse_mqa.write_fp8_kv_cache(k_ext, v_ext, kv_m2c, slots_ext, scale_floor=scale_floor)
        assert torch.equal(kv_aot, kv_m2c)

        # Verify exact byte layout against authoritative ops.quantize_fp8_kv_rows (cache.rs 528B contract)
        ref_packed = ops.quantize_fp8_kv_rows(k_bf16, v_bf16, scale_floor=scale_floor)
        for t in (0, 63, 64, 1234, total_k - 1):
            sl = int(slots[t].item())
            pid, sip = sl // page_size, sl % page_size
            assert torch.equal(kv_aot[pid, sip], ref_packed[t])
    else:
        kv_aot = torch.full((num_pages, page_size, 512), -5.0, device=dev, dtype=torch.bfloat16)
        kv_m2c = kv_aot.clone()
        prog_kw.launch(k_ext, v_ext, kv_aot, slots_ext, scalars=(total_k + 1,))
        sparse_mqa.write_bf16_kv_cache(k_ext, v_ext, kv_m2c, slots_ext)
        assert torch.equal(kv_aot, kv_m2c)

    # --- 2) Chain end-to-end from index_topk logical output into sparse_mqa ---
    table_width = (total_k + page_size - 1) // page_size
    block_table = perm_pages[:table_width].unsqueeze(0).contiguous()
    q_all = (torch.randn((128, geom.dsa_q_heads, 256), device=dev, dtype=torch.bfloat16) * 0.9).contiguous()
    req_ids = torch.zeros((128,), device=dev, dtype=torch.int32)
    lens_list = [1, 19, 128, 1024, 2048, 2200, total_k, 0] * 16
    seqlens = torch.tensor(lens_list[:128], device=dev, dtype=torch.int32)

    # Produce realistic logical topk_indices via compile_nemochonk_index_topk_aot
    idx_k_cache = torch.zeros((num_pages, page_size * 132), device=dev, dtype=torch.uint8)
    idx_keys = torch.randn((total_k, 128), device=dev, dtype=torch.bfloat16)
    idx_kw = compile_nemochonk_index_k_write_aot(page_size=page_size, live_rows=False)
    idx_kw.launch(
        idx_keys,
        torch.ones((128,), device=dev, dtype=torch.bfloat16),
        torch.zeros((128,), device=dev, dtype=torch.bfloat16),
        idx_k_cache,
        slots,
        scalars=(total_k, geom.index_norm_eps, 1e-10),
    )
    idx_q_raw = torch.randn((128, geom.index_heads, 128), device=dev, dtype=torch.bfloat16)
    idx_w_raw = torch.randn((128, geom.index_heads), device=dev, dtype=torch.bfloat16)
    idx_q_fp8, idx_w_f32 = dsa_indexer.quantize_nope_q_fp8(idx_q_raw, idx_w_raw)
    prog_idx = compile_nemochonk_index_topk_aot(
        num_heads=geom.index_heads,
        max_rows=128,
        max_pages=num_pages,
        mode="decode",
        topk=2048,
        output_index_space="logical",
        live_rows=False,
    )
    idx_scratch = torch.zeros((prog_idx.scratch_bytes(128)["scratch"],), device=dev, dtype=torch.uint8)
    topk_indices = torch.empty((128, 2048), device=dev, dtype=torch.int32)
    prog_idx.launch(
        idx_q_fp8,
        idx_w_f32,
        idx_k_cache,
        block_table.expand(128, table_width).contiguous(),
        seqlens,
        topk_indices,
        idx_scratch,
        scalars=(128, table_width, table_width),
    )

    # Compile decode m64 & m128 (live_rows=True) + prefill (live_rows=False) Sparse MQA AOTs
    prog_m64 = compile_nemochonk_sparse_mqa_aot(
        num_q_heads=geom.dsa_q_heads,
        max_rows=64,
        kv_format=kv_format,
        mode="decode",
        selection_mode="sparse",
        live_rows=True,
    )
    prog_m128 = compile_nemochonk_sparse_mqa_aot(
        num_q_heads=geom.dsa_q_heads,
        max_rows=128,
        kv_format=kv_format,
        mode="decode",
        selection_mode="sparse",
        live_rows=True,
    )
    prog_pf = compile_nemochonk_sparse_mqa_aot(
        num_q_heads=geom.dsa_q_heads,
        max_rows=128,
        kv_format=kv_format,
        mode="prefill",
        selection_mode="sparse",
        live_rows=False,
    )
    s64 = torch.empty((prog_m64.scratch_bytes(64)["scratch"],), device=dev, dtype=torch.uint8)
    s128 = torch.empty((prog_m128.scratch_bytes(128)["scratch"],), device=dev, dtype=torch.uint8)
    live_t = torch.zeros((1,), device=dev, dtype=torch.int32)

    # live_rows=0 no-op safety
    o0 = torch.full((64, geom.dsa_q_heads, 256), -4.5, device=dev, dtype=torch.bfloat16)
    prog_m64.launch(
        q_all[:64], kv_aot, block_table, req_ids[:64], topk_indices[:64], seqlens[:64], o0, s64, live_t,
        scalars=(64, num_pages, 1, table_width, 2048, sm_scale),
    )
    assert torch.equal(o0, torch.full_like(o0, -4.5))

    # m64 == m128 bitwise invariance across (1, 4, 17, 64) with poisoned OOB tails
    for live in (1, 4, 17, 64):
        live_t.fill_(live)
        tk64, tk128 = topk_indices[:64].clone(), topk_indices.clone()
        rq64, rq128 = req_ids[:64].clone(), req_ids.clone()
        if live < 64:
            tk64[live:] = 99999999
            rq64[live:] = 999
        tk128[live:] = 99999999
        rq128[live:] = 999
        o64 = torch.full((64, geom.dsa_q_heads, 256), 1.5, device=dev, dtype=torch.bfloat16)
        o128 = torch.full((128, geom.dsa_q_heads, 256), 1.5, device=dev, dtype=torch.bfloat16)
        prog_m64.launch(
            q_all[:64], kv_aot, block_table, rq64, tk64, seqlens[:64], o64, s64, live_t,
            scalars=(64, num_pages, 1, table_width, 2048, sm_scale),
        )
        prog_m128.launch(
            q_all, kv_aot, block_table, rq128, tk128, seqlens, o128, s128, live_t,
            scalars=(128, num_pages, 1, table_width, 2048, sm_scale),
        )
        assert torch.equal(o64[:live], o128[:live]), f"{geom.name}/{kv_format} live={live}: m64 != m128"
        if live < 64:
            assert torch.equal(o64[live:], torch.full_like(o64[live:], 1.5))
        assert torch.equal(o128[live:], torch.full_like(o128[live:], 1.5))

    # Full live=128 on m128: bit-exact vs M2-C sparse_mqa Plan + oracle parity vs ops
    live_t.fill_(128)
    o128 = torch.empty((128, geom.dsa_q_heads, 256), device=dev, dtype=torch.bfloat16)
    prog_m128.launch(
        q_all, kv_aot, block_table, req_ids, topk_indices, seqlens, o128, s128, live_t,
        scalars=(128, num_pages, 1, table_width, 2048, sm_scale),
    )

    plan_mqa = sparse_mqa.plan(
        sparse_mqa.Caps(
            device=dev,
            num_q_heads=geom.dsa_q_heads,
            max_q_rows=128,
            kv_format=kv_format,
            mode="decode",
            selection_mode="sparse",
            page_size=page_size,
            topk=2048,
            has_live_rows=True,
        )
    )
    req_mqa = plan_mqa.request(
        name=f"mqa_{geom.name}_{kv_format}",
        prepare_call=lambda _s: PreparedCall(run=lambda: None),
    )
    m2c_out = torch.empty_like(o128)
    with PreparationSession(device=dev, autotune=False) as sess:
        sess.prepare((req_mqa,))
        m2c_s = torch.empty((sparse_mqa.scratch_specs(plan_mqa)[0].nbytes,), device=dev, dtype=torch.uint8)
        sparse_mqa.run(
            sparse_mqa.bind(
                plan_mqa,
                q=q_all,
                kv_cache=kv_aot,
                block_table=block_table,
                request_ids=req_ids,
                topk_indices=topk_indices,
                cache_seqlens=seqlens,
                scratch=m2c_s,
                output=m2c_out,
                sm_scale=sm_scale,
                live_rows=live_t,
            )
        )
    assert torch.equal(o128, m2c_out)

    # Prefill path (num_splits=1, scratch=None allowed!)
    o_pf = torch.empty_like(o128)
    prog_pf.launch(
        q_all, kv_aot, block_table, req_ids, topk_indices, seqlens, o_pf, None,
        scalars=(128, num_pages, 1, table_width, 2048, sm_scale),
    )

    # Authoritative oracle parity on first 16 rows (covers lengths 1, 19, 128, 1024, 2048, 2200, total_k, 0)
    if kv_format == "fp8":
        k_eff, v_eff = ops.dequantize_fp8_kv_rows(ref_packed, out_dtype=torch.float32)
    else:
        k_eff = k_bf16.float()
        v_eff = v_bf16.float()

    oracle_rows = []
    for r in range(16):
        sl = int(seqlens[r].item())
        idx_r = topk_indices[r]
        valid = (idx_r >= 0) & (idx_r < sl)
        if not valid.any():
            oracle_rows.append(torch.zeros((geom.dsa_q_heads, 256), device=dev, dtype=torch.bfloat16))
            continue
        pos_r = idx_r[valid].long()
        qr = q_all[r].float()  # [H, 256]
        kr = k_eff[pos_r]  # [M, 256]
        vr = v_eff[pos_r]  # [M, 256]
        scores = torch.matmul(qr, kr.T) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        oracle_rows.append(torch.matmul(probs, vr).to(torch.bfloat16))
    oracle = torch.stack(oracle_rows, dim=0)
    _assert_row_cos_rel(o128[:16], oracle, label=f"decode/{geom.name}/{kv_format}")
    _assert_row_cos_rel(o_pf[:16], oracle, label=f"prefill/{geom.name}/{kv_format}")

    # Dense MQA + store_lse=True smoke check
    prog_dense = compile_nemochonk_sparse_mqa_aot(
        num_q_heads=geom.dsa_q_heads,
        max_rows=16,
        kv_format=kv_format,
        mode="decode",
        selection_mode="dense",
        store_lse=True,
        live_rows=False,
    )
    ds = torch.empty((prog_dense.scratch_bytes(16)["scratch"],), device=dev, dtype=torch.uint8)
    o_dense = torch.empty((16, geom.dsa_q_heads, 256), device=dev, dtype=torch.bfloat16)
    lse_dense = torch.empty((16, geom.dsa_q_heads), device=dev, dtype=torch.float32)
    dense_lens = torch.tensor([1, 19, 128, 300] * 4, device=dev, dtype=torch.int32)
    prog_dense.launch(
        q_all[:16], kv_aot, block_table, req_ids[:16], dense_lens, o_dense, lse_dense, ds,
        scalars=(16, num_pages, 1, table_width, sm_scale),
    )
    assert torch.isfinite(o_dense).all() and torch.isfinite(lse_dense).all()


@requires_cuda
@pytest.mark.parametrize("num_q_heads", [8, 24, 40])
def test_gpu_sparse_mqa_tp2_and_general_head_counts(num_q_heads: int):
    """Verify TP2 (H=8) and non-power-of-two head counts (24, 40) match M2-C sparse_mqa bit-for-bit."""
    dev = torch.device("cuda")
    torch.manual_seed(490 + num_q_heads)
    page_size = 64
    num_pages = 8
    total_k = 300
    tw = (total_k + page_size - 1) // page_size
    sm_scale = 256.0 ** -0.5

    k_in = torch.randn((total_k, 256), device=dev, dtype=torch.bfloat16)
    v_in = torch.randn((total_k, 256), device=dev, dtype=torch.bfloat16)
    kv_cache = torch.zeros((num_pages, page_size, 528), device=dev, dtype=torch.uint8)
    slots = torch.arange(total_k, device=dev, dtype=torch.int32)
    compile_nemochonk_kv_cache_write_aot(kv_format="fp8", page_size=page_size).launch(
        k_in, v_in, kv_cache, slots, scalars=(total_k, 0.0)
    )
    q = torch.randn((8, num_q_heads, 256), device=dev, dtype=torch.bfloat16)
    bt = torch.arange(tw, device=dev, dtype=torch.int32).unsqueeze(0).contiguous()
    req_ids = torch.zeros((8,), device=dev, dtype=torch.int32)
    seqlens = torch.full((8,), total_k, device=dev, dtype=torch.int32)
    topk_idx = torch.full((8, 256), -1, device=dev, dtype=torch.int32)
    topk_idx[:, :200] = torch.arange(200, device=dev, dtype=torch.int32).unsqueeze(0)

    prog = compile_nemochonk_sparse_mqa_aot(
        num_q_heads=num_q_heads, max_rows=64, kv_format="fp8", mode="decode", selection_mode="sparse"
    )
    scratch = torch.empty((prog.scratch_bytes(64)["scratch"],), device=dev, dtype=torch.uint8)
    out_aot = torch.empty_like(q)
    prog.launch(
        q, kv_cache, bt, req_ids, topk_idx, seqlens, out_aot, scratch,
        scalars=(8, num_pages, 1, tw, 256, sm_scale),
    )

    plan_mqa = sparse_mqa.plan(
        sparse_mqa.Caps(
            device=dev, num_q_heads=num_q_heads, max_q_rows=64, kv_format="fp8",
            mode="decode", selection_mode="sparse", page_size=page_size, topk=256,
        )
    )
    req_mqa = plan_mqa.request(
        name=f"mqa_gen_h{num_q_heads}",
        prepare_call=lambda _s: PreparedCall(run=lambda: None),
    )
    out_m2c = torch.empty_like(q)
    with PreparationSession(device=dev, autotune=False) as sess:
        sess.prepare((req_mqa,))
        m2c_s = torch.empty((sparse_mqa.scratch_specs(plan_mqa)[0].nbytes,), device=dev, dtype=torch.uint8)
        sparse_mqa.run(
            sparse_mqa.bind(
                plan_mqa, q=q, kv_cache=kv_cache, block_table=bt, request_ids=req_ids,
                topk_indices=topk_idx, cache_seqlens=seqlens, scratch=m2c_s, output=out_m2c, sm_scale=sm_scale,
            )
        )
    assert torch.equal(out_aot, out_m2c)


@requires_cuda
def test_gpu_clamped_relu2_exhaustive_and_invariance():
    ops = _load_nemochonk_ops()
    dev = torch.device("cuda")

    # Exhaustive all 65,536 BF16 bit patterns (1 row of 65,536 -> 256 rows of 256)
    all_bits = torch.arange(65536, device=dev, dtype=torch.int32).to(torch.uint16)
    x_all = all_bits.view(torch.bfloat16).reshape(16, 4096).contiguous()

    for round_before_relu in (False, True):
        for clamp_scale in (16.0, 8.0):
            prog = compile_nemochonk_clamped_relu2_aot(
                width=4096, clamp_scale=clamp_scale, round_before_relu=round_before_relu, live_rows=False
            )
            out = torch.empty_like(x_all)
            prog.launch(x_all, out, scalars=(16,))
            ref = ops.clamped_relu2(x_all, clamp_scale=clamp_scale, round_before_relu=round_before_relu)

            # Bit-exact on all non-NaN inputs; NaN inputs must produce NaN.
            nan_mask = torch.isnan(x_all)
            assert torch.isnan(out[nan_mask]).all()
            assert torch.isnan(ref[nan_mask]).all()
            assert torch.equal(
                out[~nan_mask].view(torch.uint16), ref[~nan_mask].view(torch.uint16)
            ), f"clamped_relu2 mismatch (round={round_before_relu}, scale={clamp_scale})"

            # In-place safety (out == x)
            x_ip = x_all.clone()
            prog.launch(x_ip, x_ip, scalars=(16,))
            assert torch.equal(x_ip[~nan_mask].view(torch.uint16), out[~nan_mask].view(torch.uint16))

    # Nano (12288, 4096) & Flash (22528, 7168) m64 == m128 bitwise invariance + live_rows=0
    for width in (4096, 12288, 7168, 22528):
        prog_live = compile_nemochonk_clamped_relu2_aot(width=width, clamp_scale=16.0, live_rows=True)
        x_full = torch.randn((128, width), device=dev, dtype=torch.bfloat16) * 10.0
        live_t = torch.zeros((1,), device=dev, dtype=torch.int32)

        o0 = torch.full((64, width), -3.5, device=dev, dtype=torch.bfloat16)
        prog_live.launch(x_full[:64], o0, live_t, scalars=(64,))
        assert torch.equal(o0, torch.full_like(o0, -3.5))

        for live in (1, 4, 17, 64):
            live_t.fill_(live)
            o64 = torch.full((64, width), 2.25, device=dev, dtype=torch.bfloat16)
            o128 = torch.full((128, width), 2.25, device=dev, dtype=torch.bfloat16)
            prog_live.launch(x_full[:64], o64, live_t, scalars=(64,))
            prog_live.launch(x_full, o128, live_t, scalars=(128,))
            assert torch.equal(o64[:live], o128[:live])
            if live < 64:
                assert torch.equal(o64[live:], torch.full_like(o64[live:], 2.25))
            assert torch.equal(o128[live:], torch.full_like(o128[live:], 2.25))


@requires_cuda
def test_gpu_cuda_graph_capture_and_frozen_resolution():
    dev = torch.device("cuda")
    torch.manual_seed(555)
    g = NEMOCHONK_NANO_ATTN
    cap = 64
    num_pages = 36
    page_size = 64
    total_k = 2150
    tw = (total_k + page_size - 1) // page_size

    # Precompile every AOT program in the decode chain BEFORE freezing kernel resolution.
    p_wr_r = compile_nemochonk_wide_residual_read_norm_aot(hidden=g.hidden, live_rows=True)
    p_ln = compile_nemochonk_layernorm_bf16_aot(hidden=g.hidden, live_rows=True)
    p_iq = compile_nemochonk_index_q_quant_aot(num_heads=g.index_heads, live_rows=True)
    p_ikw = compile_nemochonk_index_k_write_aot(page_size=page_size, live_rows=True)
    p_topk = compile_nemochonk_index_topk_aot(
        num_heads=g.index_heads, max_rows=cap, max_pages=num_pages, mode="decode",
        topk=2048, output_index_space="logical", live_rows=True,
    )
    p_kvw = compile_nemochonk_kv_cache_write_aot(kv_format="fp8", page_size=page_size, live_rows=True)
    p_mqa = compile_nemochonk_sparse_mqa_aot(
        num_q_heads=g.dsa_q_heads, max_rows=cap, kv_format="fp8", mode="decode",
        selection_mode="sparse", live_rows=True,
    )
    p_wr_wr = compile_nemochonk_wide_residual_write_read_norm_aot(hidden=g.hidden, live_rows=True)
    p_act = compile_nemochonk_clamped_relu2_aot(width=g.shared_inter, live_rows=True)
    p_wr_w = compile_nemochonk_wide_residual_write_aot(hidden=g.hidden, live_rows=True)

    # Static buffers for graph capture & replay
    streams_in = torch.randn((cap, g.wide_width), device=dev, dtype=torch.bfloat16)
    streams_mid = torch.empty_like(streams_in)
    streams_out = torch.empty_like(streams_in)
    rd_logit = torch.randn((3,), device=dev, dtype=torch.bfloat16)
    wr_logit = torch.randn((3,), device=dev, dtype=torch.bfloat16)
    ret_logit = torch.randn((3,), device=dev, dtype=torch.bfloat16)
    nw = torch.randn((g.hidden,), device=dev, dtype=torch.bfloat16)
    ln_w = torch.randn((g.hidden,), device=dev, dtype=torch.bfloat16)
    ln_b = torch.randn((g.hidden,), device=dev, dtype=torch.bfloat16)
    normed = torch.empty((cap, g.hidden), device=dev, dtype=torch.bfloat16)
    ln_out = torch.empty((cap, g.hidden), device=dev, dtype=torch.bfloat16)
    q_idx_bf16 = torch.randn((cap, g.index_heads, 128), device=dev, dtype=torch.bfloat16)
    w_idx_bf16 = torch.randn((cap, g.index_heads), device=dev, dtype=torch.bfloat16)
    q_idx_fp8 = torch.empty((cap, g.index_heads, 128), device=dev, dtype=torch.float8_e4m3fn)
    w_idx_f32 = torch.empty((cap, g.index_heads), device=dev, dtype=torch.float32)
    k_idx_new = torch.randn((cap, 128), device=dev, dtype=torch.bfloat16)
    kn_w = torch.ones((128,), device=dev, dtype=torch.bfloat16)
    kn_b = torch.zeros((128,), device=dev, dtype=torch.bfloat16)
    idx_cache = torch.zeros((num_pages, page_size * 132), device=dev, dtype=torch.uint8)
    kv_cache = torch.zeros((num_pages, page_size, 528), device=dev, dtype=torch.uint8)
    slots_new = torch.arange(total_k - cap, total_k, device=dev, dtype=torch.int32)
    pt = torch.arange(tw, device=dev, dtype=torch.int32).unsqueeze(0).expand(cap, tw).contiguous()
    seqlens = torch.full((cap,), total_k, device=dev, dtype=torch.int32)
    topk_out = torch.empty((cap, 2048), device=dev, dtype=torch.int32)
    idx_scratch = torch.zeros((p_topk.scratch_bytes(cap)["scratch"],), device=dev, dtype=torch.uint8)
    mqa_scratch = torch.empty((p_mqa.scratch_bytes(cap)["scratch"],), device=dev, dtype=torch.uint8)
    q_mqa = torch.randn((cap, g.dsa_q_heads, 256), device=dev, dtype=torch.bfloat16)
    k_new = torch.randn((cap, 256), device=dev, dtype=torch.bfloat16)
    v_new = torch.randn((cap, 256), device=dev, dtype=torch.bfloat16)
    req_ids = torch.zeros((cap,), device=dev, dtype=torch.int32)
    mqa_out = torch.empty((cap, g.dsa_q_heads, 256), device=dev, dtype=torch.bfloat16)
    ffn_in = torch.empty((cap, g.hidden), device=dev, dtype=torch.bfloat16)
    ffn_h = torch.randn((cap, g.shared_inter), device=dev, dtype=torch.bfloat16)
    ffn_act = torch.empty_like(ffn_h)
    live_t = torch.tensor([17], device=dev, dtype=torch.int32)

    def run_chain():
        p_wr_r.launch(streams_in, rd_logit, nw, normed, live_t, scalars=(cap, g.norm_eps))
        p_ln.launch(normed, ln_w, ln_b, ln_out, live_t, scalars=(cap, g.index_norm_eps))
        p_iq.launch(
            q_idx_bf16, w_idx_bf16, q_idx_fp8, w_idx_f32, live_t,
            scalars=(cap, g.index_weights_scale, 1e-10),
        )
        p_ikw.launch(
            k_idx_new, kn_w, kn_b, idx_cache, slots_new, live_t,
            scalars=(cap, g.index_norm_eps, 1e-10),
        )
        p_topk.launch(
            q_idx_fp8, w_idx_f32, idx_cache, pt, seqlens, topk_out, idx_scratch, live_t,
            scalars=(cap, tw, tw),
        )
        p_kvw.launch(k_new, v_new, kv_cache, slots_new, live_t, scalars=(cap, 0.0))
        p_mqa.launch(
            q_mqa, kv_cache, pt[:1], req_ids, topk_out, seqlens, mqa_out, mqa_scratch, live_t,
            scalars=(cap, num_pages, 1, tw, 2048, g.softmax_scale),
        )
        p_wr_wr.launch(
            streams_in, ln_out, wr_logit, ret_logit, streams_mid, rd_logit, nw, ffn_in, live_t,
            scalars=(cap, 0.05, g.norm_eps),
        )
        p_act.launch(ffn_h, ffn_act, live_t, scalars=(cap,))
        p_wr_w.launch(
            streams_mid, ffn_in, wr_logit, ret_logit, streams_out, live_t, scalars=(cap, 0.05)
        )

    # Warmup + capture under frozen kernel resolution (proves zero runtime compile!)
    with kernel_resolution_guard("frozen"):
        run_chain()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_chain()

        for live in (0, 1, 7, 17, 64):
            live_t.fill_(live)
            alloc_before = torch.cuda.memory_allocated(dev)
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_allocated(dev)
            assert alloc_after == alloc_before, "CUDA graph replay allocated GPU memory"
            g_mqa = mqa_out[:live].clone()
            g_act = ffn_act[:live].clone()
            g_str = streams_out[:live].clone()

            # Eager reference under frozen guard must match bit-for-bit
            run_chain()
            torch.cuda.synchronize()
            assert torch.equal(g_mqa, mqa_out[:live])
            assert torch.equal(g_act, ffn_act[:live])
            assert torch.equal(g_str, streams_out[:live])


@requires_cuda
def test_gpu_big_pid_int64_overflow():
    """Verify 64-bit Int64 pool addressing past 2^31 / stride AND > 8 GiB byte offset."""
    dev = torch.device("cuda")
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    if free_bytes < 12 * (1 << 30):
        pytest.skip(f"requires >= 12 GiB free GPU VRAM for >8 GiB big-pid test, got {free_bytes / (1 << 30):.1f} GiB")

    torch.manual_seed(777)
    page_size = 64
    num_tokens = 140
    live_pages = (num_tokens + page_size - 1) // page_size  # 3 pages

    # --- A) FP8 KV cache write + Sparse MQA past > 8.5 GiB (stride = 33,792 B/page) ---
    # 2^31 / 33792 = 63,550 pages; 2^33 / 33792 = 254,200 pages -> place live pages at 262,000 (~8.85 GiB!)
    fp8_total_pages = 263_000
    fp8_hi_pages = torch.tensor([262_100, 262_450, 262_990], device=dev, dtype=torch.int32)
    assert int(fp8_hi_pages[0].item()) * (page_size * 528) > 8 * (1 << 30)

    k_in = torch.randn((num_tokens, 256), device=dev, dtype=torch.bfloat16)
    v_in = torch.randn((num_tokens, 256), device=dev, dtype=torch.bfloat16)
    q_in = torch.randn((4, 16, 256), device=dev, dtype=torch.bfloat16)
    pos = torch.arange(num_tokens, device=dev, dtype=torch.int32)
    lo_pages = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    slots_lo = lo_pages[pos // page_size] * page_size + (pos % page_size)
    slots_hi = fp8_hi_pages[pos // page_size] * page_size + (pos % page_size)
    topk_idx = torch.full((4, 2048), -1, device=dev, dtype=torch.int32)
    topk_idx[:, :num_tokens] = pos.unsqueeze(0)
    seqlens = torch.full((4,), num_tokens, device=dev, dtype=torch.int32)
    req_ids = torch.zeros((4,), device=dev, dtype=torch.int32)
    sm_scale = 256.0 ** -0.5

    p_kvw_fp8 = compile_nemochonk_kv_cache_write_aot(kv_format="fp8", page_size=page_size)
    p_mqa_fp8_d = compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=64, kv_format="fp8", mode="decode")
    p_mqa_fp8_p = compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=64, kv_format="fp8", mode="prefill")
    mqa_s = torch.empty((p_mqa_fp8_d.scratch_bytes(64)["scratch"],), device=dev, dtype=torch.uint8)

    kv_lo = torch.zeros((4, page_size, 528), device=dev, dtype=torch.uint8)
    p_kvw_fp8.launch(k_in, v_in, kv_lo, slots_lo, scalars=(num_tokens, 0.0))
    out_lo_d = torch.empty_like(q_in)
    out_lo_p = torch.empty_like(q_in)
    p_mqa_fp8_d.launch(
        q_in, kv_lo, lo_pages.unsqueeze(0), req_ids, topk_idx, seqlens, out_lo_d, mqa_s,
        scalars=(4, 4, 1, live_pages, 2048, sm_scale),
    )
    p_mqa_fp8_p.launch(
        q_in, kv_lo, lo_pages.unsqueeze(0), req_ids, topk_idx, seqlens, out_lo_p, None,
        scalars=(4, 4, 1, live_pages, 2048, sm_scale),
    )

    kv_hi = torch.empty((fp8_total_pages, page_size, 528), device=dev, dtype=torch.uint8)
    p_kvw_fp8.launch(k_in, v_in, kv_hi, slots_hi, scalars=(num_tokens, 0.0))
    out_hi_d = torch.empty_like(q_in)
    out_hi_p = torch.empty_like(q_in)
    p_mqa_fp8_d.launch(
        q_in, kv_hi, fp8_hi_pages.unsqueeze(0), req_ids, topk_idx, seqlens, out_hi_d, mqa_s,
        scalars=(4, fp8_total_pages, 1, live_pages, 2048, sm_scale),
    )
    p_mqa_fp8_p.launch(
        q_in, kv_hi, fp8_hi_pages.unsqueeze(0), req_ids, topk_idx, seqlens, out_hi_p, None,
        scalars=(4, fp8_total_pages, 1, live_pages, 2048, sm_scale),
    )
    assert torch.equal(out_hi_d, out_lo_d)
    assert torch.equal(out_hi_p, out_lo_p)
    del kv_hi
    gc.collect()
    torch.cuda.empty_cache()

    # --- B) BF16 KV cache write + Sparse MQA past > 8.5 GiB (stride = 65,536 B/page) ---
    # 2^31 / 65536 = 32,768 pages; 2^33 / 65536 = 131,072 pages -> place live pages at 135,000 (~8.85 GiB!)
    bf16_total_pages = 136_000
    bf16_hi_pages = torch.tensor([135_100, 135_400, 135_990], device=dev, dtype=torch.int32)
    assert int(bf16_hi_pages[0].item()) * (page_size * 1024) > 8 * (1 << 30)
    slots_hi_bf16 = bf16_hi_pages[pos // page_size] * page_size + (pos % page_size)

    p_kvw_bf16 = compile_nemochonk_kv_cache_write_aot(kv_format="bf16", page_size=page_size)
    p_mqa_bf16_d = compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=64, kv_format="bf16", mode="decode")
    p_mqa_bf16_p = compile_nemochonk_sparse_mqa_aot(num_q_heads=16, max_rows=64, kv_format="bf16", mode="prefill")

    kv_lo_b = torch.zeros((4, page_size, 512), device=dev, dtype=torch.bfloat16)
    p_kvw_bf16.launch(k_in, v_in, kv_lo_b, slots_lo, scalars=(num_tokens,))
    ob_lo_d = torch.empty_like(q_in)
    ob_lo_p = torch.empty_like(q_in)
    p_mqa_bf16_d.launch(
        q_in, kv_lo_b, lo_pages.unsqueeze(0), req_ids, topk_idx, seqlens, ob_lo_d, mqa_s,
        scalars=(4, 4, 1, live_pages, 2048, sm_scale),
    )
    p_mqa_bf16_p.launch(
        q_in, kv_lo_b, lo_pages.unsqueeze(0), req_ids, topk_idx, seqlens, ob_lo_p, None,
        scalars=(4, 4, 1, live_pages, 2048, sm_scale),
    )

    kv_hi_b = torch.empty((bf16_total_pages, page_size, 512), device=dev, dtype=torch.bfloat16)
    p_kvw_bf16.launch(k_in, v_in, kv_hi_b, slots_hi_bf16, scalars=(num_tokens,))
    ob_hi_d = torch.empty_like(q_in)
    ob_hi_p = torch.empty_like(q_in)
    p_mqa_bf16_d.launch(
        q_in, kv_hi_b, bf16_hi_pages.unsqueeze(0), req_ids, topk_idx, seqlens, ob_hi_d, mqa_s,
        scalars=(4, bf16_total_pages, 1, live_pages, 2048, sm_scale),
    )
    p_mqa_bf16_p.launch(
        q_in, kv_hi_b, bf16_hi_pages.unsqueeze(0), req_ids, topk_idx, seqlens, ob_hi_p, None,
        scalars=(4, bf16_total_pages, 1, live_pages, 2048, sm_scale),
    )
    assert torch.equal(ob_hi_d, ob_lo_d)
    assert torch.equal(ob_hi_p, ob_lo_p)
    del kv_hi_b
    gc.collect()
    torch.cuda.empty_cache()

    # --- C) Indexer K write + Indexer score+topk (decode & prefill) past > 8.5 GiB (stride = 8,448 B/page) ---
    # 2^31 / 8448 = 254,185 pages; 2^33 / 8448 = 1,016,740 pages -> place live pages past 1,030,000 (~8.70 GiB!)
    idx_total_pages = 1_040_000
    idx_num_tokens = 2200  # > 2048 so sparse topk exercises real scores at >8 GiB!
    idx_live_pages = (idx_num_tokens + page_size - 1) // page_size  # 35 pages
    idx_hi_pages = torch.arange(
        1_035_000, 1_035_000 + idx_live_pages, device=dev, dtype=torch.int32
    )
    assert int(idx_hi_pages[0].item()) * (page_size * 132) > 8 * (1 << 30)
    idx_lo_pages = torch.arange(idx_live_pages, device=dev, dtype=torch.int32)
    idx_pos = torch.arange(idx_num_tokens, device=dev, dtype=torch.int32)
    idx_slots_lo = idx_lo_pages[idx_pos // page_size] * page_size + (idx_pos % page_size)
    idx_slots_hi = idx_hi_pages[idx_pos // page_size] * page_size + (idx_pos % page_size)

    idx_keys = torch.randn((idx_num_tokens, 128), device=dev, dtype=torch.bfloat16)
    kn_w = torch.randn((128,), device=dev, dtype=torch.bfloat16)
    kn_b = torch.randn((128,), device=dev, dtype=torch.bfloat16)
    iq_bf16 = torch.randn((4, 4, 128), device=dev, dtype=torch.bfloat16)
    iw_bf16 = torch.randn((4, 4), device=dev, dtype=torch.bfloat16)
    iq_fp8, iw_f32 = dsa_indexer.quantize_nope_q_fp8(iq_bf16, iw_bf16)
    idx_lens = torch.full((4,), idx_num_tokens, device=dev, dtype=torch.int32)

    p_ikw = compile_nemochonk_index_k_write_aot(page_size=page_size)
    p_itk_d = compile_nemochonk_index_topk_aot(
        num_heads=4, max_rows=64, max_pages=idx_live_pages, mode="decode", topk=2048
    )
    p_itk_p = compile_nemochonk_index_topk_aot(
        num_heads=4, max_rows=64, max_pages=idx_live_pages, mode="prefill", topk=2048
    )
    itk_sd = torch.zeros((p_itk_d.scratch_bytes(64)["scratch"],), device=dev, dtype=torch.uint8)
    itk_sp = torch.zeros((p_itk_p.scratch_bytes(64)["scratch"],), device=dev, dtype=torch.uint8)

    ic_lo = torch.zeros((idx_live_pages, page_size * 132), device=dev, dtype=torch.uint8)
    p_ikw.launch(idx_keys, kn_w, kn_b, ic_lo, idx_slots_lo, scalars=(idx_num_tokens, 1e-6, 1e-10))
    io_lo_d = torch.empty((4, 2048), device=dev, dtype=torch.int32)
    io_lo_p = torch.empty((4, 2048), device=dev, dtype=torch.int32)
    p_itk_d.launch(
        iq_fp8, iw_f32, ic_lo, idx_lo_pages.unsqueeze(0).expand(4, idx_live_pages).contiguous(),
        idx_lens, io_lo_d, itk_sd, scalars=(4, idx_live_pages, idx_live_pages),
    )
    p_itk_p.launch(
        iq_fp8, iw_f32, ic_lo, idx_lo_pages, idx_lens, io_lo_p, itk_sp,
        scalars=(4, idx_live_pages, 0),
    )

    ic_hi = torch.empty((idx_total_pages, page_size * 132), device=dev, dtype=torch.uint8)
    p_ikw.launch(idx_keys, kn_w, kn_b, ic_hi, idx_slots_hi, scalars=(idx_num_tokens, 1e-6, 1e-10))
    io_hi_d = torch.empty((4, 2048), device=dev, dtype=torch.int32)
    io_hi_p = torch.empty((4, 2048), device=dev, dtype=torch.int32)
    p_itk_d.launch(
        iq_fp8, iw_f32, ic_hi, idx_hi_pages.unsqueeze(0).expand(4, idx_live_pages).contiguous(),
        idx_lens, io_hi_d, itk_sd, scalars=(4, idx_live_pages, idx_live_pages),
    )
    p_itk_p.launch(
        iq_fp8, iw_f32, ic_hi, idx_hi_pages, idx_lens, io_hi_p, itk_sp,
        scalars=(4, idx_live_pages, 0),
    )
    assert torch.equal(io_hi_d, io_lo_d)
    assert torch.equal(io_hi_p, io_lo_p)
    del ic_hi
    gc.collect()
    torch.cuda.empty_cache()
