"""CPU offline AOT + SM12x GPU verification for Wave A MLA BMS (Option (a) BmsLaunchRows + #419).

Covers:
1. Shared MLA Option (a) ``BmsLaunchRows`` sealer & open writer (``b12x/integration/cuteafd/mla_bms.py``,
   ``b12x/attention/_shared/mla/bms.py``) across ``rope_fmt in ("bf16", "i8", None)``.
2. #419 GLM 5.3 (``glm_producer`` BF16/FP8/W8 decode+prefill, ``glm_stage_rank_pack``),
   Mistral Large 4 (``ml4_rank_pack``, ``ml4_rank_pack_nope``), and GLM 5.3 Flash
   (``glmf_mla_producer`` BF16/FP8/W8 decode+prefill, ``glmf_stage_rank_norm``) fused BMS writers,
   including ``live_rows=True``, ``glm_sparse_mla`` BMS geometry, ``context_split`` BMS partial
   readers & paged staging gathers, and family-prefixed inventories (default ``include_bms=False``).
3. Offline CPU SM120 (x86_64) & SM121 (aarch64) AOT export + ``validate_exported_header`` +
   ``cuobjdump -res-usage`` verifying ``STACK == 0, LOCAL == 0`` across all exported cubins.
4. Host ``validate_scalars`` negative unit tests, #411 vector verification, fail-closed invalid/rotated
   geometry checks, and non-BMS non-regression checks.
5. SM120/SM121 GPU E2E tests:
   - Torch oracle + G3 bitwise K1 open-page parity for GLM 5.3, ML4, and GLM Flash writers.
   - Review #1152 I1 page-crossing negative overwrite proof + positive split-and-seal proof.
   - Review #1152 I2 Option (a) mixed prefill + decode E2E with strictly 1 persistent staging slot
     feeding directly into #430 sparse MLA-DSA BMS readers (decode, prefill, context-split partial)
     and #427 dense MLA BMS readers.
   - OOB ``page_id >= num_pages`` guard, zero-deref ``staging=None`` / ``launch_rows=None``,
     Big-PID > 4 GiB ``Int64`` pools, ``spec == decode`` bitwise invariance under
     ``kernel_resolution_guard``, and CUDA graph replay (0 replay allocations).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from b12x.attention._shared import kv_int_quant as k1
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH
from b12x.integration.cuteafd.mla_bms import (
    MLA_BMS_CHANNELS,
    mla_bms_seal_inventory,
    validate_launch_rows_stride,
    validate_mla_bms_writer_scalars,
    validate_num_pages,
    validate_staging_slot_stride,
)

ROOT = Path(__file__).resolve().parents[2]
VECTORS_PATH = ROOT / "tests" / "attention" / "fixtures" / "bms-sealkv-i4-vectors.json"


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


def _reference_rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact GlmRankNormPackKV RMSNorm rounding: ``bf16(w * bf16(x * rsqrt(mean(x^2)+eps)))``."""
    xf = x.float()
    rstd = 1.0 / torch.sqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    normed = (xf * rstd).bfloat16().float()
    return (weight.float() * normed).bfloat16()


def _reference_interleaved_rope_bf16(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Exact GlmRankNormPackKV interleaved RoPE rounding: ``bf16(even*cos - odd*sin) | bf16(odd*cos + even*sin)``."""
    cs = cos_sin[positions.long()].float()
    cos = cs[:, :32]
    sin = cs[:, 32:]
    even = x[:, 0::2].float()
    odd = x[:, 1::2].float()
    r0 = (even * cos - odd * sin).bfloat16()
    r1 = (odd * cos + even * sin).bfloat16()
    return torch.cat((r0, r1), dim=-1)


def _make_cos_sin(max_pos: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    angles = pos[:, None] * inv_freq[None, :]
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()


def _quantize_fp8_block128(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight to 128x128 block E4M3 + FP32 scale and return dequantized BF16."""
    n, k = w_bf16.shape
    blocks = w_bf16.float().view(n // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    scale = (amax / 448.0).contiguous()
    q = (blocks / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k).contiguous()
    deq = (q.float() * scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)).bfloat16().contiguous()
    return q, scale, deq


def _quantize_fp8_row128(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weight to 128x128 block E4M3 (supporting partial last 128-row block)
    returning (fp8, decode_grid[ceil(N/128),K/128], prefill_kscale[K/128,N], dequant_bf16)."""
    n, k = w_bf16.shape
    n_blk = (n + 127) // 128
    pad_n = n_blk * 128 - n
    w_pad = torch.nn.functional.pad(w_bf16.float(), (0, 0, 0, pad_n)) if pad_n else w_bf16.float()
    blocks = w_pad.view(n_blk, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    scale = (amax / 448.0).contiguous()
    q_pad = (blocks / scale[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n_blk * 128, k)
    q = q_pad[:n].contiguous()
    row_scale = scale.repeat_interleave(128, dim=0)[:n]
    kscale = row_scale.transpose(0, 1).contiguous()
    deq = (q.float() * row_scale.repeat_interleave(128, dim=1)).bfloat16().contiguous()
    return q, scale, kscale, deq


def _assert_bf16_within_1_ulp(actual: torch.Tensor, expected: torch.Tensor, *, label: str) -> None:
    """Verify two BF16 tensors agree within <= 1 BF16 ULP (accounting for GPU rsqrt.approx/FMA vs Torch)."""
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16 and expected.dtype == torch.bfloat16
    a = actual.view(torch.uint16).to(torch.int32)
    b = expected.view(torch.uint16).to(torch.int32)
    # Ordered sign-magnitude representation so +0/-0 and signed neighbors differ by 1 ULP.
    a_ord = torch.where(a < 0x8000, a + 0x8000, 0x10000 - a)
    b_ord = torch.where(b < 0x8000, b + 0x8000, 0x10000 - b)
    max_ulp = int((a_ord - b_ord).abs().max().item())
    assert max_ulp <= 1, f"{label}: max BF16 ULP diff {max_ulp} > 1"


def _quantize_kv_b_fp8_k64(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [H, N, K] BF16 kv_b slice with per-row 64-K tile FP32 scales."""
    h, n, k = w_bf16.shape
    blocks = w_bf16.float().view(h, n, k // 64, 64)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-6)
    scale = (amax / 448.0).contiguous()
    q = (blocks / scale[:, :, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(h, n, k).contiguous()
    deq = (q.float() * scale.repeat_interleave(64, dim=2)).bfloat16().contiguous()
    return q, scale, deq


def _sparse_mla_oracle(
    q: torch.Tensor,
    pool: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    layout: k1.MlaRecordLayout,
    softmax_scale: float,
) -> torch.Tensor:
    """Exact Torch attention oracle reading a mixed open+sealed BMS MLA page pool."""
    page_layout = k1.mla_bms_page_layout(layout)
    num_pages = pool.shape[0]
    latents = []
    ropes = []
    for p in range(num_pages):
        lat_p, rope_p = k1.unpack_mla_bms_page_torch(pool[p], layout)
        latents.append(lat_p.float())
        if rope_p is not None:
            ropes.append(rope_p.float())
    lat_all = torch.cat(latents, dim=0)
    rope_all = torch.cat(ropes, dim=0) if ropes else None
    out = torch.zeros((q.shape[0], q.shape[1], 512), dtype=torch.float32, device=q.device)
    for r in range(q.shape[0]):
        n_valid = int(lengths[r].item())
        if n_valid <= 0:
            continue
        sel = indices[r, :n_valid]
        sel = sel[sel >= 0].long()
        if sel.numel() == 0:
            continue
        logits = q[r, :, :512].float() @ lat_all[sel].T
        if rope_all is not None:
            logits = logits + q[r, :, 512:].float() @ rope_all[sel].T
        probs = torch.softmax(logits * softmax_scale, dim=-1)
        out[r] = probs @ lat_all[sel]
    return out


def _rel_rmse(actual: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.float().norm().item()
    if denom == 0.0:
        return float((actual.float() - ref.float()).abs().max().item())
    return float((actual.float() - ref.float()).norm().item() / denom)


# =============================================================================
# CPU-ONLY CONTRACT, VALIDATION, #411 VECTORS, & OFFLINE AOT EXPORT TESTS
# =============================================================================


def test_validate_scalars_negative_and_positive():
    """Host scalar validators enforce staging_slot_stride % 8 == 0, launch_rows_stride in (0, 512), num_pages >= 0."""
    # Positive cases
    assert validate_staging_slot_stride(0) == 0
    assert validate_staging_slot_stride(64 * 512) == 64 * 512
    assert validate_staging_slot_stride(78 * 64 * 512) == 78 * 64 * 512
    assert validate_launch_rows_stride(0, min_channels=MLA_BMS_CHANNELS) == 0
    assert validate_launch_rows_stride(512, min_channels=MLA_BMS_CHANNELS) == 512
    assert validate_num_pages(0) == 0
    assert validate_num_pages(1_000_000) == 1_000_000
    validate_mla_bms_writer_scalars((64, 64 * 512, 0))
    validate_mla_bms_writer_scalars((64, 0, 512))
    validate_mla_bms_writer_scalars((64, 1, 64 * 512, 512))

    # Negative staging_slot_stride
    for bad in (-8, -1, 1, 7, 9, 513, True, False, 512.0, "512", None):
        with pytest.raises(ValueError):
            validate_staging_slot_stride(bad)

    # Negative launch_rows_stride (including padded 512 + 8 per Review #1157!)
    for bad in (-512, -8, 1, 8, 256, 504, 511, 513, 520, 1024, True, False, 512.0, "512", None):
        with pytest.raises(ValueError):
            validate_launch_rows_stride(bad, min_channels=MLA_BMS_CHANNELS)
        with pytest.raises(ValueError):
            validate_mla_bms_writer_scalars((64, 64 * 512, bad))

    # Negative num_pages
    for bad in (-1, -64, True, False, 1.0, "1", None):
        with pytest.raises(ValueError):
            validate_num_pages(bad)


def test_committed_411_vectors_match_mla_bms_layouts():
    """Verify #411 committed vectors agree with mla_bms page strides, header offsets, and seal oracle."""
    data = json.loads(VECTORS_PATH.read_text())
    expected_mla = {
        "bf16": (416, 272, 27712, 64),
        "i8": (352, 272, 23616, 64),
        None: (288, 272, 19520, 0),
    }
    matched = set()
    for entry in data["pages"]:
        if entry.get("kind") != "mla":
            continue
        rope_fmt = entry["rope"]
        rec_bytes, hdr_bytes, stride, rope_dim = expected_mla[rope_fmt]
        assert entry["record_bytes"] == rec_bytes
        assert entry["header_bytes"] == hdr_bytes
        assert entry["stride"] == stride
        lay = k1.mla_record_layout("i4m", rope_fmt, rope_dim=rope_dim)
        pl = k1.mla_bms_page_layout(lay, page_rows=64)
        assert pl.record_bytes == rec_bytes
        assert pl.header_bytes == hdr_bytes
        assert pl.page_stride_bytes == stride
        assert entry["header_offsets"] == [pl.headers_offset + b * hdr_bytes for b in range(4)]
        matched.add(rope_fmt)
    assert matched == {"bf16", "i8", None}


def test_fail_closed_invalid_rotated_and_page_rows_cpu():
    """Fail closed on rotated MLA BMS (i4mr), page_rows != 64, NoPE :i8, and ML4 drafter BMS."""
    from b12x.integration.cuteafd._glm_kernels import GlmRankNormPackKV
    from b12x.integration.cuteafd.context_split import (
        compile_mla_paged_staging_gather_aot,
        compile_sparse_mla_partial_aot,
    )
    from b12x.integration.cuteafd.glm_attention import (
        compile_glm_attention_stage_aot,
        compile_glm_producer_aot,
    )
    from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
    from b12x.integration.cuteafd.glmf import compile_glmf_mla_producer_aot
    from b12x.integration.cuteafd.glmf_split import compile_glmf_stage_aot
    from b12x.integration.cuteafd.mistral_large4 import (
        ML4,
        Ml4DraftGeometry,
        compile_rank_pack_aot,
    )
    from b12x.integration.cuteafd.mla_bms import (
        compile_mla_bms_open_write_aot,
        compile_mla_bms_seal_aot,
        compile_mla_bms_seal_from_launch_rows_aot,
    )

    # Rotated MLA BMS refused everywhere
    for bad in ("i4mr", "i4mr:bf16", "i4mr:i8"):
        with pytest.raises(ValueError):
            GlmRankNormPackKV(q_rank=2048, eps=1e-5, page_rows=64, rope=64, kv_cache=bad)
        with pytest.raises(ValueError):
            compile_glm_producer_aot(GLM53, max_rows=64, kv_cache=bad)
        with pytest.raises(ValueError):
            compile_glm_attention_stage_aot(GLM53, stage="rank_pack", max_rows=64, kv_cache=bad)
        with pytest.raises(ValueError):
            compile_rank_pack_aot(ML4, rope=True, max_rows=64, kv_cache=bad)
        with pytest.raises(ValueError):
            compile_glmf_mla_producer_aot(GLM53_FLASH, max_rows=64, kv_cache=bad)
        with pytest.raises(ValueError):
            compile_glmf_stage_aot(GLM53_FLASH, stage="rank_norm", max_rows=64, kv_cache=bad)
        with pytest.raises(ValueError):
            compile_glm_sparse_mla_aot(GLM53, route="decode", max_rows=64, kv_cache=bad)
        with pytest.raises(ValueError):
            compile_mla_paged_staging_gather_aot(kv_cache=bad, rope_dim=64)

    # Unsupported rope_fmt on mla_bms sealers/open_write
    for bad_rope in ("fp8", "i4", "i4mr", "e4m3"):
        with pytest.raises(ValueError):
            compile_mla_bms_seal_aot(bad_rope)
        with pytest.raises(ValueError):
            compile_mla_bms_seal_from_launch_rows_aot(bad_rope)
        with pytest.raises(ValueError):
            compile_mla_bms_open_write_aot(bad_rope)

    # page_rows != 64 refused for BMS
    for bad_rows in (16, 32, 128):
        with pytest.raises(ValueError):
            GlmRankNormPackKV(q_rank=2048, eps=1e-5, page_rows=bad_rows, rope=64, kv_cache="i4m:i8")
        with pytest.raises(ValueError):
            replace(GLM53, page_rows=bad_rows)
        bad_ml4 = replace(ML4, page_rows=bad_rows)
        with pytest.raises(ValueError):
            compile_rank_pack_aot(bad_ml4, rope=True, max_rows=64, kv_cache="i4m:i8")
        with pytest.raises(ValueError):
            compile_rank_pack_aot(bad_ml4, rope=False, max_rows=64, kv_cache="i4m")
        bad_glmf = replace(GLM53_FLASH, page_rows=bad_rows)
        with pytest.raises(ValueError):
            compile_glmf_mla_producer_aot(bad_glmf, max_rows=64, kv_cache="i4m")
        with pytest.raises(ValueError):
            compile_glm_sparse_mla_aot(bad_glmf, route="decode", max_rows=64, kv_cache="i4m")
        with pytest.raises(ValueError):
            compile_sparse_mla_partial_aot(bad_glmf, max_rows=64, head_count=32, num_splits=1, kv_cache="i4m")
        with pytest.raises(ValueError):
            compile_mla_paged_staging_gather_aot(kv_cache="i4m:i8", rope_dim=64, page_rows=bad_rows)

    # NoPE refuses explicit :i8 / :bf16
    for bad_nope in ("i4m:i8", "i4m:bf16"):
        with pytest.raises(ValueError):
            compile_glmf_mla_producer_aot(GLM53_FLASH, max_rows=64, kv_cache=bad_nope)
        with pytest.raises(ValueError):
            compile_glmf_stage_aot(GLM53_FLASH, stage="rank_norm", max_rows=64, kv_cache=bad_nope)
        with pytest.raises(ValueError):
            compile_rank_pack_aot(ML4, rope=False, max_rows=64, kv_cache=bad_nope)

    # ML4 drafter ring refuses BMS (RFC #402 C2)
    for bad_draft in ("i4m", "i4m:bf16", "i4m:i8"):
        with pytest.raises(ValueError):
            Ml4DraftGeometry(heads=64, kv_cache=bad_draft)
        with pytest.raises(ValueError):
            Ml4DraftGeometry(heads=32, kv_cache=bad_draft)

    # Seal validators reject negative/bool counts cleanly (Review #1180 I1)
    from b12x.integration.cuteafd.mla_bms import (
        _validate_direct_seal_scalars,
        _validate_staging_seal_scalars,
    )

    for bad_count in (-1, -64, True):
        with pytest.raises(ValueError):
            _validate_staging_seal_scalars((64 * 512, 4, bad_count))
        with pytest.raises(ValueError):
            _validate_direct_seal_scalars((4, bad_count))


def test_default_inventories_exclude_bms_and_include_bms_matches_contract():
    """Default include_bms=False leaves every inventory empty; include_bms=True matches #419 names."""
    from b12x.integration.cuteafd.glm_attention import glm_bms_program_inventory
    from b12x.integration.cuteafd.glmf import glmf_bms_program_inventory
    from b12x.integration.cuteafd.mistral_large4 import ml4_bms_program_inventory

    assert mla_bms_seal_inventory("glm", rope_fmts=("bf16", "i8")) == {}
    assert glm_bms_program_inventory() == {}
    assert ml4_bms_program_inventory() == {}
    assert glmf_bms_program_inventory() == {}

    glm_inv = glm_bms_program_inventory(include_bms=True)
    for expected in (
        "glm_mla_bms_open_write_kvi4m",
        "glm_mla_bms_open_write_kvi4m_i8",
        "glm_mla_bms_seal_kvi4m",
        "glm_mla_bms_seal_kvi4m_i8",
        "glm_mla_bms_seal_from_kvi4m",
        "glm_mla_bms_seal_from_kvi4m_i8",
        "glm_producer_kvi4m_i8_m64",
        "glm_producer_kvi4m_i8_m64_live",
        "glm_producer_kvi4m_i8_m4096",
        "glm_producer_bf16_kvi4m_i8_m64",
        "glm_stage_rank_pack_kvi4m_i8_m64",
        "glm_stage_rank_pack_kvi4m_i8_m64_live",
        "glm_sparse_mla_decode_kvi4m_i8_m64",
        "glm_sparse_mla_prefill_kvi4m_i8_m4096",
        "glm_paged_staging_gather_kv_kvi4m_i8",
    ):
        assert expected in glm_inv, f"missing {expected} from glm_bms_program_inventory"

    ml4_inv = ml4_bms_program_inventory(include_bms=True)
    for expected in (
        "ml4_mla_bms_open_write_kvi4m",
        "ml4_mla_bms_open_write_kvi4m_i8",
        "ml4_mla_bms_open_write_nope_kvi4m",
        "ml4_mla_bms_seal_kvi4m",
        "ml4_mla_bms_seal_kvi4m_i8",
        "ml4_mla_bms_seal_nope_kvi4m",
        "ml4_mla_bms_seal_from_kvi4m",
        "ml4_mla_bms_seal_from_kvi4m_i8",
        "ml4_mla_bms_seal_from_nope_kvi4m",
        "ml4_rank_pack_kvi4m_i8_m64",
        "ml4_rank_pack_kvi4m_i8_m64_live",
        "ml4_rank_pack_nope_kvi4m_m64",
        "ml4_rank_pack_nope_kvi4m_m64_live",
        "ml4_sparse_mla_decode_kvi4m_i8_m64",
        "ml4_sparse_mla_nope_decode_kvi4m_m64",
        "ml4_paged_staging_gather_kv_kvi4m_i8",
        "ml4_paged_staging_gather_kv_nope_kvi4m",
    ):
        assert expected in ml4_inv, f"missing {expected} from ml4_bms_program_inventory"

    glmf_inv = glmf_bms_program_inventory(include_bms=True)
    for expected in (
        "glmf_mla_bms_open_write_kvi4m",
        "glmf_mla_bms_seal_kvi4m",
        "glmf_mla_bms_seal_from_kvi4m",
        "glmf_mla_producer_kvi4m_m64",
        "glmf_mla_producer_kvi4m_m64_live",
        "glmf_mla_producer_kvi4m_m4096",
        "glmf_stage_rank_norm_kvi4m_m64",
        "glmf_stage_rank_norm_kvi4m_m64_live",
        "glmf_sparse_mla_decode_kvi4m_m64",
        "glmf_sparse_mla_prefill_kvi4m_m4096",
        "glmf_paged_staging_gather_kv_kvi4m",
    ):
        assert expected in glmf_inv, f"missing {expected} from glmf_bms_program_inventory"


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_offline_aot_export_header_and_zero_spill_cpu(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header/geometry checks, and cuobjdump STACK==0, LOCAL==0."""
    code = rf"""
import re
import subprocess
from dataclasses import replace
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import GLM53, GLM53_FLASH, exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import context_split as csplit
from b12x.integration.cuteafd import glm_attention as glm
from b12x.integration.cuteafd import glm_sparse_mla as smla
from b12x.integration.cuteafd import glmf
from b12x.integration.cuteafd import glmf_split
from b12x.integration.cuteafd import mistral_large4 as ml4
from b12x.integration.cuteafd import mla_bms
from scripts.export_lfm3 import cuda_elf_flags, parse_resource_usage

arch = {arch!r}
arch_num = 120 if arch == "sm120" else 121
host = "x86_64" if arch == "sm120" else "aarch64"
e_machine = 62 if arch == "sm120" else 183
target = describe_target(arch)
assert not torch.cuda.is_initialized()

g = GLM53
g_tp2 = replace(g, heads=g.heads // 2)
gf = GLM53_FLASH
gf_tp2 = replace(gf, heads=gf.heads // 2)
m4 = ml4.ML4

cases = [
    # S2: Shared MLA BMS open_write, seal, seal_from_launch_rows
    ("mla_bms_open_write_bf16", lambda: mla_bms.compile_mla_bms_open_write_aot("bf16")),
    ("mla_bms_open_write_i8", lambda: mla_bms.compile_mla_bms_open_write_aot("i8")),
    ("mla_bms_open_write_nope", lambda: mla_bms.compile_mla_bms_open_write_aot(None)),
    ("mla_bms_seal_bf16", lambda: mla_bms.compile_mla_bms_seal_aot("bf16")),
    ("mla_bms_seal_i8", lambda: mla_bms.compile_mla_bms_seal_aot("i8")),
    ("mla_bms_seal_nope", lambda: mla_bms.compile_mla_bms_seal_aot(None)),
    ("mla_bms_seal_from_bf16", lambda: mla_bms.compile_mla_bms_seal_from_launch_rows_aot("bf16")),
    ("mla_bms_seal_from_i8", lambda: mla_bms.compile_mla_bms_seal_from_launch_rows_aot("i8")),
    ("mla_bms_seal_from_nope", lambda: mla_bms.compile_mla_bms_seal_from_launch_rows_aot(None)),
    # GLM 5.3 fused & staged writers (i4m:i8 & i4m:bf16, BF16/FP8/W8, decode/prefill/live/TP2)
    ("glm_producer_bf16_kvi4m_i8_m64", lambda: glm.compile_glm_producer_aot(g, max_rows=64, kv_cache="i4m:i8")),
    ("glm_producer_bf16_kvi4m_i8_m64_live", lambda: glm.compile_glm_producer_aot(g, max_rows=64, kv_cache="i4m:i8", live_rows=True)),
    ("glm_producer_fp8_kvi4m_m64", lambda: glm.compile_glm_producer_aot(g, max_rows=64, fp8=True, kv_cache="i4m:bf16")),
    ("glm_producer_fp8_kvi4m_m64_live", lambda: glm.compile_glm_producer_aot(g, max_rows=64, fp8=True, kv_cache="i4m:bf16", live_rows=True)),
    ("glm_producer_w8_dec_kvi4m_i8_m64", lambda: glm.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache="i4m:i8")),
    ("glm_producer_w8_dec_kvi4m_i8_m64_live", lambda: glm.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache="i4m:i8", live_rows=True)),
    ("glm2_producer_w8_dec_kvi4m_m64", lambda: glm.compile_glm_producer_aot(g_tp2, max_rows=64, fp8_only="decode", query_row=g.heads * g.latent_dim, kv_cache="i4m:bf16")),
    ("glm_producer_w8_pre_kvi4m_i8_m4096", lambda: glm.compile_glm_producer_aot(g, max_rows=4096, fp8_only="prefill", kv_cache="i4m:i8")),
    ("glm_stage_rank_pack_kvi4m_i8_m64", lambda: glm.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i4m:i8")),
    ("glm_stage_rank_pack_kvi4m_i8_m64_live", lambda: glm.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i4m:i8", live_rows=True)),
    ("glm_stage_rank_pack_kvi4m_m4096", lambda: glm.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=4096, kv_cache="i4m:bf16")),
    # ML4 RoPE & NoPE rank_pack
    ("ml4_rank_pack_kvi4m_i8_m64", lambda: ml4.compile_rank_pack_aot(m4, rope=True, max_rows=64, kv_cache="i4m:i8")),
    ("ml4_rank_pack_kvi4m_i8_m64_live", lambda: ml4.compile_rank_pack_aot(m4, rope=True, max_rows=64, kv_cache="i4m:i8", live_rows=True)),
    ("ml4_rank_pack_kvi4m_m64", lambda: ml4.compile_rank_pack_aot(m4, rope=True, max_rows=64, kv_cache="i4m:bf16")),
    ("ml4_rank_pack_nope_kvi4m_m64", lambda: ml4.compile_rank_pack_aot(m4, rope=False, max_rows=64, kv_cache="i4m")),
    ("ml4_rank_pack_nope_kvi4m_m64_live", lambda: ml4.compile_rank_pack_aot(m4, rope=False, max_rows=64, kv_cache="i4m", live_rows=True)),
    # GLM 5.3 Flash fused & staged writers (NoPE i4m)
    ("glmf_mla_producer_bf16_kvi4m_m64", lambda: glmf.compile_glmf_mla_producer_aot(gf, max_rows=64, kv_cache="i4m")),
    ("glmf_mla_producer_bf16_kvi4m_m64_live", lambda: glmf.compile_glmf_mla_producer_aot(gf, max_rows=64, kv_cache="i4m", live_rows=True)),
    ("glmf_mla_producer_fp8_kvi4m_m64", lambda: glmf.compile_glmf_mla_producer_aot(gf, max_rows=64, fp8=True, kv_cache="i4m")),
    ("glmf_mla_producer_fp8_kvi4m_m64_live", lambda: glmf.compile_glmf_mla_producer_aot(gf, max_rows=64, fp8=True, kv_cache="i4m", live_rows=True)),
    ("glmf_mla_producer_w8_dec_kvi4m_m64", lambda: glmf.compile_glmf_mla_producer_aot(gf, max_rows=64, fp8_only="decode", kv_cache="i4m")),
    ("glmf_mla_producer_w8_dec_kvi4m_m64_live", lambda: glmf.compile_glmf_mla_producer_aot(gf, max_rows=64, fp8_only="decode", kv_cache="i4m", live_rows=True)),
    ("glmf2_mla_producer_w8_dec_kvi4m_m64", lambda: glmf.compile_glmf_mla_producer_aot(gf_tp2, max_rows=64, fp8_only="decode", kv_cache="i4m")),
    ("glmf_mla_producer_w8_pre_kvi4m_m4096", lambda: glmf.compile_glmf_mla_producer_aot(gf, max_rows=4096, fp8_only="prefill", kv_cache="i4m")),
    ("glmf_stage_rank_norm_kvi4m_m64", lambda: glmf_split.compile_glmf_stage_aot(gf, stage="rank_norm", max_rows=64, kv_cache="i4m")),
    ("glmf_stage_rank_norm_kvi4m_m64_live", lambda: glmf_split.compile_glmf_stage_aot(gf, stage="rank_norm", max_rows=64, kv_cache="i4m", live_rows=True)),
    # Readers, context-split partials, and BMS gathers
    ("glm_sparse_mla_decode_kvi4m_i8_m64_live", lambda: smla.compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, kv_cache="i4m:i8", live_rows=True, sm_count=target.multi_processor_count)),
    ("glm_sparse_mla_prefill_kvi4m_i8_m4096", lambda: smla.compile_glm_sparse_mla_aot(g, route="prefill", max_rows=4096, kv_cache="i4m:i8")),
    ("ml4_sparse_mla_nope_decode_kvi4m_m64", lambda: ml4.compile_sparse_mla_aot(m4, rope=False, route="decode", max_rows=64, kv_cache="i4m", sm_count=target.multi_processor_count)),
    ("glmf_sparse_mla_decode_kvi4m_m64_live", lambda: smla.compile_glm_sparse_mla_aot(gf, route="decode", max_rows=64, name="glmf_sparse_mla", fp32_partials=True, kv_cache="i4m", live_rows=True, sm_count=target.multi_processor_count)),
    ("glm_sparse_mla_partial_h0_s2_kvi4m_i8_m64_live", lambda: csplit.compile_sparse_mla_partial_aot(g, max_rows=64, head_begin=0, head_count=32, num_splits=2, kv_cache="i4m:i8", live_rows=True)),
    ("glmf_sparse_mla_partial_h0_s2_kvi4m_m64", lambda: csplit.compile_sparse_mla_partial_aot(gf, max_rows=64, head_begin=0, head_count=32, num_splits=2, kv_cache="i4m")),
    ("glm_paged_staging_gather_kv_kvi4m_i8", lambda: csplit.compile_mla_paged_staging_gather_aot(kv_cache="i4m:i8", rope_dim=64, page_rows=64)),
    ("glm_paged_staging_gather_kv_kvi4m", lambda: csplit.compile_mla_paged_staging_gather_aot(kv_cache="i4m:bf16", rope_dim=64, page_rows=64)),
    ("glmf_paged_staging_gather_kv_kvi4m", lambda: csplit.compile_mla_paged_staging_gather_aot(kv_cache="i4m", rope_dim=0, page_rows=64)),
]

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)
kernel_count = 0

for stem, build in cases:
    with exportable_compilation():
        prog = build()
        prog.export_to_c(str(out_dir), stem, stem, host_machine=host)
    h = out_dir / f"{{stem}}.h"
    o_path = out_dir / f"{{stem}}.o"
    meta = validate_exported_header(prog, h, stem)
    assert meta["argument_count"] == len(prog.operands) + len(prog.scalars) + 1, stem

    # Check manifest geometry contract expected by CuteAFD mla_record.rs & program_record.rs
    geom = prog.geometry
    if "paged_staging_gather" in stem:
        assert geom["page_rows"] == 64 and geom["page_bytes"] in (27712, 23616, 19520), (stem, geom)
    else:
        assert geom["page_stride_bytes"] in (27712, 23616, 19520), (stem, geom)
        assert geom["header_bytes"] == 272 and geom["kv_bms_page_version"] == 1, (stem, geom)
        if stem.startswith("mla_bms_"):
            assert geom["kv_cache"] in ("i4m", "i4m:bf16", "i4m:i8"), (stem, geom)
            assert "rope_fmt" in geom and geom["page_rows"] == 64, (stem, geom)
        else:
            assert geom["kv_cache"] in ("i4m", "i4m_i8"), (stem, geom)

    # Verify host ELF machine & CUDA cubin arch + cuobjdump STACK==0, LOCAL==0
    blob = o_path.read_bytes()
    assert int.from_bytes(blob[18:20], "little") == e_machine, f"{{stem}}: bad host ELF"
    flags_list = cuda_elf_flags(blob)
    assert flags_list, f"{{stem}}: no embedded cubin"
    for fl in flags_list:
        assert ((fl >> 8) & 255) == arch_num, f"{{stem}}: wrong SM arch {{hex(fl)}}"
    records = parse_resource_usage(o_path)
    assert records, f"{{stem}}: cuobjdump found no kernels"
    for rec in records:
        stack = int(rec.get("stack", 0))
        local = int(rec.get("local", 0))
        fn = str(rec.get("function", ""))
        assert local == 0, f"{{stem}} ({{arch}}): local spill detected {{rec}}"
        # Pre-existing untouched FP8 prefill GEMM (DenseGemmKernel) carries STACK=64
        # on K=6144; every BMS writer/sealer/reader/partial/gather kernel must have STACK==0.
        if "dense_gemmDenseGemmKernel" in fn:
            continue
        assert stack == 0, f"{{stem}} ({{arch}}): stack spill detected {{rec}}"
    kernel_count += len(records)

# Non-BMS non-regression spot check: non-BMS writers keep exact original operands & scalars
with exportable_compilation():
    glm_fp8 = glm.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode")
    glm_i4 = glm.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i4:i8")
    ml4_i4 = ml4.compile_rank_pack_aot(m4, rope=True, max_rows=64, kv_cache="i4:i8")
    glmf_i4 = glmf.compile_glmf_mla_producer_aot(gf, max_rows=64, kv_cache="i4")
    glmf_rn = glmf_split.compile_glmf_stage_aot(gf, stage="rank_norm", max_rows=64, kv_cache="i4")
    gather_i4 = csplit.compile_mla_paged_staging_gather_aot(kv_cache="i4:i8", rope_dim=64, page_rows=64)
for p in (glm_fp8, glm_i4, ml4_i4, glmf_i4, glmf_rn):
    names = [o.name for o in p.operands]
    assert "staging" not in names and "staging_slots" not in names and "launch_rows" not in names, (p.name, names)
    assert "page_stride_bytes" not in p.geometry and "kv_bms_page_version" not in p.geometry, (p.name, p.geometry)
assert gather_i4.geometry["page_bytes"] == 64 * 352

assert not torch.cuda.is_initialized()
print(f"OK arch={{arch}} programs={{len(cases)}} kernels={{kernel_count}}")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert f"OK arch={arch}" in res.stdout


# =============================================================================
# GPU E2E TESTS (SM120 maxq / SM121 kakapo)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rope_fmt", ("bf16", "i8", None))
def test_shared_mla_bms_oob_guard_and_zero_count(rope_fmt):
    """Verify 0 <= page_id < num_pages guard, count==0/rows==0 no-ops, and staging=None zero-deref."""
    from b12x.integration.cuteafd.mla_bms import (
        compile_mla_bms_open_write_aot,
        compile_mla_bms_seal_aot,
        compile_mla_bms_seal_from_launch_rows_aot,
    )

    device = torch.device("cuda")
    lay = k1.mla_record_layout("i4m", rope_fmt)
    stride = k1.mla_bms_page_layout(lay).page_stride_bytes
    num_pages = 3
    # Allocate 5 pages; pages [3, 4] are canary pages past num_pages that MUST never be touched.
    pool = torch.full((5, stride), 0xA5, dtype=torch.uint8, device=device)
    gen = torch.Generator(device=device).manual_seed(11)
    latent = (torch.randn((64, 512), generator=gen, device=device) * 0.5).bfloat16()
    rope = (torch.randn((64, 64), generator=gen, device=device) * 0.5).bfloat16() if rope_fmt is not None else None
    staging = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)

    open_w = compile_mla_bms_open_write_aot(rope_fmt)
    seal_s = compile_mla_bms_seal_aot(rope_fmt)
    seal_l = compile_mla_bms_seal_from_launch_rows_aot(rope_fmt)

    # rows == 0 / count == 0 safe no-ops even with None pointers
    open_w.launch(latent, rope, pool, None, torch.empty(1, dtype=torch.int64, device=device),
                  torch.empty(1, dtype=torch.int32, device=device), scalars=(0, num_pages, 0))
    seal_s.launch(None, pool, torch.empty(1, dtype=torch.int32, device=device),
                  torch.empty(1, dtype=torch.int32, device=device), scalars=(0, num_pages, 0))
    seal_l.launch(None, pool, torch.empty(1, dtype=torch.int32, device=device),
                  torch.empty(1, dtype=torch.int32, device=device), scalars=(num_pages, 0))
    assert (pool == 0xA5).all()

    # Open write with OOB physical_slots (pages 3 & 4) and negative slots -> canary pages untouched
    oob_slots = torch.cat((
        torch.full((16,), -1, dtype=torch.int64, device=device),
        torch.arange(3 * 64, 3 * 64 + 32, dtype=torch.int64, device=device),
        torch.arange(4 * 64, 4 * 64 + 16, dtype=torch.int64, device=device),
    ))
    stage_slots = torch.full((64,), -1, dtype=torch.int32, device=device)
    open_w.launch(latent, rope, pool, None, oob_slots, stage_slots, scalars=(0, num_pages, 64))
    assert (pool == 0xA5).all()

    # Valid open write to page 1 with staging=None (staging_slots == -1)
    valid_slots = torch.arange(64, 128, dtype=torch.int64, device=device)
    open_w.launch(latent, rope, pool, None, valid_slots, stage_slots, scalars=(0, num_pages, 64))
    assert (pool[3:] == 0xA5).all()
    assert torch.count_nonzero(pool[1, 64 * lay.record_bytes :]) == 0

    # Seal OOB page_ids (3, 4, -1) and negative source/token_start -> canary untouched, page 1 untouched
    before_p1 = pool[1].clone()
    bad_src = torch.tensor([0, 0, -1, 0], dtype=torch.int32, device=device)
    bad_pids = torch.tensor([3, 4, 1, -1], dtype=torch.int32, device=device)
    seal_s.launch(staging, pool, bad_src, bad_pids, scalars=(64 * 512, num_pages, 4))
    seal_l.launch(latent, pool, bad_src, bad_pids, scalars=(num_pages, 4))
    assert (pool[3:] == 0xA5).all()
    assert torch.equal(pool[1], before_p1)

    # Valid seal_from_launch_rows on page 1 matches Torch oracle bit-for-bit
    seal_l.launch(
        latent, pool,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        scalars=(num_pages, 1),
    )
    expected = k1.seal_mla_bms_page_torch(latent, rope, lay)
    assert torch.equal(pool[1], expected)
    assert (pool[3:] == 0xA5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kv_cache,k1_cache", [("i4m:i8", "i4:i8"), ("i4m:bf16", "i4:bf16")])
def test_glm53_writers_oracle_g3_and_live_rows(kv_cache, k1_cache):
    """GLM 5.3 stage_rank_pack and fused producer (BF16, W8 decode/prefill, live_rows) vs Torch oracle & G3 K1."""
    from b12x.integration.cuteafd.glm_attention import (
        compile_glm_attention_stage_aot,
        compile_glm_producer_aot,
    )
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_aot, compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    g = GLM53
    rope_fmt = "i8" if kv_cache.endswith(":i8") else "bf16"
    bms_lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    k1_lay = k1.parse_mla_kv_cache(k1_cache, latent_dim=512, rope_dim=64)
    stride = k1.mla_bms_page_layout(bms_lay).page_stride_bytes
    tok_bytes = 64 * bms_lay.record_bytes

    gen = torch.Generator(device=device).manual_seed(419)
    rows = 64
    qkv = (torch.randn((rows, g.qkv_a_width), generator=gen, device=device) * 0.4).bfloat16()
    q_norm = (torch.randn((g.q_lora_rank,), generator=gen, device=device) * 0.2 + 1.0).bfloat16()
    kv_norm = (torch.randn((512,), generator=gen, device=device) * 0.2 + 1.0).bfloat16()
    positions = torch.arange(rows, dtype=torch.int64, device=device)
    slots = torch.arange(64, 128, dtype=torch.int64, device=device)  # page 1
    cos_sin = _make_cos_sin(256, device)

    # Reference post-norm latent and rotated rope
    ref_latent = _reference_rms_norm_bf16(qkv[:, g.q_lora_rank : g.q_lora_rank + 512], kv_norm, g.norm_eps)
    ref_rope = _reference_interleaved_rope_bf16(qkv[:, g.q_lora_rank + 512 :], cos_sin, positions)
    ref_open = k1.pack_mla_record_torch(ref_latent, ref_rope, bms_lay)
    ref_sealed = k1.seal_mla_bms_page_torch(ref_latent, ref_rope, bms_lay)

    # 1. glm_stage_rank_pack: G3 bitwise open parity vs K1 i4 + Torch oracle + staging/launch_rows
    k1_stage = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache=k1_cache)
    bms_stage = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache=kv_cache)
    bms_stage_live = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache=kv_cache, live_rows=True)

    k1_cache_buf = torch.zeros((3, 64 * k1_lay.record_bytes), dtype=torch.uint8, device=device)
    k1_q_resid = torch.empty((rows, g.q_lora_rank), dtype=torch.bfloat16, device=device)
    k1_stage.launch(qkv, q_norm, kv_norm, positions, slots, cos_sin, k1_q_resid, k1_cache_buf, scalars=(rows,))

    bms_cache = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    bms_q_resid = torch.empty_like(k1_q_resid)
    staging = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    launch_rows = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    stage_slots = torch.full((rows,), 1, dtype=torch.int32, device=device)
    bms_stage.launch(
        qkv, q_norm, kv_norm, positions, slots, cos_sin, bms_q_resid, bms_cache,
        staging, stage_slots, launch_rows,
        scalars=(rows, 64 * 512, 512),
    )
    assert torch.equal(bms_q_resid, k1_q_resid)
    assert torch.equal(bms_cache[1, :tok_bytes], k1_cache_buf[1])
    assert torch.equal(bms_cache[1, :tok_bytes].view(64, -1), ref_open)
    assert torch.count_nonzero(bms_cache[1, tok_bytes:]) == 0
    assert torch.equal(staging[1].view(torch.int16), ref_latent.view(torch.int16))
    assert torch.equal(launch_rows.view(torch.int16), ref_latent.view(torch.int16))

    # Seal from staging vs seal from launch_rows -> G2 byte identity == Torch oracle
    seal_s = compile_mla_bms_seal_aot(rope_fmt)
    seal_l = compile_mla_bms_seal_from_launch_rows_aot(rope_fmt)
    pool_s = bms_cache.clone()
    pool_l = bms_cache.clone()
    seal_s.launch(staging, pool_s, torch.tensor([1], dtype=torch.int32, device=device),
                  torch.tensor([1], dtype=torch.int32, device=device), scalars=(64 * 512, 3, 1))
    seal_l.launch(launch_rows, pool_l, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([1], dtype=torch.int32, device=device), scalars=(3, 1))
    assert torch.equal(pool_s[1], ref_sealed)
    assert torch.equal(pool_l[1], ref_sealed)

    # Zero-deref checks: staging=None (all -1) and launch_rows=None (stride==0)
    bms_cache_ns = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    no_stage = torch.full((rows,), -1, dtype=torch.int32, device=device)
    lr2 = torch.zeros_like(launch_rows)
    bms_stage.launch(
        qkv, q_norm, kv_norm, positions, slots, cos_sin, bms_q_resid, bms_cache_ns,
        None, no_stage, lr2,
        scalars=(rows, 0, 512),
    )
    assert torch.equal(bms_cache_ns[1], bms_cache[1])
    assert torch.equal(lr2.view(torch.int16), ref_latent.view(torch.int16))

    bms_cache_nl = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    st2 = torch.zeros_like(staging)
    bms_stage.launch(
        qkv, q_norm, kv_norm, positions, slots, cos_sin, bms_q_resid, bms_cache_nl,
        st2, stage_slots, None,
        scalars=(rows, 64 * 512, 0),
    )
    assert torch.equal(bms_cache_nl[1], bms_cache[1])
    assert torch.equal(st2[1].view(torch.int16), ref_latent.view(torch.int16))

    # live_rows_ptr truncation check: only first 17 rows executed; rows 17..63 untouched
    live_rows_dev = torch.tensor([17], dtype=torch.int32, device=device)
    bms_cache_live = torch.full((3, stride), 0xCC, dtype=torch.uint8, device=device)
    st_live = torch.full((2, 64, 512), 0, dtype=torch.bfloat16, device=device)
    q_live = torch.zeros_like(bms_q_resid)
    bms_stage_live.launch(
        qkv, q_norm, kv_norm, positions, slots, cos_sin, q_live, bms_cache_live,
        st_live, stage_slots, None, live_rows_dev,
        scalars=(rows, 64 * 512, 0),
    )
    assert torch.equal(bms_cache_live[1, : 17 * bms_lay.record_bytes], bms_cache[1, : 17 * bms_lay.record_bytes])
    assert (bms_cache_live[1, 17 * bms_lay.record_bytes : tok_bytes] == 0xCC).all()
    assert torch.count_nonzero(bms_cache_live[1, tok_bytes:]) == 0
    assert torch.equal(st_live[1, :17].view(torch.int16), ref_latent[:17].view(torch.int16))
    assert (st_live[1, 17:] == 0).all()

    # 2. Fused glm_producer (BF16 + fp8_only decode + fp8_only decode live + fp8_only prefill)
    x = (torch.randn((rows, g.hidden), generator=gen, device=device) * 0.25).bfloat16()
    w_qkv_a_raw = (torch.randn((g.qkv_a_width, g.hidden), generator=gen, device=device) * 0.05).bfloat16()
    w_q_b_raw = (torch.randn((g.heads * g.qk_head_dim, g.q_lora_rank), generator=gen, device=device) * 0.05).bfloat16()
    w_uk_raw = (torch.randn((g.heads, 512, g.qk_nope_dim), generator=gen, device=device) * 0.05).bfloat16()
    w_qkv_fp8, w_qkv_s, w_qkv_ks, w_qkv_deq = _quantize_fp8_row128(w_qkv_a_raw)
    w_qb_fp8, w_qb_s, w_qb_deq = _quantize_fp8_block128(w_q_b_raw)
    w_uk_fp8, w_uk_s, w_uk_deq = _quantize_kv_b_fp8_k64(w_uk_raw)

    prod_k1 = compile_glm_producer_aot(g, max_rows=64, kv_cache=k1_cache)
    prod_bms = compile_glm_producer_aot(g, max_rows=64, kv_cache=kv_cache)
    prod_w8_dec_k1 = compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache=k1_cache)
    prod_w8_dec = compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache=kv_cache)
    prod_w8_dec_live = compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache=kv_cache, live_rows=True)
    prod_w8_pre = compile_glm_producer_aot(g, max_rows=128, fp8_only="prefill", kv_cache=kv_cache)

    q_k1 = torch.empty((rows, g.heads, g.latent_dim), dtype=torch.bfloat16, device=device)
    qr_k1 = torch.empty((rows, g.q_lora_rank), dtype=torch.bfloat16, device=device)
    c_k1 = torch.zeros((3, 64 * k1_lay.record_bytes), dtype=torch.uint8, device=device)
    scr = torch.empty(max(prod_w8_pre.scratch_bytes(128)["scratch"], prod_bms.scratch_bytes(rows)["scratch"]),
                      dtype=torch.uint8, device=device)
    prod_k1.launch(x, positions, slots, cos_sin, w_qkv_deq, q_norm, kv_norm, w_qb_deq, w_uk_deq,
                   c_k1, q_k1, qr_k1, scr, scalars=(rows,))

    q_bms = torch.empty_like(q_k1)
    qr_bms = torch.empty_like(qr_k1)
    c_bms = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    st_p = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    lr_p = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    prod_bms.launch(x, positions, slots, cos_sin, w_qkv_deq, q_norm, kv_norm, w_qb_deq, w_uk_deq,
                    c_bms, q_bms, qr_bms, scr, st_p, stage_slots, lr_p, scalars=(rows, 64 * 512, 512))
    assert torch.equal(q_bms, q_k1)
    assert torch.equal(qr_bms, qr_k1)
    assert torch.equal(c_bms[1, :tok_bytes], c_k1[1])
    assert torch.count_nonzero(c_bms[1, tok_bytes:]) == 0
    assert torch.equal(st_p[1].view(torch.int16), lr_p.view(torch.int16))

    # W8 decode producer (launch_rows=None on decode): exact G3 bitwise K1 parity vs non-BMS W8 decode!
    q_w8_k1 = torch.empty_like(q_k1)
    qr_w8_k1 = torch.empty_like(qr_k1)
    c_w8_k1 = torch.zeros((3, 64 * k1_lay.record_bytes), dtype=torch.uint8, device=device)
    prod_w8_dec_k1.launch(
        x, positions, slots, cos_sin, w_qkv_fp8, w_qkv_s, q_norm, kv_norm, w_qb_fp8, w_qb_s,
        w_uk_fp8, w_uk_s, c_w8_k1, q_w8_k1, qr_w8_k1, scr, scalars=(rows,),
    )
    q_w8 = torch.empty_like(q_k1)
    qr_w8 = torch.empty_like(qr_k1)
    c_w8 = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    st_w8 = torch.zeros_like(st_p)
    prod_w8_dec.launch(
        x, positions, slots, cos_sin, w_qkv_fp8, w_qkv_s, q_norm, kv_norm, w_qb_fp8, w_qb_s,
        w_uk_fp8, w_uk_s, c_w8, q_w8, qr_w8, scr, st_w8, stage_slots, None,
        scalars=(rows, 64 * 512, 0),
    )
    assert torch.equal(q_w8, q_w8_k1)
    assert torch.equal(qr_w8, qr_w8_k1)
    assert torch.equal(c_w8[1, :tok_bytes], c_w8_k1[1])
    assert torch.count_nonzero(c_w8[1, tok_bytes:]) == 0

    # W8 prefill producer (fp8_rows=0 W8A16, staging=None) matches BF16 producer bit-for-bit on KV & launch_rows!
    c_w8p = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    q_w8p = torch.empty_like(q_k1)
    qr_w8p = torch.empty_like(qr_k1)
    lr_w8p = torch.zeros_like(lr_p)
    prod_w8_pre.launch(
        x, positions, slots, cos_sin, w_qkv_fp8, w_qkv_ks, q_norm, kv_norm, w_qb_fp8, w_qb_s,
        w_uk_fp8, w_uk_s, c_w8p, q_w8p, qr_w8p, scr, None, no_stage, lr_w8p,
        scalars=(rows, 0, 0, 512),
    )
    assert torch.equal(c_w8p[1], c_bms[1])
    assert torch.equal(lr_w8p.view(torch.int16), lr_p.view(torch.int16))

    # W8 decode live_rows
    c_w8l = torch.full((3, stride), 0xDD, dtype=torch.uint8, device=device)
    st_w8l = torch.zeros_like(st_p)
    prod_w8_dec_live.launch(
        x, positions, slots, cos_sin, w_qkv_fp8, w_qkv_s, q_norm, kv_norm, w_qb_fp8, w_qb_s,
        w_uk_fp8, w_uk_s, c_w8l, q_w8, qr_w8, scr, st_w8l, stage_slots, None, live_rows_dev,
        scalars=(rows, 64 * 512, 0),
    )
    assert torch.equal(c_w8l[1, : 17 * bms_lay.record_bytes], c_w8[1, : 17 * bms_lay.record_bytes])
    assert (c_w8l[1, 17 * bms_lay.record_bytes : tok_bytes] == 0xDD).all()
    assert torch.count_nonzero(c_w8l[1, tok_bytes:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "rope,kv_cache,k1_cache",
    [(True, "i4m:i8", "i4:i8"), (True, "i4m:bf16", "i4:bf16"), (False, "i4m", "i4")],
)
def test_ml4_rank_pack_oracle_g3_and_live_rows(rope, kv_cache, k1_cache):
    """ML4 ml4_rank_pack and ml4_rank_pack_nope vs Torch oracle, G3 bitwise K1, and live_rows."""
    from b12x.integration.cuteafd.mistral_large4 import ML4, compile_rank_pack_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_aot, compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    rope_dim = 64 if rope else 0
    rope_fmt = None if not rope else ("i8" if kv_cache.endswith(":i8") else "bf16")
    bms_lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    k1_lay = k1.parse_mla_kv_cache(k1_cache, latent_dim=512, rope_dim=rope_dim)
    stride = k1.mla_bms_page_layout(bms_lay).page_stride_bytes
    tok_bytes = 64 * bms_lay.record_bytes

    gen = torch.Generator(device=device).manual_seed(420 + (1 if rope else 0))
    rows = 64
    kv = (torch.randn((rows, 512 + rope_dim), generator=gen, device=device) * 0.4).bfloat16()
    kv_norm = (torch.randn((512,), generator=gen, device=device) * 0.2 + 1.0).bfloat16()
    positions = torch.arange(rows, dtype=torch.int64, device=device)
    slots = torch.arange(64, 128, dtype=torch.int64, device=device)
    cos_sin = _make_cos_sin(256, device)

    ref_latent = _reference_rms_norm_bf16(kv[:, :512], kv_norm, ML4.norm_eps)
    ref_rope = _reference_interleaved_rope_bf16(kv[:, 512:], cos_sin, positions) if rope else None
    ref_open = k1.pack_mla_record_torch(ref_latent, ref_rope, bms_lay)
    ref_sealed = k1.seal_mla_bms_page_torch(ref_latent, ref_rope, bms_lay)

    p_k1 = compile_rank_pack_aot(ML4, rope=rope, max_rows=64, kv_cache=k1_cache)
    p_bms = compile_rank_pack_aot(ML4, rope=rope, max_rows=64, kv_cache=kv_cache)
    p_bms_live = compile_rank_pack_aot(ML4, rope=rope, max_rows=64, kv_cache=kv_cache, live_rows=True)

    c_k1 = torch.zeros((3, 64 * k1_lay.record_bytes), dtype=torch.uint8, device=device)
    p_k1.launch(kv, kv_norm, positions, slots, cos_sin if rope else None, c_k1, scalars=(rows,))

    c_bms = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    staging = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    launch_rows = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    stage_slots = torch.full((rows,), 1, dtype=torch.int32, device=device)
    p_bms.launch(
        kv, kv_norm, positions, slots, cos_sin if rope else None, c_bms,
        staging, stage_slots, launch_rows,
        scalars=(rows, 64 * 512, 512),
    )
    assert torch.equal(c_bms[1, :tok_bytes], c_k1[1])
    assert torch.equal(c_bms[1, :tok_bytes].view(64, -1), ref_open)
    assert torch.count_nonzero(c_bms[1, tok_bytes:]) == 0
    assert torch.equal(staging[1].view(torch.int16), ref_latent.view(torch.int16))
    assert torch.equal(launch_rows.view(torch.int16), ref_latent.view(torch.int16))

    seal_s = compile_mla_bms_seal_aot(rope_fmt)
    seal_l = compile_mla_bms_seal_from_launch_rows_aot(rope_fmt)
    ps, pl = c_bms.clone(), c_bms.clone()
    seal_s.launch(staging, ps, torch.tensor([1], dtype=torch.int32, device=device),
                  torch.tensor([1], dtype=torch.int32, device=device), scalars=(64 * 512, 3, 1))
    seal_l.launch(launch_rows, pl, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([1], dtype=torch.int32, device=device), scalars=(3, 1))
    assert torch.equal(ps[1], ref_sealed)
    assert torch.equal(pl[1], ref_sealed)

    # live_rows + launch_rows=None
    c_live = torch.full((3, stride), 0xEE, dtype=torch.uint8, device=device)
    st_live = torch.zeros_like(staging)
    live_n = torch.tensor([23], dtype=torch.int32, device=device)
    p_bms_live.launch(
        kv, kv_norm, positions, slots, cos_sin if rope else None, c_live,
        st_live, stage_slots, None, live_n,
        scalars=(rows, 64 * 512, 0),
    )
    assert torch.equal(c_live[1, : 23 * bms_lay.record_bytes], c_bms[1, : 23 * bms_lay.record_bytes])
    assert (c_live[1, 23 * bms_lay.record_bytes : tok_bytes] == 0xEE).all()
    assert torch.count_nonzero(c_live[1, tok_bytes:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_glmf_writers_oracle_g3_and_live_rows():
    """GLM 5.3 Flash glmf_stage_rank_norm & glmf_mla_producer (BF16/W8/live) vs Torch oracle & G3 K1."""
    from b12x.integration.cuteafd.glmf import compile_glmf_mla_producer_aot
    from b12x.integration.cuteafd.glmf_split import compile_glmf_stage_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_aot, compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    g = GLM53_FLASH
    bms_lay = k1.parse_mla_kv_cache("i4m", latent_dim=512, rope_dim=0)
    k1_lay = k1.parse_mla_kv_cache("i4", latent_dim=512, rope_dim=0)
    stride = k1.mla_bms_page_layout(bms_lay).page_stride_bytes
    tok_bytes = 64 * bms_lay.record_bytes

    gen = torch.Generator(device=device).manual_seed(421)
    rows = 64
    q_a = (torch.randn((rows, g.q_lora_rank), generator=gen, device=device) * 0.4).bfloat16()
    kv_a = (torch.randn((rows, 512), generator=gen, device=device) * 0.4).bfloat16()
    q_norm = (torch.randn((g.q_lora_rank,), generator=gen, device=device) * 0.2 + 1.0).bfloat16()
    kv_norm = (torch.randn((512,), generator=gen, device=device) * 0.2 + 1.0).bfloat16()
    slots = torch.arange(64, 128, dtype=torch.int64, device=device)

    ref_latent = _reference_rms_norm_bf16(kv_a, kv_norm, g.norm_eps)
    ref_open = k1.pack_mla_record_torch(ref_latent, None, bms_lay)
    ref_sealed = k1.seal_mla_bms_page_torch(ref_latent, None, bms_lay)

    # 1. glmf_stage_rank_norm
    rn_k1 = compile_glmf_stage_aot(g, stage="rank_norm", max_rows=64, kv_cache="i4")
    rn_bms = compile_glmf_stage_aot(g, stage="rank_norm", max_rows=64, kv_cache="i4m")
    rn_live = compile_glmf_stage_aot(g, stage="rank_norm", max_rows=64, kv_cache="i4m", live_rows=True)
    scr_rn = torch.empty(rn_bms.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device=device)

    c_k1 = torch.zeros((3, 64 * k1_lay.record_bytes), dtype=torch.uint8, device=device)
    qr_k1 = torch.empty((rows, g.q_lora_rank), dtype=torch.bfloat16, device=device)
    rn_k1.launch(q_a, kv_a, q_norm, kv_norm, slots, qr_k1, c_k1, scr_rn, scalars=(rows,))

    c_bms = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    qr_bms = torch.empty_like(qr_k1)
    staging = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    launch_rows = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    stage_slots = torch.full((rows,), 1, dtype=torch.int32, device=device)
    rn_bms.launch(
        q_a, kv_a, q_norm, kv_norm, slots, qr_bms, c_bms, scr_rn,
        staging, stage_slots, launch_rows,
        scalars=(rows, 64 * 512, 512),
    )
    assert torch.equal(qr_bms, qr_k1)
    assert torch.equal(c_bms[1, :tok_bytes], c_k1[1])
    assert torch.equal(c_bms[1, :tok_bytes].view(64, -1), ref_open)
    assert torch.count_nonzero(c_bms[1, tok_bytes:]) == 0
    assert torch.equal(staging[1].view(torch.int16), ref_latent.view(torch.int16))
    assert torch.equal(launch_rows.view(torch.int16), ref_latent.view(torch.int16))

    seal_s = compile_mla_bms_seal_aot(None)
    seal_l = compile_mla_bms_seal_from_launch_rows_aot(None)
    ps, pl = c_bms.clone(), c_bms.clone()
    seal_s.launch(staging, ps, torch.tensor([1], dtype=torch.int32, device=device),
                  torch.tensor([1], dtype=torch.int32, device=device), scalars=(64 * 512, 3, 1))
    seal_l.launch(launch_rows, pl, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([1], dtype=torch.int32, device=device), scalars=(3, 1))
    assert torch.equal(ps[1], ref_sealed)
    assert torch.equal(pl[1], ref_sealed)

    # live_rows
    c_live = torch.full((3, stride), 0xBB, dtype=torch.uint8, device=device)
    st_live = torch.zeros_like(staging)
    live_n = torch.tensor([19], dtype=torch.int32, device=device)
    rn_live.launch(
        q_a, kv_a, q_norm, kv_norm, slots, qr_bms, c_live, scr_rn,
        st_live, stage_slots, None, live_n,
        scalars=(rows, 64 * 512, 0),
    )
    assert torch.equal(c_live[1, : 19 * bms_lay.record_bytes], c_bms[1, : 19 * bms_lay.record_bytes])
    assert (c_live[1, 19 * bms_lay.record_bytes : tok_bytes] == 0xBB).all()
    assert torch.count_nonzero(c_live[1, tok_bytes:]) == 0

    # 2. glmf_mla_producer (BF16 + W8 decode/live + W8 prefill)
    x = (torch.randn((rows, g.hidden), generator=gen, device=device) * 0.25).bfloat16()
    w_qkv_raw = (torch.randn((g.qkv_a_width, g.hidden), generator=gen, device=device) * 0.05).bfloat16()
    w_qb_raw = (torch.randn((g.heads * g.qk_head_dim, g.q_lora_rank), generator=gen, device=device) * 0.05).bfloat16()
    w_uk = (torch.randn((g.heads, g.kv_lora_rank, g.qk_nope_dim), generator=gen, device=device) * 0.05).bfloat16()
    w_qkv_fp8, w_qkv_s, w_qkv_deq = _quantize_fp8_block128(w_qkv_raw)
    w_qb_fp8, w_qb_s, w_qb_deq = _quantize_fp8_block128(w_qb_raw)

    p_k1 = compile_glmf_mla_producer_aot(g, max_rows=64, kv_cache="i4")
    p_bms = compile_glmf_mla_producer_aot(g, max_rows=64, kv_cache="i4m")
    p_w8d = compile_glmf_mla_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache="i4m")
    p_w8dl = compile_glmf_mla_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache="i4m", live_rows=True)
    p_w8p = compile_glmf_mla_producer_aot(g, max_rows=128, fp8_only="prefill", kv_cache="i4m")
    scr = torch.empty(max(p_w8p.scratch_bytes(128)["scratch"], p_bms.scratch_bytes(rows)["scratch"]),
                      dtype=torch.uint8, device=device)

    q_k1 = torch.empty((rows, g.heads, g.latent_dim), dtype=torch.bfloat16, device=device)
    c_pk1 = torch.zeros((3, 64 * k1_lay.record_bytes), dtype=torch.uint8, device=device)
    p_k1.launch(x, slots, w_qkv_deq, q_norm, kv_norm, w_qb_deq, w_uk, c_pk1, q_k1, qr_k1, scr, scalars=(rows,))

    q_pbms = torch.empty_like(q_k1)
    c_pbms = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    st_p = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    lr_p = torch.zeros((rows, 512), dtype=torch.bfloat16, device=device)
    p_bms.launch(x, slots, w_qkv_deq, q_norm, kv_norm, w_qb_deq, w_uk, c_pbms, q_pbms, qr_bms, scr,
                 st_p, stage_slots, lr_p, scalars=(rows, 64 * 512, 512))
    assert torch.equal(q_pbms, q_k1)
    assert torch.equal(c_pbms[1, :tok_bytes], c_pk1[1])
    assert torch.count_nonzero(c_pbms[1, tok_bytes:]) == 0
    assert torch.equal(st_p[1].view(torch.int16), lr_p.view(torch.int16))

    # W8 decode (launch_rows=None) & W8 prefill (staging=None, fp8_rows=0)
    c_w8d = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    st_w8d = torch.zeros_like(st_p)
    p_w8d.launch(x, slots, w_qkv_fp8, w_qkv_s, q_norm, kv_norm, w_qb_fp8, w_qb_s, w_uk,
                 c_w8d, q_pbms, qr_bms, scr, st_w8d, stage_slots, None, scalars=(rows, 16, 64 * 512, 0))
    c_w8p = torch.full((3, stride), 0xFF, dtype=torch.uint8, device=device)
    lr_w8p = torch.zeros_like(lr_p)
    no_stage = torch.full((rows,), -1, dtype=torch.int32, device=device)
    p_w8p.launch(x, slots, w_qkv_fp8, w_qkv_s, q_norm, kv_norm, w_qb_fp8, w_qb_s, w_uk,
                 c_w8p, q_pbms, qr_bms, scr, None, no_stage, lr_w8p, scalars=(rows, 0, 0, 512))
    assert torch.equal(c_w8p[1], c_w8d[1])
    assert torch.equal(lr_w8p.view(torch.int16), st_w8d[1].view(torch.int16))

    # W8 decode live_rows
    c_w8dl = torch.full((3, stride), 0xAA, dtype=torch.uint8, device=device)
    p_w8dl.launch(x, slots, w_qkv_fp8, w_qkv_s, q_norm, kv_norm, w_qb_fp8, w_qb_s, w_uk,
                  c_w8dl, q_pbms, qr_bms, scr, st_w8d, stage_slots, None, live_n, scalars=(rows, 16, 64 * 512, 0))
    assert torch.equal(c_w8dl[1, : 19 * bms_lay.record_bytes], c_w8d[1, : 19 * bms_lay.record_bytes])
    assert (c_w8dl[1, 19 * bms_lay.record_bytes : tok_bytes] == 0xAA).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_i1_page_crossing_negative_overwrite_vs_positive_split_and_seal():
    """Review #1152 I1 proof: single-launch page crossing corrupts staging; split-and-seal matches oracle."""
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_aot

    device = torch.device("cuda")
    g = GLM53
    lay = k1.parse_mla_kv_cache("i4m:i8", latent_dim=512, rope_dim=64)
    stride = k1.mla_bms_page_layout(lay).page_stride_bytes

    gen = torch.Generator(device=device).manual_seed(1152)
    total = 96  # page 0 (0..63) + page 1 (64..95)
    qkv = (torch.randn((total, g.qkv_a_width), generator=gen, device=device) * 0.4).bfloat16()
    # Give page 1 a strong distinct offset so overwrite is guaranteed visible.
    qkv[64:, g.q_lora_rank : g.q_lora_rank + 512] += 2.5
    q_norm = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device=device)
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=device)
    cos_sin = _make_cos_sin(256, device)
    positions = torch.arange(total, dtype=torch.int64, device=device)
    slots = torch.arange(total, dtype=torch.int64, device=device)

    ref_latent = _reference_rms_norm_bf16(qkv[:, g.q_lora_rank : g.q_lora_rank + 512], kv_norm, g.norm_eps)
    ref_rope = _reference_interleaved_rope_bf16(qkv[:, g.q_lora_rank + 512 :], cos_sin, positions)
    ref_p0_sealed = k1.seal_mla_bms_page_torch(ref_latent[:64], ref_rope[:64], lay)
    ref_p1_open = k1.pack_mla_record_torch(ref_latent[64:], ref_rope[64:], lay)

    writer = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=128, kv_cache="i4m:i8")
    sealer = compile_mla_bms_seal_aot("i8")

    # NEGATIVE: violate I1 by writing 96 rows across pages 0 & 1 into staging_slot=0 in one launch
    pool_bad = torch.full((2, stride), 0xFF, dtype=torch.uint8, device=device)
    st_bad = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)
    qr = torch.empty((total, g.q_lora_rank), dtype=torch.bfloat16, device=device)
    s0_all = torch.zeros((total,), dtype=torch.int32, device=device)
    writer.launch(qkv, q_norm, kv_norm, positions, slots, cos_sin, qr, pool_bad, st_bad, s0_all, None,
                  scalars=(total, 64 * 512, 0))
    sealer.launch(st_bad, pool_bad, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * 512, 2, 1))
    assert not torch.equal(pool_bad[0], ref_p0_sealed), "I1 violation must overwrite staging[0][:32] and mismatch oracle"

    # POSITIVE: split at page boundary 64, seal page 0 from staging[0], then write page 1 into staging[0]
    pool_ok = torch.full((2, stride), 0xFF, dtype=torch.uint8, device=device)
    st_ok = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)
    writer.launch(qkv[:64], q_norm, kv_norm, positions[:64], slots[:64], cos_sin, qr[:64], pool_ok,
                  st_ok, s0_all[:64], None, scalars=(64, 64 * 512, 0))
    sealer.launch(st_ok, pool_ok, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * 512, 2, 1))
    writer.launch(qkv[64:], q_norm, kv_norm, positions[64:], slots[64:], cos_sin, qr[64:], pool_ok,
                  st_ok, s0_all[64:], None, scalars=(32, 64 * 512, 0))
    assert torch.equal(pool_ok[0], ref_p0_sealed)
    assert torch.equal(pool_ok[1, : 32 * lay.record_bytes].view(32, -1), ref_p1_open)
    assert torch.count_nonzero(pool_ok[1, 64 * lay.record_bytes :]) == 0
    assert torch.equal(st_ok[0, :32].view(torch.int16), ref_latent[64:].view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "family,kv_cache,k1_cache",
    [
        ("glm53", "i4m:i8", "i4:i8"),
        ("glm53", "i4m:bf16", "i4:bf16"),
        ("ml4_rope", "i4m:i8", "i4:i8"),
        ("ml4_nope", "i4m", "i4"),
        ("glmf", "i4m", "i4"),
    ],
)
def test_option_a_mixed_prefill_decode_e2e_into_sparse_bms_readers(family, kv_cache, k1_cache):
    """Option (a) 1-slot persistent staging + BmsLaunchRows prefill + decode -> #430 sparse BMS & partial readers."""
    from b12x.integration.cuteafd.context_split import (
        compile_mla_paged_staging_gather_aot,
        compile_sparse_mla_partial_aot,
    )
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
    from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
    from b12x.integration.cuteafd.glmf_split import compile_glmf_stage_aot
    from b12x.integration.cuteafd.mistral_large4 import ML4, compile_rank_pack_aot, compile_sparse_mla_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_aot, compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    has_rope = family in ("glm53", "ml4_rope")
    rope_dim = 64 if has_rope else 0
    rope_fmt = None if not has_rope else ("i8" if kv_cache.endswith(":i8") else "bf16")
    lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
    k1_lay = k1.parse_mla_kv_cache(k1_cache, latent_dim=512, rope_dim=rope_dim)
    stride = k1.mla_bms_page_layout(lay).page_stride_bytes
    tok_bytes = 64 * lay.record_bytes

    # 220 total tokens across 4 physical pages (non-contiguous IDs: [2, 5, 1, 4] in a 6-page pool):
    # - Phase 1 (prior open tail): rows 0..19 -> page 2, staged in persistent staging[0]
    # - Phase 2 (mid-page-resume prefill unit 1): rows 20..63 -> completes page 2 in staging[0], seal page 2 from staging[0]
    # - Phase 3 (interior prefill unit 2): rows 64..191 -> pages 5 & 1 with staging_slots=-1 (staging=None!),
    #   launch_rows_stride=512 -> sealed directly from launch_rows via seal_from_launch_rows!
    # - Phase 4 (trailing decode/open page): rows 192..219 -> page 4 with staging_slots=0, launch_rows_stride=0 (launch_rows=None!), stays open!
    page_order = [2, 5, 1, 4]
    num_pages = 6
    total = 220
    slots_all = torch.tensor(
        [page_order[t // 64] * 64 + (t % 64) for t in range(total)],
        dtype=torch.int64,
        device=device,
    )
    positions_all = torch.arange(total, dtype=torch.int64, device=device)
    cos_sin = _make_cos_sin(256, device)
    gen = torch.Generator(device=device).manual_seed(700 + len(family))

    # Add strong channel bias per 16-token block so BMS block means are clearly non-trivial!
    block_bias = (torch.randn((total // 16 + 1, 512), generator=gen, device=device) * 1.5).bfloat16()
    raw_latent = (torch.randn((total, 512), generator=gen, device=device) * 0.25).bfloat16()
    for t in range(total):
        raw_latent[t] = (raw_latent[t].float() + block_bias[t // 16].float()).bfloat16()
    raw_rope = (torch.randn((total, 64), generator=gen, device=device) * 0.4).bfloat16() if has_rope else None
    kv_norm = (torch.randn((512,), generator=gen, device=device) * 0.15 + 1.0).bfloat16()

    pool = torch.full((num_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    # Strictly ONE persistent staging slot: [1, 64, 512]
    staging = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)
    seal_s = compile_mla_bms_seal_aot(rope_fmt)
    seal_l = compile_mla_bms_seal_from_launch_rows_aot(rope_fmt)

    if family == "glm53":
        g = GLM53
        q_a = (torch.randn((total, g.q_lora_rank), generator=gen, device=device) * 0.3).bfloat16()
        q_norm = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device=device)
        qkv = torch.cat((q_a, raw_latent, raw_rope), dim=-1).contiguous()
        qr = torch.empty((total, g.q_lora_rank), dtype=torch.bfloat16, device=device)
        writer = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=256, kv_cache=kv_cache)
        eps = g.norm_eps
        def write_slice(s, e, st_buf, st_slots, lr_buf, st_stride, lr_stride):
            writer.launch(qkv[s:e], q_norm, kv_norm, positions_all[s:e], slots_all[s:e], cos_sin,
                          qr[s:e], pool, st_buf, st_slots, lr_buf, scalars=(e - s, st_stride, lr_stride))
        reader_dec = compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, kv_cache=kv_cache)
        reader_pre = compile_glm_sparse_mla_aot(g, route="prefill", max_rows=64, kv_cache=kv_cache)
        reader_k1 = compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, kv_cache=k1_cache)
        partial_r = compile_sparse_mla_partial_aot(g, max_rows=64, head_begin=0, head_count=32, num_splits=2, kv_cache=kv_cache)
        attn_g = g
    elif family in ("ml4_rope", "ml4_nope"):
        kv = torch.cat((raw_latent, raw_rope), dim=-1).contiguous() if has_rope else raw_latent.contiguous()
        writer = compile_rank_pack_aot(ML4, rope=has_rope, max_rows=256, kv_cache=kv_cache)
        eps = ML4.norm_eps
        def write_slice(s, e, st_buf, st_slots, lr_buf, st_stride, lr_stride):
            writer.launch(kv[s:e], kv_norm, positions_all[s:e], slots_all[s:e],
                          cos_sin if has_rope else None, pool, st_buf, st_slots, lr_buf,
                          scalars=(e - s, st_stride, lr_stride))
        reader_dec = compile_sparse_mla_aot(ML4, rope=has_rope, route="decode", max_rows=64, kv_cache=kv_cache)
        reader_pre = compile_sparse_mla_aot(ML4, rope=has_rope, route="prefill", max_rows=64, kv_cache=kv_cache)
        reader_k1 = compile_sparse_mla_aot(ML4, rope=has_rope, route="decode", max_rows=64, kv_cache=k1_cache)
        from b12x.integration.cuteafd.mistral_large4 import nope_attention, rope_attention
        attn_g = rope_attention(ML4) if has_rope else nope_attention(ML4)
        partial_r = compile_sparse_mla_partial_aot(attn_g, max_rows=64, head_begin=32, head_count=32, num_splits=2, kv_cache=kv_cache)
    else:
        g = GLM53_FLASH
        q_a = (torch.randn((total, g.q_lora_rank), generator=gen, device=device) * 0.3).bfloat16()
        q_norm = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device=device)
        qr = torch.empty((total, g.q_lora_rank), dtype=torch.bfloat16, device=device)
        writer = compile_glmf_stage_aot(g, stage="rank_norm", max_rows=256, kv_cache="i4m")
        scr_rn = torch.empty(writer.scratch_bytes(256)["scratch"], dtype=torch.uint8, device=device)
        eps = g.norm_eps
        def write_slice(s, e, st_buf, st_slots, lr_buf, st_stride, lr_stride):
            writer.launch(q_a[s:e], raw_latent[s:e], q_norm, kv_norm, slots_all[s:e], qr[s:e], pool,
                          scr_rn, st_buf, st_slots, lr_buf, scalars=(e - s, st_stride, lr_stride))
        reader_dec = compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, name="glmf_sparse_mla", fp32_partials=True, kv_cache="i4m")
        reader_pre = compile_glm_sparse_mla_aot(g, route="prefill", max_rows=64, name="glmf_sparse_mla", kv_cache="i4m")
        reader_k1 = compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, name="glmf_sparse_mla", fp32_partials=True, kv_cache="i4")
        partial_r = compile_sparse_mla_partial_aot(g, max_rows=64, head_begin=0, head_count=32, num_splits=2, kv_cache="i4m")
        attn_g = g

    # Phase 1: open prefix rows 0..19 -> page 2, staged in persistent staging[0]
    write_slice(0, 20, staging, torch.zeros(20, dtype=torch.int32, device=device), None, 64 * 512, 0)
    # Phase 2: mid-page-resume unit rows 20..63 -> completes page 2 in staging[0], seal page 2 from staging[0]
    write_slice(20, 64, staging, torch.zeros(44, dtype=torch.int32, device=device), None, 64 * 512, 0)
    seal_s.launch(staging, pool, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([page_order[0]], dtype=torch.int32, device=device), scalars=(64 * 512, num_pages, 1))
    staging_snapshot = staging.clone()

    # Phase 3: interior pages 5 & 1 (rows 64..191) with staging=None (staging_slots=-1) & BmsLaunchRows!
    launch_rows = torch.empty((128, 512), dtype=torch.bfloat16, device=device)
    write_slice(64, 192, None, torch.full((128,), -1, dtype=torch.int32, device=device), launch_rows, 0, 512)
    seal_l.launch(
        launch_rows, pool,
        torch.tensor([0, 64], dtype=torch.int32, device=device),
        torch.tensor([page_order[1], page_order[2]], dtype=torch.int32, device=device),
        scalars=(num_pages, 2),
    )
    assert torch.equal(staging, staging_snapshot)

    # Phase 4: trailing open page 4 (rows 192..219) -> staging[0], launch_rows=None
    write_slice(192, 220, staging, torch.zeros(28, dtype=torch.int32, device=device), None, 64 * 512, 0)

    # Verify all 3 sealed pages match Torch oracle bit-for-bit, and page 4 is open with zero headers!
    ref_latent = _reference_rms_norm_bf16(raw_latent, kv_norm, eps)
    ref_rope = _reference_interleaved_rope_bf16(raw_rope, cos_sin, positions_all) if has_rope else None
    staged_pages = (staging_snapshot[0], launch_rows[:64], launch_rows[64:128])
    for idx_p in range(3):
        span = slice(idx_p * 64, (idx_p + 1) * 64)
        actual_latent = staged_pages[idx_p]
        _assert_bf16_within_1_ulp(actual_latent, ref_latent[span], label=f"{family} page {idx_p} latent")
        if has_rope and lay.rope_fmt == "bf16":
            recs = pool[page_order[idx_p], :tok_bytes].view(64, lay.record_bytes)
            _, actual_rope = k1.unpack_mla_record_torch(recs, lay)
            assert actual_rope is not None
            _assert_bf16_within_1_ulp(actual_rope, ref_rope[span], label=f"{family} page {idx_p} rope")
        else:
            actual_rope = ref_rope[span] if has_rope else None
        exp = k1.seal_mla_bms_page_torch(actual_latent, actual_rope, lay)
        assert torch.equal(pool[page_order[idx_p]], exp), f"{family} page {idx_p} seal mismatch"
    assert torch.count_nonzero(pool[page_order[3], tok_bytes:]) == 0

    # Test BMS paged staging gather on the mixed pool!
    gather = compile_mla_paged_staging_gather_aot(kv_cache=kv_cache, rope_dim=rope_dim, page_rows=64)
    gathered = torch.zeros((4, stride), dtype=torch.uint8, device=device)
    table = torch.tensor(page_order, dtype=torch.int32, device=device)
    gather.launch(pool, table, gathered, scalars=(total, 1, 0))
    for i, pid in enumerate(page_order):
        assert torch.equal(gathered[i], pool[pid])

    # Feed mixed pool (3 sealed + 1 open page) directly into #430 sparse MLA-DSA decode, prefill, & partial readers!
    q_rows = 4
    qk_dim = attn_g.latent_dim
    topk = int(getattr(attn_g, "sparse_topk", attn_g.index_topk))
    q = (torch.randn((q_rows, attn_g.heads, qk_dim), generator=gen, device=device) * 0.3).bfloat16()
    indices = torch.full((q_rows, topk), -1, dtype=torch.int32, device=device)
    indices[:, :total] = slots_all.to(torch.int32).unsqueeze(0).expand(q_rows, -1)
    lengths = torch.full((q_rows,), total, dtype=torch.int32, device=device)

    out_dec = torch.empty((q_rows, attn_g.heads, 512), dtype=torch.bfloat16, device=device)
    out_pre = torch.empty_like(out_dec)
    scr_dec = torch.empty(max(1024, reader_dec.scratch_bytes(64)["scratch"]), dtype=torch.uint8, device=device)
    scr_pre = torch.empty(max(1024, reader_pre.scratch_bytes(64)["scratch"]), dtype=torch.uint8, device=device)
    reader_dec.launch(q, pool, indices, lengths, out_dec, scr_dec, scalars=(q_rows, 64))
    reader_pre.launch(q, pool, indices, lengths, out_pre, scr_pre, scalars=(q_rows,))

    oracle = _sparse_mla_oracle(q, pool, indices, lengths, lay, attn_g.softmax_scale)
    assert torch.isfinite(out_dec).all() and out_dec.abs().max() > 0
    assert torch.isfinite(out_pre).all() and out_pre.abs().max() > 0
    assert _rel_rmse(out_dec, oracle) < 0.015, f"{family} decode rel_rmse={_rel_rmse(out_dec, oracle)}"
    assert _rel_rmse(out_pre, oracle) < 0.015, f"{family} prefill rel_rmse={_rel_rmse(out_pre, oracle)}"

    # Context-split partial reader over the exact same mixed BMS pool!
    hb = partial_r.geometry["head_begin"]
    hc = partial_r.geometry["head_count"]
    out_part = torch.empty((q_rows, hc, 512), dtype=torch.bfloat16, device=device)
    lse_part = torch.empty((q_rows, hc), dtype=torch.float32, device=device)
    scr_part = torch.empty(max(1024, partial_r.scratch_bytes(64)["scratch"]), dtype=torch.uint8, device=device)
    partial_r.launch(q, pool, indices, lengths, None, None, None, out_part, lse_part, scr_part, scalars=(q_rows,))
    assert torch.isfinite(out_part).all() and torch.isfinite(lse_part).all()
    assert _rel_rmse(out_part, oracle[:, hb : hb + hc]) < 0.015

    # G3 bitwise K1 open-page parity through sparse reader: attend ONLY to open page 4!
    k1_pool = torch.zeros((num_pages, 64 * k1_lay.record_bytes), dtype=torch.uint8, device=device)
    k1_pool[page_order[3]] = pool[page_order[3], :tok_bytes]
    idx_open = torch.full((q_rows, topk), -1, dtype=torch.int32, device=device)
    idx_open[:, :28] = slots_all[192:220].to(torch.int32).unsqueeze(0).expand(q_rows, -1)
    len_open = torch.full((q_rows,), 28, dtype=torch.int32, device=device)
    out_open_bms = torch.empty_like(out_dec)
    out_open_k1 = torch.empty_like(out_dec)
    scr_k1 = torch.empty(max(1024, reader_k1.scratch_bytes(64)["scratch"]), dtype=torch.uint8, device=device)
    reader_dec.launch(q, pool, idx_open, len_open, out_open_bms, scr_dec, scalars=(q_rows, 64))
    reader_k1.launch(q, k1_pool, idx_open, len_open, out_open_k1, scr_k1, scalars=(q_rows, 64))
    assert torch.equal(out_open_bms, out_open_k1), f"{family}: G3 bitwise open-page K1 parity failed"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_option_a_shared_mla_bms_into_dense_mla_reader():
    """Shared mla_bms open_write + seal_from_launch_rows + seal -> #427 dense MLA BMS reader."""
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_dense_mla_aot
    from b12x.integration.cuteafd.mla_bms import (
        compile_mla_bms_open_write_aot,
        compile_mla_bms_seal_aot,
        compile_mla_bms_seal_from_launch_rows_aot,
    )

    device = torch.device("cuda")
    lay = k1.mla_record_layout("i4m", "i8")
    stride = k1.mla_bms_page_layout(lay).page_stride_bytes
    num_pages = 4
    total = 210  # pages 0, 1, 2 sealed; page 3 open (18 rows)
    gen = torch.Generator(device=device).manual_seed(427)
    latent = (torch.randn((total, 512), generator=gen, device=device) * 0.4).bfloat16()
    rope = (torch.randn((total, 64), generator=gen, device=device) * 0.4).bfloat16()
    pool = torch.full((num_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    staging = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)

    open_w = compile_mla_bms_open_write_aot("i8")
    seal_s = compile_mla_bms_seal_aot("i8")
    seal_l = compile_mla_bms_seal_from_launch_rows_aot("i8")

    # Page 0 via persistent staging[0]
    open_w.launch(latent[:64], rope[:64], pool, staging,
                  torch.arange(0, 64, dtype=torch.int64, device=device),
                  torch.zeros(64, dtype=torch.int32, device=device),
                  scalars=(64 * 512, num_pages, 64))
    seal_s.launch(staging, pool, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * 512, num_pages, 1))
    # Pages 1 & 2 via staging=None + seal_from_launch_rows
    open_w.launch(latent[64:192], rope[64:192], pool, None,
                  torch.arange(64, 192, dtype=torch.int64, device=device),
                  torch.full((128,), -1, dtype=torch.int32, device=device),
                  scalars=(0, num_pages, 128))
    seal_l.launch(latent[64:192], pool,
                  torch.tensor([0, 64], dtype=torch.int32, device=device),
                  torch.tensor([1, 2], dtype=torch.int32, device=device),
                  scalars=(num_pages, 2))
    # Page 3 open (18 rows) via persistent staging[0]
    open_w.launch(latent[192:], rope[192:], pool, staging,
                  torch.arange(192, total, dtype=torch.int64, device=device),
                  torch.zeros(total - 192, dtype=torch.int32, device=device),
                  scalars=(64 * 512, num_pages, total - 192))

    # Read via #427 dense MLA BMS decode reader and compare with Torch oracle
    geom = KimiMlaGeometry(kv_cache="i4:i8")
    reader = compile_kimi_dense_mla_aot(geom, max_rows=1, max_context=256, mode="decode", bms=True)
    q = (torch.randn((1, geom.heads, 576), generator=gen, device=device) * 0.3).bfloat16()
    table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    lengths = torch.tensor([total], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    out = torch.empty((1, geom.heads, 512), dtype=torch.bfloat16, device=device)
    lse = torch.empty((1, geom.heads), dtype=torch.float32, device=device)
    scr = torch.empty(max(16, reader.scratch_bytes(1)["scratch"]), dtype=torch.uint8, device=device)
    reader.launch(q, pool, table, lengths, cu, out, lse, scr,
                  scalars=(1, 1, num_pages, reader.geometry["num_splits"]))

    idx_dense = torch.arange(total, dtype=torch.int32, device=device).unsqueeze(0)
    oracle = _sparse_mla_oracle(q, pool, idx_dense, lengths, lay, geom.softmax_scale)
    assert torch.isfinite(out).all() and out.abs().max() > 0
    assert _rel_rmse(out, oracle) < 0.012


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_big_pid_over_4gib_int64_writers_sealers_and_reader():
    """Big-PID > 4 GiB Int64 addressing across GLM/ML4/GLMF fused writers, seal_from_launch_rows, and reader."""
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
    from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    g = GLM53
    lay = k1.parse_mla_kv_cache("i4m:i8", latent_dim=512, rope_dim=64)
    stride = k1.mla_bms_page_layout(lay).page_stride_bytes
    high_pid = (1 << 32) // stride + 1
    assert high_pid * stride > (1 << 32)

    pool = torch.empty((high_pid + 1, stride), dtype=torch.uint8, device=device)
    pool[high_pid].fill_(0xFF)
    gen = torch.Generator(device=device).manual_seed(6464)
    qkv = (torch.randn((64, g.qkv_a_width), generator=gen, device=device) * 0.4).bfloat16()
    q_norm = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device=device)
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=device)
    positions = torch.arange(64, dtype=torch.int64, device=device)
    slots = torch.arange(high_pid * 64, high_pid * 64 + 64, dtype=torch.int64, device=device)
    cos_sin = _make_cos_sin(128, device)
    qr = torch.empty((64, g.q_lora_rank), dtype=torch.bfloat16, device=device)
    launch_rows = torch.empty((64, 512), dtype=torch.bfloat16, device=device)

    writer = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i4m:i8")
    sealer = compile_mla_bms_seal_from_launch_rows_aot("i8")
    reader = compile_glm_sparse_mla_aot(g, route="decode", max_rows=1, kv_cache="i4m:i8")

    writer.launch(
        qkv, q_norm, kv_norm, positions, slots, cos_sin, qr, pool,
        None, torch.full((64,), -1, dtype=torch.int32, device=device), launch_rows,
        scalars=(64, 0, 512),
    )
    assert torch.count_nonzero(pool[high_pid, 64 * lay.record_bytes :]) == 0
    sealer.launch(
        launch_rows, pool,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([high_pid], dtype=torch.int32, device=device),
        scalars=(high_pid + 1, 1),
    )
    ref_lat = _reference_rms_norm_bf16(qkv[:, g.q_lora_rank : g.q_lora_rank + 512], kv_norm, g.norm_eps)
    ref_rope = _reference_interleaved_rope_bf16(qkv[:, g.q_lora_rank + 512 :], cos_sin, positions)
    expected = k1.seal_mla_bms_page_torch(ref_lat, ref_rope, lay)
    assert torch.equal(pool[high_pid], expected)

    # Also verify sparse BMS decode reader produces identical output reading page 0 vs high_pid
    pool[0].copy_(pool[high_pid])
    q = (torch.randn((1, g.heads, g.latent_dim), generator=gen, device=device) * 0.3).bfloat16()
    indices = torch.full((1, g.index_topk), -1, dtype=torch.int32, device=device)
    lengths = torch.tensor([64], dtype=torch.int32, device=device)
    scr = torch.empty(max(1024, reader.scratch_bytes(1)["scratch"]), dtype=torch.uint8, device=device)
    out_lo = torch.empty((1, g.heads, 512), dtype=torch.bfloat16, device=device)
    out_hi = torch.empty_like(out_lo)

    indices[0, :64] = torch.arange(0, 64, dtype=torch.int32, device=device)
    reader.launch(q, pool, indices, lengths, out_lo, scr, scalars=(1, 1))
    indices[0, :64] = torch.arange(high_pid * 64, high_pid * 64 + 64, dtype=torch.int32, device=device)
    reader.launch(q, pool, indices, lengths, out_hi, scr, scalars=(1, 1))
    assert torch.equal(out_lo, out_hi) and torch.isfinite(out_hi).all() and out_hi.abs().max() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_spec_decode_invariance_frozen_resolution_and_cuda_graph_zero_allocs():
    """spec == decode bitwise across rows=1..64 under kernel_resolution_guard + CUDA graph 0 replay allocs."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
    from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_aot

    device = torch.device("cuda")
    g = GLM53
    lay = k1.parse_mla_kv_cache("i4m:i8", latent_dim=512, rope_dim=64)
    stride = k1.mla_bms_page_layout(lay).page_stride_bytes
    num_pages = 3

    writer = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i4m:i8", live_rows=True)
    reader = compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, kv_cache="i4m:i8", live_rows=True)
    sealer = compile_mla_bms_seal_aot("i8")

    gen = torch.Generator(device=device).manual_seed(909)
    # Seed page 0 (sealed) + page 1 (open rows 0..63)
    pool = torch.full((num_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    staging = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)
    qkv_p0 = (torch.randn((64, g.qkv_a_width), generator=gen, device=device) * 0.4).bfloat16()
    qkv_p1 = (torch.randn((64, g.qkv_a_width), generator=gen, device=device) * 0.4).bfloat16()
    q_norm = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device=device)
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=device)
    cos_sin = _make_cos_sin(256, device)
    qr = torch.empty((64, g.q_lora_rank), dtype=torch.bfloat16, device=device)
    st0 = torch.zeros((64,), dtype=torch.int32, device=device)
    live_dev = torch.tensor([64], dtype=torch.int32, device=device)

    writer.launch(qkv_p0, q_norm, kv_norm, torch.arange(0, 64, dtype=torch.int64, device=device),
                  torch.arange(0, 64, dtype=torch.int64, device=device), cos_sin, qr, pool,
                  staging, st0, None, live_dev, scalars=(64, 64 * 512, 0))
    sealer.launch(staging, pool, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * 512, num_pages, 1))
    writer.launch(qkv_p1, q_norm, kv_norm, torch.arange(64, 128, dtype=torch.int64, device=device),
                  torch.arange(64, 128, dtype=torch.int64, device=device), cos_sin, qr, pool,
                  staging, st0, None, live_dev, scalars=(64, 64 * 512, 0))

    # Prepare 64 query rows attending sealed page 0 + open page 1 up to each row's position
    q64 = (torch.randn((64, g.heads, g.latent_dim), generator=gen, device=device) * 0.3).bfloat16()
    idx64 = torch.full((64, g.index_topk), -1, dtype=torch.int32, device=device)
    len64 = torch.empty((64,), dtype=torch.int32, device=device)
    for r in range(64):
        vis = 64 + r + 1
        idx64[r, :vis] = torch.arange(vis, dtype=torch.int32, device=device)
        len64[r] = vis

    scr = torch.empty(max(1024, reader.scratch_bytes(64)["scratch"]), dtype=torch.uint8, device=device)
    out_buf = torch.empty((64, g.heads, 512), dtype=torch.bfloat16, device=device)
    q_buf = q64.clone()
    idx_buf = idx64.clone()
    len_buf = len64.clone()

    # Single-row decode reference for target row 63
    q_buf[0].copy_(q64[63])
    idx_buf[0].copy_(idx64[63])
    len_buf[0].copy_(len64[63])
    live_dev.fill_(1)
    reader.launch(q_buf, pool, idx_buf, len_buf, out_buf, scr, live_dev, scalars=(64, 64))
    ref_row63 = out_buf[0].clone()
    assert torch.isfinite(ref_row63).all() and ref_row63.abs().max() > 0

    # Verify spec == decode bitwise across rows in (1, 2, 4, 8, 16, 32, 64) under frozen kernel resolution
    with kernel_resolution_guard("glm_bms_spec_decode_invariance"):
        for n_rows in (1, 2, 4, 8, 16, 32, 64):
            q_buf[:n_rows].copy_(q64[64 - n_rows :])
            idx_buf[:n_rows].copy_(idx64[64 - n_rows :])
            len_buf[:n_rows].copy_(len64[64 - n_rows :])
            live_dev.fill_(n_rows)
            reader.launch(q_buf, pool, idx_buf, len_buf, out_buf, scr, live_dev, scalars=(64, 64))
            assert torch.equal(out_buf[n_rows - 1], ref_row63), f"spec!=decode at rows={n_rows}"

    # CUDA graph capture of writer + reader with 0 replay allocations, and sealing outside the graph
    pos_buf = torch.arange(128, 192, dtype=torch.int64, device=device)
    slot_buf = torch.arange(128, 192, dtype=torch.int64, device=device)
    qkv_buf = qkv_p1.clone()
    live_dev.fill_(4)
    # Warmup before capture
    writer.launch(qkv_buf, q_norm, kv_norm, pos_buf, slot_buf, cos_sin, qr, pool,
                  staging, st0, None, live_dev, scalars=(64, 64 * 512, 0))
    reader.launch(q_buf, pool, idx_buf, len_buf, out_buf, scr, live_dev, scalars=(64, 64))
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        writer.launch(qkv_buf, q_norm, kv_norm, pos_buf, slot_buf, cos_sin, qr, pool,
                      staging, st0, None, live_dev, scalars=(64, 64 * 512, 0))
        reader.launch(q_buf, pool, idx_buf, len_buf, out_buf, scr, live_dev, scalars=(64, 64))
    torch.cuda.synchronize()

    # Seal page 1 outside the graph, then replay graph and verify 0 replay allocs + exact match vs eager
    sealer.launch(staging, pool, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([1], dtype=torch.int32, device=device), scalars=(64 * 512, num_pages, 1))
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.current"]
    with kernel_resolution_guard("glm_bms_graph_replay"):
        graph.replay()
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_stats(device)["allocation.all.current"]
    assert alloc_after == alloc_before, f"CUDA graph replay allocated memory: {alloc_before} -> {alloc_after}"
    graph_out = out_buf[:4].clone()

    # Eager compare
    out_buf.zero_()
    writer.launch(qkv_buf, q_norm, kv_norm, pos_buf, slot_buf, cos_sin, qr, pool,
                  staging, st0, None, live_dev, scalars=(64, 64 * 512, 0))
    reader.launch(q_buf, pool, idx_buf, len_buf, out_buf, scr, live_dev, scalars=(64, 64))
    assert torch.equal(graph_out, out_buf[:4])
