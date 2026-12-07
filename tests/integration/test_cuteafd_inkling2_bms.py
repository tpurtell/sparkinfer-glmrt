"""BMS (``sealkv_i4``, ``i4m`` / ``i8:i4m``) end-to-end validation for Inkling 2 Small (TP1 & TP2)
and Inkling 2 Mini (#415).

Covers:
  - CPU contracts: #411 shared vector byte parity (Small TP1 8x128, Small TP2 4x128, Mini 8x128),
    ``shared/bms_kernels.rs`` ``SealGeometry`` alignment, negative ``validate_scalars`` checks
    (``staging_slot_stride % 8 != 0``, ``launch_rows_stride != 0 and != C`` incl. ``C + 8``,
    ``num_pages < 0``), and fail-closed refusals (SWA/local window, ``page_rows != 64``,
    rotated ``i4mr``/``i8:i4mr`` +RHT_128, ``_PackInt`` BMS refusal).
  - Offline CPU-only SM120 (``x86_64``) and SM121 (``aarch64``) AOT export of EVERY Inkling Small
    (TP1 & TP2) and Mini (``m64``, ``m128``, ``m4096``) BMS program (``kv_pack`` BF16/F32/live_rows,
    ``global_attention`` decode & prefill, direct ``InklingGqaAttention`` prefill, ``seal``,
    ``seal_from_launch_rows``) + header contract + ``cuobjdump`` zero-spill check
    (``STACK == 0, LOCAL == 0``).
  - GPU End-to-End Torch oracle (WITH non-zero relative-position bias AND per-row unscaled sink!)
    + exact G3 bitwise K1 open-page parity (``i4m == i4``, ``i8:i4m == i8:i4``) across:
      * Small TP1 (``Q48/KV8/D128``), Small TP2 (``Q24/KV4/D128``), Mini (``Q24/KV8/D128``)
      * ``InklingGqaAttention`` decode (single-split & multi-split through ``InklingSplitMerge``)
        and direct ``InklingGqaAttention`` prefill
      * ``InklingM128IntPrefill`` prefill (Phase 1 zero-bias + Phase 2 biased + causal diagonal)
      * Both ``torch.bfloat16`` and ``torch.float32`` post-conv/post-clip/post-V-norm writer inputs
        (verifying BF16 staging parity and ``live_rows_ptr`` masking)
  - Review #1152 I1 page-crossing negative overwrite proof vs positive split-and-seal proof.
  - Review #1152 I2 Option (a) mixed prefill + decode E2E using strictly 1 persistent staging slot
    (``staging_slots = -1`` interior pages sealed from ``launch_rows`` + leading/trailing pages
    sealed from persistent ``staging`` + decode ``launch_rows_stride = 0`` untouched) + OOB
    ``page_id >= num_pages`` / ``< 0`` bounds guard.
  - Big-PID ``> 4 GiB`` ``Int64`` pool-tail test with poisoned lower pool + poisoned headers.
  - Strict ``spec == decode`` bitwise invariance across ``rows = 1, 2, 4, 8, 16, 32, 64`` (and
    Mini ``m128``) under ``kernel_resolution_guard`` + CUDA graph replay with 0 replay allocs.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_411 = ROOT / "tests/attention/fixtures/bms-sealkv-i4-vectors.json"
BMS_FORMATS = ("i4m", "i8:i4m")


def _inkling_geometries():
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL

    small_tp2 = replace(INKLING2_SMALL, name="inkling2_tp2", heads=24, kv_heads=4)
    return {
        "small": INKLING2_SMALL,
        "small_tp2": small_tp2,
        "mini": INKLING2_MINI,
    }


def _make_biased(shape: tuple[int, ...], *, device: torch.device, seed: int) -> torch.Tensor:
    """Create BF16 activations with persistent per-channel bias + 16-token block drift."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    rows = shape[0]
    rest = shape[1:]
    bias = torch.randn((1, *rest), generator=gen, device=device, dtype=torch.float32) * 2.1
    noise = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * 0.35
    num_blk = (rows + 15) // 16
    drift = torch.randn((num_blk, 1, *rest), generator=gen, device=device, dtype=torch.float32) * 0.65
    drift = drift.expand(num_blk, 16, *rest).reshape(num_blk * 16, *rest)[:rows]
    return (bias + drift + noise).to(torch.bfloat16).contiguous()


def _torch_inkling_bms_attention_oracle(
    q: torch.Tensor,
    cache_pages: torch.Tensor,
    page_table: torch.Tensor,
    table_indices: torch.Tensor,
    positions: torch.Tensor,
    rel: torch.Tensor,
    sinks: torch.Tensor,
    *,
    kv_heads: int,
    head_dim: int,
    extent: int,
    kv_format: str,
    softmax_scale: float,
) -> torch.Tensor:
    """Independent Torch oracle: unpack physical BMS pages (open or sealed) then compute exact
    Inkling biased-sink causal GQA (FP32 QK + relative bias, FP32 softmax with unscaled per-row
    sink, BF16 P for PV, FP32 PV accumulate, BF16 output)."""
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import unpack_gqa_bms_page_torch

    layout = integer_record_layout(kv_heads, head_dim, head_dim, kv_format)
    rows, heads, _ = q.shape
    group = heads // kv_heads
    unpacked_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_page(pid: int) -> tuple[torch.Tensor, torch.Tensor]:
        if pid not in unpacked_cache:
            k_p, v_p = unpack_gqa_bms_page_torch(cache_pages[pid], layout, page_rows=64)
            assert v_p is not None
            unpacked_cache[pid] = (k_p, v_p)
        return unpacked_cache[pid]

    outs = []
    for r in range(rows):
        pos = int(positions[r].item())
        if pos < 0:
            outs.append(torch.zeros((heads, head_dim), dtype=torch.bfloat16, device=q.device))
            continue
        n_keys = pos + 1
        n_pages = (n_keys + 63) // 64
        pt_row = page_table[int(table_indices[r].item())]
        ks, vs = [], []
        for pi in range(n_pages):
            kp, vp = _get_page(int(pt_row[pi].item()))
            ks.append(kp)
            vs.append(vp)
        k_seq = torch.cat(ks, dim=0)[:n_keys]  # [n_keys, kv_heads, head_dim] bf16
        v_seq = torch.cat(vs, dim=0)[:n_keys]
        keys = k_seq.float().repeat_interleave(group, dim=1)  # [n_keys, heads, head_dim]
        values = v_seq.float().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,khd->hk", q[r].float(), keys) * softmax_scale
        dist = torch.arange(pos, -1, -1, device=q.device)
        bias = torch.where(
            dist[None, :] < extent,
            rel[r].float()[:, dist.clamp_max(extent - 1)],
            torch.zeros((1, 1), device=q.device, dtype=torch.float32),
        )
        scores = scores + bias
        logits = torch.cat([scores, sinks[r, :, None].float()], dim=1)
        probs = torch.softmax(logits, dim=1)[:, :-1].to(torch.bfloat16).float()
        o = torch.einsum("hk,khd->hd", probs, values).to(torch.bfloat16)
        outs.append(o)
    return torch.stack(outs, dim=0)


def _assert_close_to_oracle(actual: torch.Tensor, oracle: torch.Tensor, *, label: str) -> None:
    assert actual.shape == oracle.shape, f"{label}: shape mismatch {actual.shape} vs {oracle.shape}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite output"
    assert torch.count_nonzero(actual) > 0, f"{label}: all-zero output"
    af = actual.float().reshape(-1)
    of = oracle.float().reshape(-1)
    cos = F.cosine_similarity(af.unsqueeze(0), of.unsqueeze(0)).item()
    max_diff = (af - of).abs().max().item()
    rel_l2 = (af - of).norm().item() / max(of.norm().item(), 1e-6)
    assert cos > 0.9999, f"{label}: cos={cos:.6f} max_diff={max_diff:.5f} rel_l2={rel_l2:.5f}"
    assert rel_l2 < 0.015, f"{label}: rel_l2={rel_l2:.5f} cos={cos:.6f} max_diff={max_diff:.5f}"


def _attn_scalars(prog, rows: int, table_stride: int, tiles: int) -> tuple[int, ...]:
    if prog.geometry.get("runtime_sm_count"):
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        return (rows, table_stride, tiles, sms)
    return (rows, table_stride, tiles)


# ---------------------------------------------------------------------------
# 1. CPU Contracts, #411 Layout Vectors, validate_scalars, Fail-Closed & AOT
# ---------------------------------------------------------------------------


def test_inkling2_bms_contracts_411_vectors_and_fail_closed_cpu() -> None:
    from b12x.attention._shared.gqa_int_cache import (
        integer_bms_channels,
        integer_page_layout,
        integer_record_layout,
    )
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd._inkling2_kernels import InklingGqaAttention
    from b12x.integration.cuteafd._inkling2_mini_prefill import InklingM128IntPrefill
    from b12x.integration.cuteafd.inkling2_attention import (
        compile_inkling2_attention_aot,
        compile_inkling2_bms_seal_aot,
        compile_inkling2_bms_seal_from_launch_rows_aot,
        page_stride_bytes,
        record_bytes,
    )
    from b12x.integration.cuteafd.inkling2_glue import (
        _PackInt,
        _PackIntBms,
        compile_inkling2_kv_pack_aot,
    )

    geoms = _inkling_geometries()
    vectors = json.loads(FIXTURE_411.read_text(encoding="utf-8"))
    pages_by_name = {entry["name"]: entry for entry in vectors["pages"]}

    # 1. Exact #411 shared vector byte parity for Small TP1 (8x128), Small TP2 (4x128), Mini (8x128).
    expected_table = {
        ("small", "i4m"): ("8x128", 1104, 1056, 74_880, 2048),
        ("small", "i8:i4m"): ("8x128", 1632, 528, 106_560, 1024),
        ("small_tp2", "i4m"): ("4x128", 560, 544, 38_016, 1024),
        ("small_tp2", "i8:i4m"): ("4x128", 816, 272, 53_312, 512),
        ("mini", "i4m"): ("8x128", 1104, 1056, 74_880, 2048),
        ("mini", "i8:i4m"): ("8x128", 1632, 528, 106_560, 1024),
    }
    for key, (tag, exp_r, exp_h, exp_stride, exp_c) in expected_table.items():
        fam, fmt = key
        g = geoms[fam]
        vec = pages_by_name[f"gqa_rows {fmt} {tag}"]
        assert vec["record_bytes"] == exp_r
        assert vec["header_bytes"] == exp_h
        assert 64 * vec["record_bytes"] + 4 * vec["header_bytes"] == exp_stride
        assert record_bytes(g, fmt) == exp_r
        assert page_stride_bytes(g, "global", fmt) == exp_stride
        rec = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
        page = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
        assert page.header_bytes == exp_h
        assert page.page_stride_bytes == exp_stride
        assert integer_bms_channels(rec) == exp_c

    # 2. Fail-closed checks: rotated +RHT_128 refused everywhere.
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            record_bytes(INKLING2_SMALL, rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            page_stride_bytes(INKLING2_SMALL, "global", rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            compile_inkling2_attention_aot(INKLING2_SMALL, kind="global", route="decode", max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            compile_inkling2_attention_aot(INKLING2_MINI, kind="global", route="prefill", max_rows=128, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            compile_inkling2_kv_pack_aot(heads=8, dim=128, input_dtype=torch.bfloat16, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            compile_inkling2_bms_seal_aot(INKLING2_SMALL, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            compile_inkling2_bms_seal_from_launch_rows_aot(INKLING2_MINI, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            InklingGqaAttention(
                heads=48, kv_heads=8, tokens=1, window=0, paged=True,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=rot_fmt,
            )
        with pytest.raises(ValueError, match="RHT_128"):
            InklingM128IntPrefill(
                heads=24, kv_heads=8, window=0, paged=True,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=rot_fmt,
            )
        with pytest.raises(ValueError, match="RHT_128"):
            _PackIntBms(8, 128, rot_fmt)

    # 3. Fail-closed checks: SWA/local window, non-paged, page_rows != 64, and _PackInt BMS refusal.
    bad_page_small = replace(INKLING2_SMALL, page_rows=32)
    bad_page_mini = replace(INKLING2_MINI, page_rows=32)
    for fmt in BMS_FORMATS:
        with pytest.raises(ValueError):
            page_stride_bytes(INKLING2_SMALL, "local", fmt)
        with pytest.raises(ValueError):
            compile_inkling2_attention_aot(INKLING2_SMALL, kind="local", route="decode", max_rows=64, kv_format=fmt)
        with pytest.raises(ValueError):
            compile_inkling2_attention_aot(INKLING2_MINI, kind="local", route="prefill", max_rows=128, kv_format=fmt)
        with pytest.raises(ValueError, match="page_rows == 64"):
            page_stride_bytes(bad_page_small, "global", fmt)
        with pytest.raises(ValueError, match="page_rows == 64"):
            compile_inkling2_attention_aot(bad_page_small, kind="global", route="decode", max_rows=64, kv_format=fmt)
        with pytest.raises(ValueError, match="page_rows == 64"):
            compile_inkling2_attention_aot(bad_page_mini, kind="global", route="prefill", max_rows=128, kv_format=fmt)
        with pytest.raises(ValueError, match="page_rows == 64"):
            compile_inkling2_kv_pack_aot(heads=8, dim=128, input_dtype=torch.bfloat16, kv_format=fmt, page_rows=32)
        with pytest.raises(ValueError, match="page_rows == 64"):
            compile_inkling2_bms_seal_aot(bad_page_small, kv_format=fmt)
        with pytest.raises(ValueError, match="page_rows == 64"):
            compile_inkling2_bms_seal_from_launch_rows_aot(bad_page_mini, kv_format=fmt)
        with pytest.raises(ValueError, match="page_rows == 64"):
            InklingGqaAttention(
                heads=48, kv_heads=8, tokens=1, window=0, paged=True,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=fmt, page_rows=32,
            )
        with pytest.raises(ValueError, match="page_rows == 64"):
            InklingM128IntPrefill(
                heads=24, kv_heads=8, window=0, paged=True,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=fmt, page_rows=32,
            )
        with pytest.raises(ValueError):
            InklingGqaAttention(
                heads=48, kv_heads=8, tokens=1, window=1024, paged=False,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=fmt,
            )
        with pytest.raises(ValueError):
            InklingGqaAttention(
                heads=48, kv_heads=8, tokens=1, window=1024, paged=True,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=fmt,
            )
        with pytest.raises(ValueError):
            InklingM128IntPrefill(
                heads=24, kv_heads=8, window=1024, paged=False,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=fmt,
            )
        with pytest.raises(ValueError):
            InklingM128IntPrefill(
                heads=24, kv_heads=8, window=1024, paged=True,
                extent=1024, softmax_scale=128 ** -0.5, kv_format=fmt,
            )
        with pytest.raises(ValueError):
            _PackInt(8, 128, fmt)


def test_inkling2_bms_negative_validate_scalars_cpu() -> None:
    """Host validate_scalars must fail closed on invalid staging_slot_stride, launch_rows_stride, and num_pages."""
    script = r"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import pytest
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL, exportable_compilation
from b12x.integration.cuteafd.inkling2_attention import (
    compile_inkling2_bms_seal_aot,
    compile_inkling2_bms_seal_from_launch_rows_aot,
)
from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

describe_target(120)
with exportable_compilation():
    pack_i4m = compile_inkling2_kv_pack_aot(heads=8, dim=128, input_dtype=torch.bfloat16, kv_format="i4m")
    pack_i8_i4m_tp2 = compile_inkling2_kv_pack_aot(heads=4, dim=128, input_dtype=torch.float32, kv_format="i8:i4m")
    seal_stage = compile_inkling2_bms_seal_aot(INKLING2_SMALL, kv_format="i4m")
    seal_lr = compile_inkling2_bms_seal_from_launch_rows_aot(INKLING2_MINI, kv_format="i8:i4m")

assert pack_i4m.validate_scalars is not None
assert pack_i8_i4m_tp2.validate_scalars is not None
assert seal_stage.validate_scalars is not None
assert seal_lr.validate_scalars is not None

# Valid scalar tuples succeed.
pack_i4m.validate_scalars((4, 64 * 2048, 0))
pack_i4m.validate_scalars((4, 64 * 2048, 2048))
pack_i8_i4m_tp2.validate_scalars((4, 64 * 512, 0))
pack_i8_i4m_tp2.validate_scalars((4, 64 * 512, 512))
seal_stage.validate_scalars((64 * 2048, 16, 2))
seal_lr.validate_scalars((16, 2))

# Invalid staging_slot_stride (% 8 != 0, < 0, bool).
for bad_slot in (1, 4, 7, 2044, -8, True):
    with pytest.raises(ValueError):
        pack_i4m.validate_scalars((4, bad_slot, 0))
    with pytest.raises(ValueError):
        seal_stage.validate_scalars((bad_slot, 16, 1))

# Invalid launch_rows_stride (must be 0 or exact C; C + 8, C - 8, 8, -C, bool all fail!).
for bad_lr in (1, 8, 2040, 2048 + 8, 4096, -2048, True):
    with pytest.raises(ValueError):
        pack_i4m.validate_scalars((4, 64 * 2048, bad_lr))
for bad_lr in (1, 8, 504, 512 + 8, 1024, -512, True):
    with pytest.raises(ValueError):
        pack_i8_i4m_tp2.validate_scalars((4, 64 * 512, bad_lr))

# Invalid num_pages (< 0, bool).
for bad_np in (-1, -64, True):
    with pytest.raises(ValueError):
        seal_stage.validate_scalars((64 * 2048, bad_np, 1))
    with pytest.raises(ValueError):
        seal_lr.validate_scalars((bad_np, 1))

assert not torch.cuda.is_initialized()
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"validate_scalars check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize("arch", [120, 121])
def test_inkling2_bms_offline_aot_export_cpu(tmp_path: Path, arch: int) -> None:
    """Offline CPU-only SM120/SM121 AOT export + header contract + cuobjdump STACK==0/LOCAL==0 across all Inkling BMS programs."""
    script = r"""
from dataclasses import replace
import json, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import (
    INKLING2_MINI,
    INKLING2_SMALL,
    exportable_compilation,
    validate_exported_header,
)
from b12x.integration.cuteafd.inkling2_attention import (
    compile_inkling2_attention_aot,
    compile_inkling2_bms_seal_aot,
    compile_inkling2_bms_seal_from_launch_rows_aot,
)
from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot
from scripts.export_lfm3 import parse_resource_usage

out_dir = Path(sys.argv[1])
arch = int(sys.argv[2])
host = "x86_64" if arch == 120 else "aarch64"
describe_target(arch)
out_dir.mkdir(parents=True, exist_ok=True)
small_tp2 = replace(INKLING2_SMALL, name="inkling2_tp2", heads=24, kv_heads=4)

records = {}
with exportable_compilation():
    programs = {}
    # Writers: Small TP1 (F32 & BF16), Small TP2 (F32 & BF16), Mini (BF16 & live_rows).
    for fmt in ("i4m", "i8:i4m"):
        tag = fmt.replace(":", "_")
        programs[f"inkling2_kv_pack_{tag}_f32"] = compile_inkling2_kv_pack_aot(
            heads=8, dim=128, input_dtype=torch.float32, max_rows=4096, kv_format=fmt
        )
        programs[f"inkling2_kv_pack_{tag}_bf16"] = compile_inkling2_kv_pack_aot(
            heads=8, dim=128, input_dtype=torch.bfloat16, max_rows=4096, kv_format=fmt
        )
        programs[f"inkling2_kv_pack_{tag}_f32_tp2"] = compile_inkling2_kv_pack_aot(
            heads=4, dim=128, input_dtype=torch.float32, max_rows=4096, kv_format=fmt
        )
        programs[f"inkling2_kv_pack_{tag}_bf16_tp2_live"] = compile_inkling2_kv_pack_aot(
            heads=4, dim=128, input_dtype=torch.bfloat16, max_rows=4096, kv_format=fmt, live_rows=True
        )
        # Global attention: Small TP1, Small TP2, Mini (decode m64, Mini m128, prefill m4096).
        programs[f"inkling2_global_decode_{tag}_m64"] = compile_inkling2_attention_aot(
            INKLING2_SMALL, kind="global", route="decode", max_rows=64, kv_format=fmt
        )
        programs[f"inkling2_global_prefill_{tag}_m4096"] = compile_inkling2_attention_aot(
            INKLING2_SMALL, kind="global", route="prefill", max_rows=4096, kv_format=fmt
        )
        programs[f"inkling2_global_decode_{tag}_m64_tp2"] = compile_inkling2_attention_aot(
            small_tp2, kind="global", route="decode", max_rows=64, kv_format=fmt
        )
        programs[f"inkling2_global_prefill_{tag}_m4096_tp2"] = compile_inkling2_attention_aot(
            small_tp2, kind="global", route="prefill", max_rows=4096, kv_format=fmt
        )
        programs[f"inkling2_mini_global_decode_{tag}_m64"] = compile_inkling2_attention_aot(
            INKLING2_MINI, kind="global", route="decode", max_rows=64, kv_format=fmt
        )
        programs[f"inkling2_mini_global_decode_{tag}_m128"] = compile_inkling2_attention_aot(
            INKLING2_MINI, kind="global", route="decode", max_rows=128, kv_format=fmt
        )
        programs[f"inkling2_mini_global_prefill_{tag}_m4096"] = compile_inkling2_attention_aot(
            INKLING2_MINI, kind="global", route="prefill", max_rows=4096, kv_format=fmt
        )
        # Sealers (staging + BmsLaunchRows): TP1 (8x128) and TP2 (4x128).
        programs[f"inkling2_bms_seal_kv_{tag}"] = compile_inkling2_bms_seal_aot(INKLING2_SMALL, kv_format=fmt)
        programs[f"inkling2_bms_seal_from_kv_{tag}"] = compile_inkling2_bms_seal_from_launch_rows_aot(
            INKLING2_SMALL, kv_format=fmt
        )
        programs[f"inkling2_bms_seal_kv_{tag}_tp2"] = compile_inkling2_bms_seal_aot(small_tp2, kv_format=fmt)
        programs[f"inkling2_bms_seal_from_kv_{tag}_tp2"] = compile_inkling2_bms_seal_from_launch_rows_aot(
            small_tp2, kv_format=fmt
        )
        programs[f"inkling2_mini_bms_seal_kv_{tag}"] = compile_inkling2_bms_seal_aot(INKLING2_MINI, kv_format=fmt)
        programs[f"inkling2_mini_bms_seal_from_kv_{tag}"] = compile_inkling2_bms_seal_from_launch_rows_aot(
            INKLING2_MINI, kv_format=fmt
        )
        # Also export direct single-split decode (max_splits=1) for i4m and i8:i4m (InklingGqaAttention direct=True).
        programs[f"inkling2_global_decode_direct_{tag}_m64"] = compile_inkling2_attention_aot(
            INKLING2_SMALL, kind="global", route="decode", max_rows=64, max_splits=1, kv_format=fmt
        )
        programs[f"inkling2_mini_global_decode_direct_{tag}_m128"] = compile_inkling2_attention_aot(
            INKLING2_MINI, kind="global", route="decode", max_rows=128, max_splits=1, kv_format=fmt
        )

    for name, prog in programs.items():
        prog.export_to_c(str(out_dir), name, f"cuteafd_{name}", host_machine=host)
        hdr = validate_exported_header(prog, out_dir / f"{name}.h", f"cuteafd_{name}")
        res = parse_resource_usage(out_dir / f"{name}.o")
        records[name] = {
            "abi": prog.abi,
            "geometry": prog.geometry,
            "header": hdr,
            "resources": res,
        }

assert not torch.cuda.is_initialized(), "offline export initialized CUDA"
(out_dir / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(arch)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Offline export failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    docs = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))

    # Verify Option (a) writer ABI, attention ABI, sealer shared/bms_kernels.rs geometry, and zero spills.
    pack_f32 = docs["inkling2_kv_pack_i4m_f32"]
    assert pack_f32["geometry"]["kv_bms_page_version"] == 1
    assert pack_f32["geometry"]["page_stride_bytes"] == 74_880
    assert pack_f32["geometry"]["record_bytes"] == 1104
    assert pack_f32["geometry"]["header_bytes"] == 1056
    assert pack_f32["geometry"]["staging_channels"] == 2048
    assert pack_f32["geometry"]["staging_row_bytes"] == 4096
    assert pack_f32["abi"]["pointers"] == [
        ["k", "float32", "[rows,8,128]", "in"],
        ["v", "float32", "[rows,8,128]", "in"],
        ["slots", "int64", "[rows]", "in"],
        ["cache", "uint8", "[pages,74880]", "inout"],
        ["staging", "bfloat16", "[staging_slots,64,2048]", "inout"],
        ["staging_slots", "int32", "[rows]", "in"],
        ["launch_rows", "bfloat16", "[rows,2048]", "out"],
    ]
    assert pack_f32["abi"]["scalars"] == [
        ["rows", "int32"],
        ["staging_slot_stride", "int64"],
        ["launch_rows_stride", "int64"],
    ]

    pack_tp2_live = docs["inkling2_kv_pack_i8_i4m_bf16_tp2_live"]
    assert pack_tp2_live["geometry"]["page_stride_bytes"] == 53_312
    assert pack_tp2_live["geometry"]["staging_channels"] == 512
    assert pack_tp2_live["abi"]["pointers"][-4:] == [
        ["staging", "bfloat16", "[staging_slots,64,512]", "inout"],
        ["staging_slots", "int32", "[rows]", "in"],
        ["launch_rows", "bfloat16", "[rows,512]", "out"],
        ["live_rows_ptr", "int32", "[1]", "in"],
    ]

    attn_mini = docs["inkling2_mini_global_decode_i8_i4m_m128"]
    assert attn_mini["geometry"]["kv_bms_page_version"] == 1
    assert attn_mini["geometry"]["page_stride_bytes"] == 106_560
    assert attn_mini["geometry"]["max_rows"] == 128
    assert attn_mini["abi"]["pointers"][1] == ["kv_cache", "uint8", "[pages,106560]", "in"]

    # SealGeometry match (shared/bms_kernels.rs).
    seal_s = docs["inkling2_bms_seal_kv_i4m"]
    assert seal_s["geometry"]["kv_cache"] == "i4m"
    assert seal_s["geometry"]["kv_bms_page_version"] == 1
    assert seal_s["geometry"]["page_rows"] == 64
    assert seal_s["geometry"]["record_bytes"] == 1104
    assert seal_s["geometry"]["header_bytes"] == 1056
    assert seal_s["geometry"]["page_stride_bytes"] == 74_880
    assert seal_s["geometry"]["staging_row_bytes"] == 4096
    assert seal_s["abi"]["scalars"] == [
        ["staging_slot_stride", "int64"],
        ["num_pages", "int64"],
        ["count", "int32"],
    ]

    seal_lr = docs["inkling2_bms_seal_from_kv_i8_i4m_tp2"]
    assert seal_lr["geometry"]["kv_cache"] == "i8:i4m"
    assert seal_lr["geometry"]["page_stride_bytes"] == 53_312
    assert seal_lr["geometry"]["staging_row_bytes"] == 1024
    assert seal_lr["abi"]["scalars"] == [["num_pages", "int64"], ["count", "int32"]]

    for name, rec in docs.items():
        assert rec["header"]["argument_count"] == len(rec["abi"]["pointers"]) + len(rec["abi"]["scalars"]) + 1
        assert "_None(" not in (tmp_path / f"{name}.h").read_text(encoding="utf-8")
        assert len(rec["resources"]) > 0, f"{name}: no kernels reported by cuobjdump"
        for r in rec["resources"]:
            assert r.get("stack", 0) == 0, f"sm_{arch} {name} ({r['function']}) STACK={r.get('stack')}"
            assert r.get("local", 0) == 0, f"sm_{arch} {name} ({r['function']}) LOCAL={r.get('local')}"


# ---------------------------------------------------------------------------
# 2. GPU End-to-End: Small TP1, Small TP2, Mini (Decode + M128 Prefill + Direct Prefill)
#    Torch Oracle (Relative Bias + Per-Row Sink) & Exact G3 Bitwise K1 Open Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["small", "small_tp2", "mini"])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_inkling2_bms_e2e_oracle_and_g3_k1_open_parity(family: str, kv_format: str) -> None:
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, seal_gqa_bms_page_torch
    from b12x.integration.cuteafd.inkling2_attention import (
        compile_inkling2_attention_aot,
        compile_inkling2_bms_seal_aot,
        page_stride_bytes,
        prefill_tokens,
        record_bytes,
    )
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    torch.backends.cuda.matmul.allow_tf32 = False
    g = _inkling_geometries()[family]
    device = torch.device("cuda")
    k1_fmt = "i4" if kv_format == "i4m" else "i8:i4"
    rec_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
    k1_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, k1_fmt)
    channels = integer_bms_channels(rec_layout)
    stride = page_stride_bytes(g, "global", kv_format)
    k1_rec_bytes = record_bytes(g, k1_fmt)

    # Two sequences in one batch:
    #   seq 0: 71 tokens (1 full page + 7 open tokens -> short, 1 split in decode)
    #   seq 1: 1125 tokens (17 full pages + 37 open tokens -> exceeds rel_extent=1024 AND
    #          exceeds split_chunk=512 so BOTH Phase 1 + Phase 2 in M128 prefill AND
    #          multi-split InklingSplitMerge in decode are exercised!)
    lengths = [71, 1125]
    pages_per_seq = [(L + 63) // 64 for L in lengths]  # [2, 18]
    total_pages_used = sum(pages_per_seq)  # 20
    num_pages = total_pages_used + 3  # 23 pages total, leave 3 guard pages poisoned
    table_stride = max(pages_per_seq)

    torch.manual_seed(41501 + hash((family, kv_format)) % 1000)
    perm = torch.randperm(num_pages, device=device, dtype=torch.int32)
    page_table = torch.full((2, table_stride), -1, device=device, dtype=torch.int32)
    seq_pages = [perm[:pages_per_seq[0]], perm[pages_per_seq[0]:total_pages_used]]
    for s_idx, sp in enumerate(seq_pages):
        page_table[s_idx, :len(sp)] = sp

    k_seqs = [
        _make_biased((L, g.kv_heads, g.head_dim), device=device, seed=100 + s_idx * 17)
        for s_idx, L in enumerate(lengths)
    ]
    v_seqs = [
        _make_biased((L, g.kv_heads, g.head_dim), device=device, seed=200 + s_idx * 19)
        for s_idx, L in enumerate(lengths)
    ]

    # Exercise F32 writer input on Small TP1/TP2 (matching CuteAFD Small Precision::F32) and BF16 on Mini.
    writer_dtype = torch.float32 if family.startswith("small") else torch.bfloat16
    k_inputs = []
    v_inputs = []
    for ks, vs in zip(k_seqs, v_seqs):
        if writer_dtype == torch.float32:
            # Perturb slightly below half a BF16 ulp so F32->BF16 rounding is genuinely exercised.
            kf = ks.float() + ks.float().abs() * 0.0005
            vf = vs.float() - vs.float().abs() * 0.0004
            k_inputs.append(kf.contiguous())
            v_inputs.append(vf.contiguous())
        else:
            k_inputs.append(ks)
            v_inputs.append(vs)

    # Exact post-rounding BF16 values that both K1 open pack and BMS staging/sealer must match.
    k_bf16 = [t.to(torch.bfloat16).contiguous() for t in k_inputs]
    v_bf16 = [t.to(torch.bfloat16).contiguous() for t in v_inputs]

    pack_bms = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=writer_dtype, max_rows=4096, kv_format=kv_format
    )
    pack_k1 = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=writer_dtype, max_rows=4096, kv_format=k1_fmt
    )
    seal_stage = compile_inkling2_bms_seal_aot(g, kv_format=kv_format)

    # Poison pools with 0xFF to prove zero_bms_page_headers clears headers on row 0.
    bms_pool = torch.full((num_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    k1_pool = torch.full((num_pages * 64, k1_rec_bytes), 0xFF, dtype=torch.uint8, device=device)
    staging = torch.full((2, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    stage_slot_stride = 64 * channels
    dummy_lr = torch.full((64, channels), 0x3C00, dtype=torch.uint16, device=device).view(torch.bfloat16)
    dummy_lr_orig = dummy_lr.clone()

    # Step A: Open-page write page-by-page (respecting I1) and verify exact G3 K1 open parity!
    for s_idx, L in enumerate(lengths):
        sp = seq_pages[s_idx]
        for p_idx in range(len(sp)):
            t0 = p_idx * 64
            t1 = min(L, t0 + 64)
            n = t1 - t0
            pid = int(sp[p_idx].item())
            slots = pid * 64 + torch.arange(n, device=device, dtype=torch.int64)
            st_slots = torch.full((n,), s_idx, device=device, dtype=torch.int32)
            pack_bms.launch(
                k_inputs[s_idx][t0:t1],
                v_inputs[s_idx][t0:t1],
                slots,
                bms_pool,
                staging,
                st_slots,
                dummy_lr,
                scalars=(n, stage_slot_stride, 0),
            )
            pack_k1.launch(k_inputs[s_idx][t0:t1], v_inputs[s_idx][t0:t1], slots, k1_pool, scalars=(n,))
            # Verify row-0 header zeroing and open record byte parity.
            torch.cuda.synchronize()
            hdr_off = 64 * rec_layout.record_bytes
            assert (bms_pool[pid, hdr_off:] == 0).all(), f"headers not zeroed on open page {pid}"
            want_open = pack_gqa_record_torch(k_bf16[s_idx][t0:t1], v_bf16[s_idx][t0:t1], k1_layout)
            assert torch.equal(bms_pool[pid, : n * k1_rec_bytes].view(n, k1_rec_bytes), want_open)
            # Verify staged BF16 rows match post-norm BF16 (not raw F32) bit-for-bit.
            expected_stage = (
                torch.cat(
                    [k_bf16[s_idx][t0:t1].reshape(n, -1), v_bf16[s_idx][t0:t1].reshape(n, -1)],
                    dim=-1,
                )
                if kv_format == "i4m"
                else v_bf16[s_idx][t0:t1].reshape(n, -1)
            )
            assert torch.equal(
                staging[s_idx, :n].view(torch.uint16), expected_stage.view(torch.uint16)
            )
    assert torch.equal(dummy_lr.view(torch.uint16), dummy_lr_orig.view(torch.uint16))

    # Build queries covering both sequences (end of seq 0 + tail of seq 1 spanning > 1024 distance).
    q_specs = [
        (0, lengths[0] - 5, 5),      # 5 rows from seq 0
        (1, lengths[1] - 45, 45),    # 45 rows from seq 1 (multi-tile M128 + multi-split decode!)
    ]
    q_rows = sum(cnt for _, _, cnt in q_specs)
    gen_q = torch.Generator(device=device).manual_seed(41599)
    q = torch.randn((q_rows, g.heads, g.head_dim), generator=gen_q, device=device, dtype=torch.float32).bfloat16()
    rel = (torch.randn((q_rows, g.heads, g.extent("global")), generator=gen_q, device=device) * 2.0).bfloat16()
    sinks = (torch.randn((q_rows, g.heads), generator=gen_q, device=device) * 1.5 + 4.0).float()

    pos_list, idx_list, first_list, tile_dec, tile_pre = [], [], [], [], []
    r0 = 0
    ptok = prefill_tokens(g)
    for s_idx, p_start, cnt in q_specs:
        pos_list.extend(range(p_start, p_start + cnt))
        idx_list.extend([s_idx] * cnt)
        first_list.extend([r0] * cnt)
        tile_dec.extend(range(r0, r0 + cnt))
        tile_pre.extend(range(r0, r0 + cnt, ptok))
        r0 += cnt
    positions = torch.tensor(pos_list, dtype=torch.int64, device=device)
    table_indices = torch.tensor(idx_list, dtype=torch.int32, device=device)
    seq_first = torch.tensor(first_list, dtype=torch.int32, device=device)
    tiles_dec_t = torch.tensor(tile_dec, dtype=torch.int32, device=device)
    tiles_pre_t = torch.tensor(tile_pre, dtype=torch.int32, device=device)

    dec_bms = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format=kv_format)
    dec_k1 = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format=k1_fmt)
    pre_bms = compile_inkling2_attention_aot(g, kind="global", route="prefill", max_rows=4096, kv_format=kv_format)
    pre_k1 = compile_inkling2_attention_aot(g, kind="global", route="prefill", max_rows=4096, kv_format=k1_fmt)

    scratch_dec = torch.empty(dec_bms.scratch_bytes(q_rows)["scratch"], dtype=torch.uint8, device=device)
    scratch_pre = torch.empty(pre_bms.scratch_bytes(q_rows)["scratch"], dtype=torch.uint8, device=device)

    # G3 bitwise open-page parity (all pages open: mean_scale == 0 -> bitwise identical to K1!).
    out_dec_bms = torch.empty_like(q)
    out_dec_k1 = torch.empty_like(q)
    dec_bms.launch(
        q, bms_pool, positions, page_table, table_indices, seq_first, tiles_dec_t,
        rel, sinks, out_dec_bms, scratch_dec,
        scalars=_attn_scalars(dec_bms, q_rows, table_stride, len(tile_dec)),
    )
    dec_k1.launch(
        q, k1_pool, positions, page_table, table_indices, seq_first, tiles_dec_t,
        rel, sinks, out_dec_k1, scratch_dec,
        scalars=_attn_scalars(dec_k1, q_rows, table_stride, len(tile_dec)),
    )
    out_pre_bms = torch.empty_like(q)
    out_pre_k1 = torch.empty_like(q)
    pre_bms.launch(
        q, bms_pool, positions, page_table, table_indices, seq_first, tiles_pre_t,
        rel, sinks, out_pre_bms, scratch_pre,
        scalars=_attn_scalars(pre_bms, q_rows, table_stride, len(tile_pre)),
    )
    pre_k1.launch(
        q, k1_pool, positions, page_table, table_indices, seq_first, tiles_pre_t,
        rel, sinks, out_pre_k1, scratch_pre,
        scalars=_attn_scalars(pre_k1, q_rows, table_stride, len(tile_pre)),
    )
    torch.cuda.synchronize()
    assert torch.equal(out_dec_bms.view(torch.uint16), out_dec_k1.view(torch.uint16)), (
        f"G3 open decode parity failed for {family} {kv_format}"
    )
    assert torch.equal(out_pre_bms.view(torch.uint16), out_pre_k1.view(torch.uint16)), (
        f"G3 open M128 prefill parity failed for {family} {kv_format}"
    )

    # Step B: Seal EVERY complete 64-token page via compile_inkling2_bms_seal_aot (leave tail open!).
    for s_idx, L in enumerate(lengths):
        sp = seq_pages[s_idx]
        n_full = L // 64
        for p_idx in range(n_full):
            t0 = p_idx * 64
            t1 = t0 + 64
            pid = int(sp[p_idx].item())
            slots = pid * 64 + torch.arange(64, device=device, dtype=torch.int64)
            st_slots = torch.full((64,), s_idx, device=device, dtype=torch.int32)
            pack_bms.launch(
                k_inputs[s_idx][t0:t1],
                v_inputs[s_idx][t0:t1],
                slots,
                bms_pool,
                staging,
                st_slots,
                dummy_lr,
                scalars=(64, stage_slot_stride, 0),
            )
            seal_stage.launch(
                staging,
                bms_pool,
                torch.tensor([s_idx], dtype=torch.int32, device=device),
                torch.tensor([pid], dtype=torch.int32, device=device),
                scalars=(stage_slot_stride, num_pages, 1),
            )
            torch.cuda.synchronize()
            expected_sealed = seal_gqa_bms_page_torch(
                k_bf16[s_idx][t0:t1], v_bf16[s_idx][t0:t1], rec_layout, page_rows=64
            )
            assert torch.equal(bms_pool[pid], expected_sealed), (
                f"sealed page byte mismatch {family} {kv_format} seq={s_idx} p={p_idx}"
            )

    # Verify sealed + open mixed cache against independent Torch oracle (with rel bias & sinks!).
    oracle = _torch_inkling_bms_attention_oracle(
        q, bms_pool, page_table, table_indices, positions, rel, sinks,
        kv_heads=g.kv_heads, head_dim=g.head_dim, extent=g.extent("global"),
        kv_format=kv_format, softmax_scale=g.softmax_scale,
    )
    out_dec_sealed = torch.empty_like(q)
    dec_bms.launch(
        q, bms_pool, positions, page_table, table_indices, seq_first, tiles_dec_t,
        rel, sinks, out_dec_sealed, scratch_dec,
        scalars=_attn_scalars(dec_bms, q_rows, table_stride, len(tile_dec)),
    )
    out_pre_sealed = torch.empty_like(q)
    pre_bms.launch(
        q, bms_pool, positions, page_table, table_indices, seq_first, tiles_pre_t,
        rel, sinks, out_pre_sealed, scratch_pre,
        scalars=_attn_scalars(pre_bms, q_rows, table_stride, len(tile_pre)),
    )
    torch.cuda.synchronize()
    _assert_close_to_oracle(out_dec_sealed, oracle, label=f"{family}/{kv_format}/decode_sealed")
    _assert_close_to_oracle(out_pre_sealed, oracle, label=f"{family}/{kv_format}/m128_prefill_sealed")
    # Sealed pages have non-zero block means, so sealed output must differ from unsealed K1 output.
    assert not torch.equal(out_dec_sealed.view(torch.uint16), out_dec_k1.view(torch.uint16))
    assert not torch.equal(out_pre_sealed.view(torch.uint16), out_pre_k1.view(torch.uint16))
    # Guard pages remain poisoned.
    for guard_pid in perm[total_pages_used:].tolist():
        assert (bms_pool[guard_pid] == 0xFF).all()


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_inkling2_gqa_direct_prefill_bms_oracle_and_open_parity(kv_format: str) -> None:
    """Also verify InklingGqaAttention's 2-stage pipe_kv=True prefill path directly on BMS pages."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, seal_gqa_bms_page_torch
    from b12x.integration.cuteafd import INKLING2_MINI, Operand, Scalar
    from b12x.integration.cuteafd._common import compile_program
    from b12x.integration.cuteafd._inkling2_kernels import InklingGqaAttention
    from b12x.integration.cuteafd.inkling2_attention import page_stride_bytes, prefill_tokens, record_bytes

    torch.backends.cuda.matmul.allow_tf32 = False
    g = INKLING2_MINI
    device = torch.device("cuda")
    k1_fmt = "i4" if kv_format == "i4m" else "i8:i4"
    rec_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
    k1_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, k1_fmt)
    stride = page_stride_bytes(g, "global", kv_format)
    k1_rec = record_bytes(g, k1_fmt)

    length = 149  # 2 sealed pages + 21 open tokens
    n_pages = 3
    k = _make_biased((length, g.kv_heads, g.head_dim), device=device, seed=41521)
    v = _make_biased((length, g.kv_heads, g.head_dim), device=device, seed=41522)
    q = _make_biased((length, g.heads, g.head_dim), device=device, seed=41523)
    gen = torch.Generator(device=device).manual_seed(41524)
    rel = (torch.randn((length, g.heads, g.extent("global")), generator=gen, device=device) * 2.0).bfloat16()
    sinks = (torch.randn((length, g.heads), generator=gen, device=device) * 1.5 + 3.0).float()

    bms_open = torch.zeros((n_pages, stride), dtype=torch.uint8, device=device)
    k1_open = torch.zeros((n_pages * 64, k1_rec), dtype=torch.uint8, device=device)
    for p in range(n_pages):
        t0, t1 = p * 64, min(length, (p + 1) * 64)
        packed = pack_gqa_record_torch(k[t0:t1], v[t0:t1], k1_layout)
        bms_open[p, : (t1 - t0) * k1_rec] = packed.reshape(-1)
        k1_open[t0:t1] = packed

    bms_sealed = bms_open.clone()
    for p in range(length // 64):
        bms_sealed[p] = seal_gqa_bms_page_torch(k[p * 64 : (p + 1) * 64], v[p * 64 : (p + 1) * 64], rec_layout)

    def _compile_direct_pre(fmt_name: str, cache_shape: str):
        kern = InklingGqaAttention(
            heads=g.heads, kv_heads=g.kv_heads, tokens=prefill_tokens(g), window=0, paged=True,
            extent=g.extent("global"), softmax_scale=g.softmax_scale, direct=True,
            page_rows=64, ring_rows=g.ring_rows, kv_format=fmt_name,
        )
        return compile_program(
            kern,
            name=f"test_inkling_gqa_pre_{fmt_name.replace(':', '_')}",
            operands=(
                Operand("q", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]"),
                Operand("cache", torch.uint8, cache_shape),
                Operand("kv_step", torch.uint8, cache_shape),
                Operand("positions", torch.int64, "[rows]", align=8),
                Operand("page_table", torch.int32, "[1,table_stride]", align=4),
                Operand("table_indices", torch.int32, "[rows]", align=4),
                Operand("tile_rows", torch.int32, "[tiles]", align=4),
                Operand("ring_slots", torch.int32, "[rows]", align=4),
                Operand("seq_first", torch.int32, "[rows]", align=4),
                Operand("rel", torch.bfloat16, f"[rows,{g.heads},{g.extent('global')}]", align=16),
                Operand("sinks", torch.float32, f"[rows,{g.heads}]", align=4),
                Operand("out", torch.bfloat16, f"[rows,{g.heads},{g.head_dim}]", "out"),
                Operand("partial_out", torch.float32, "[1]", "scratch"),
                Operand("partial_lse", torch.float32, "[1]", "scratch"),
            ),
            scalars=(Scalar("rows"), Scalar("table_stride"), Scalar("tiles"), Scalar("splits")),
            key=("test_inkling_gqa_pre", fmt_name, kern.key()),
        )

    prog_bms = _compile_direct_pre(kv_format, f"[pages,{stride}]")
    prog_k1 = _compile_direct_pre(k1_fmt, f"[pages*64,{k1_rec}]")

    positions = torch.arange(length, dtype=torch.int64, device=device)
    page_table = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
    zeros = torch.zeros(length, dtype=torch.int32, device=device)
    tiles = torch.arange(0, length, prefill_tokens(g), dtype=torch.int32, device=device)
    dummy_f32 = torch.zeros(1, dtype=torch.float32, device=device)

    out_open_bms = torch.empty_like(q)
    out_open_k1 = torch.empty_like(q)
    out_sealed_bms = torch.empty_like(q)
    prog_bms.launch(
        q, bms_open, bms_open, positions, page_table, zeros, tiles, zeros, zeros,
        rel, sinks, out_open_bms, dummy_f32, dummy_f32, scalars=(length, n_pages, len(tiles), 1),
    )
    prog_k1.launch(
        q, k1_open, k1_open, positions, page_table, zeros, tiles, zeros, zeros,
        rel, sinks, out_open_k1, dummy_f32, dummy_f32, scalars=(length, n_pages, len(tiles), 1),
    )
    prog_bms.launch(
        q, bms_sealed, bms_sealed, positions, page_table, zeros, tiles, zeros, zeros,
        rel, sinks, out_sealed_bms, dummy_f32, dummy_f32, scalars=(length, n_pages, len(tiles), 1),
    )
    torch.cuda.synchronize()
    assert torch.equal(out_open_bms.view(torch.uint16), out_open_k1.view(torch.uint16))
    oracle = _torch_inkling_bms_attention_oracle(
        q, bms_sealed, page_table, zeros, positions, rel, sinks,
        kv_heads=g.kv_heads, head_dim=g.head_dim, extent=g.extent("global"),
        kv_format=kv_format, softmax_scale=g.softmax_scale,
    )
    _assert_close_to_oracle(out_sealed_bms, oracle, label=f"direct_gqa_prefill/{kv_format}")


# ---------------------------------------------------------------------------
# 3. Review #1152 I2 Option (a) Mixed Prefill + Decode (1 Persistent Staging Slot)
#    + OOB page_id >= num_pages Guard + live_rows_ptr Masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_inkling2_bms_option_a_mixed_prefill_decode_and_oob_guard(kv_format: str) -> None:
    """End-to-end Option (a) using strictly 1 persistent staging slot:
      1. Leading partial resume: 19 rows already in page 0 (staging slot 0) + 45 new rows
         completing page 0 -> sealed from persistent staging.
      2. Complete interior prefill pages (pages 1 & 2, 128 rows) pass staging_slots = -1
         (never touching persistent staging!) and launch_rows_stride = C -> sealed from
         launch_rows via compile_inkling2_bms_seal_from_launch_rows_aot (also testing OOB
         page_id == num_pages & page_id == -1 skip!).
      3. Trailing partial open page (page 3, 27 rows) written to persistent staging slot 0.
      4. Decode step (launch_rows_stride = 0, poisoned launch_rows untouched!) completes page 3
         via 37 decode rows and seals from persistent staging, plus live_rows_ptr truncation check.
    """
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.attention._shared.kv_int_quant import seal_gqa_bms_page_torch
    from b12x.integration.cuteafd import INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import (
        compile_inkling2_attention_aot,
        compile_inkling2_bms_seal_aot,
        compile_inkling2_bms_seal_from_launch_rows_aot,
        page_stride_bytes,
    )
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    torch.backends.cuda.matmul.allow_tf32 = False
    g = INKLING2_SMALL
    device = torch.device("cuda")
    rec_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
    channels = integer_bms_channels(rec_layout)
    stride = page_stride_bytes(g, "global", kv_format)

    num_pages = 5  # pages 0..3 used, page 4 is untouched sentinel; page_id == num_pages tests OOB guard!
    total = 256  # 4 full pages
    k_all = _make_biased((total, g.kv_heads, g.head_dim), device=device, seed=41531)
    v_all = _make_biased((total, g.kv_heads, g.head_dim), device=device, seed=41532)
    phys_pages = [3, 1, 0, 2]  # non-monotonic physical pages

    pack = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=torch.bfloat16, max_rows=256, kv_format=kv_format
    )
    pack_live = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=torch.bfloat16, max_rows=64, kv_format=kv_format,
        live_rows=True,
    )
    seal_stage = compile_inkling2_bms_seal_aot(g, kv_format=kv_format)
    seal_lr = compile_inkling2_bms_seal_from_launch_rows_aot(g, kv_format=kv_format)

    # Strictly 1 persistent staging slot!
    pool = torch.full((num_pages + 1, stride), 0xEE, dtype=torch.uint8, device=device)
    staging = torch.full((1, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    stage_slot_stride = 64 * channels

    # Phase 1: Prior turn wrote 19 rows into page 0 (staging slot 0).
    slots_0a = phys_pages[0] * 64 + torch.arange(19, dtype=torch.int64, device=device)
    poison_lr = torch.full((64, channels), 0x5A5A, dtype=torch.uint16, device=device).view(torch.bfloat16)
    poison_lr_orig = poison_lr.clone()
    pack.launch(
        k_all[:19], v_all[:19], slots_0a, pool, staging,
        torch.zeros(19, dtype=torch.int32, device=device), poison_lr,
        scalars=(19, stage_slot_stride, 0),
    )
    torch.cuda.synchronize()
    assert torch.equal(poison_lr.view(torch.uint16), poison_lr_orig.view(torch.uint16))

    # Phase 2: Resume chunk 1 completes leading partial page 0 (45 rows -> staging slot 0 -> seal from staging).
    slots_0b = phys_pages[0] * 64 + torch.arange(19, 64, dtype=torch.int64, device=device)
    pack.launch(
        k_all[19:64], v_all[19:64], slots_0b, pool, staging,
        torch.zeros(45, dtype=torch.int32, device=device), poison_lr,
        scalars=(45, stage_slot_stride, 0),
    )
    # Include OOB page_id=num_pages and -1 in seal_stage to verify bounds guard (pool[num_pages] stays 0xEE!).
    seal_stage.launch(
        staging, pool,
        torch.tensor([0, 0, -1, 0], dtype=torch.int32, device=device),
        torch.tensor([phys_pages[0], num_pages, phys_pages[1], -1], dtype=torch.int32, device=device),
        scalars=(stage_slot_stride, num_pages, 4),
    )
    torch.cuda.synchronize()
    assert torch.equal(pool[phys_pages[0]], seal_gqa_bms_page_torch(k_all[:64], v_all[:64], rec_layout))
    assert (pool[num_pages] == 0xEE).all(), "OOB page_id == num_pages wrote past pool!"

    # Phase 3: Mixed prefill launch of 155 rows (pages 1 & 2 complete interior + 27 rows trailing page 3):
    #   - rows 0..127 (pages 1 & 2): staging_slots = -1 (NEVER overwrite slot 0!), launch_rows_stride = C
    #   - rows 128..154 (page 3 tail): staging_slots = 0, launch_rows_stride = C
    prefill_n = 155
    launch_rows = torch.empty((prefill_n, channels), dtype=torch.bfloat16, device=device)
    slots_pre = torch.cat([
        phys_pages[1] * 64 + torch.arange(64, dtype=torch.int64, device=device),
        phys_pages[2] * 64 + torch.arange(64, dtype=torch.int64, device=device),
        phys_pages[3] * 64 + torch.arange(27, dtype=torch.int64, device=device),
    ])
    stage_slots_pre = torch.cat([
        torch.full((128,), -1, dtype=torch.int32, device=device),
        torch.zeros(27, dtype=torch.int32, device=device),
    ])
    # Poison upper staging rows [27..64) so we prove interior pages (-1) never touched them!
    staging[0, 27:].view(torch.uint16).fill_(0x7E01)
    pack.launch(
        k_all[64 : 64 + prefill_n], v_all[64 : 64 + prefill_n], slots_pre, pool,
        staging, stage_slots_pre, launch_rows,
        scalars=(prefill_n, stage_slot_stride, channels),
    )
    # Seal interior pages 1 & 2 directly from launch_rows (+ OOB page_id=num_pages & -1 guards!).
    seal_lr.launch(
        launch_rows, pool,
        torch.tensor([0, 64, 0, -1], dtype=torch.int32, device=device),
        torch.tensor([phys_pages[1], phys_pages[2], num_pages, phys_pages[3]], dtype=torch.int32, device=device),
        scalars=(num_pages, 4),
    )
    torch.cuda.synchronize()
    assert (staging[0, 27:].view(torch.uint16) == 0x7E01).all(), "staging_slots=-1 touched persistent staging!"
    assert torch.equal(pool[phys_pages[1]], seal_gqa_bms_page_torch(k_all[64:128], v_all[64:128], rec_layout))
    assert torch.equal(pool[phys_pages[2]], seal_gqa_bms_page_torch(k_all[128:192], v_all[128:192], rec_layout))
    assert (pool[num_pages] == 0xEE).all(), "seal_from_launch_rows OOB page_id wrote past pool!"
    assert (pool[4] == 0xEE).all(), "untouched sentinel page 4 was modified!"

    # Phase 4: Decode finishes page 3 (37 rows) using live_rows_ptr (padded to 48 rows, live=37) with
    # launch_rows_stride = 0 (poisoned launch_rows untouched!), then seals page 3 from persistent staging.
    k_pad = torch.cat([k_all[219:256], torch.full((11, g.kv_heads, g.head_dim), float("nan"), dtype=torch.bfloat16, device=device)])
    v_pad = torch.cat([v_all[219:256], torch.full((11, g.kv_heads, g.head_dim), float("nan"), dtype=torch.bfloat16, device=device)])
    slots_dec = torch.cat([
        phys_pages[3] * 64 + torch.arange(27, 64, dtype=torch.int64, device=device),
        torch.full((11,), 4 * 64, dtype=torch.int64, device=device),  # would corrupt page 4 if live_rows ignored!
    ])
    st_slots_dec = torch.zeros(48, dtype=torch.int32, device=device)
    live_rows_t = torch.tensor([37], dtype=torch.int32, device=device)
    pack_live.launch(
        k_pad, v_pad, slots_dec, pool, staging, st_slots_dec, poison_lr, live_rows_t,
        scalars=(48, stage_slot_stride, 0),
    )
    seal_stage.launch(
        staging, pool,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([phys_pages[3]], dtype=torch.int32, device=device),
        scalars=(stage_slot_stride, num_pages, 1),
    )
    torch.cuda.synchronize()
    assert torch.equal(pool[phys_pages[3]], seal_gqa_bms_page_torch(k_all[192:256], v_all[192:256], rec_layout))
    assert (pool[4] == 0xEE).all(), "live_rows_ptr failed to mask padded trailing rows!"
    assert torch.equal(poison_lr.view(torch.uint16), poison_lr_orig.view(torch.uint16))

    # Attend at pos=255 over all 4 sealed pages and verify against Torch oracle.
    dec = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format=kv_format)
    q = _make_biased((1, g.heads, g.head_dim), device=device, seed=41539)
    rel = _make_biased((1, g.heads, g.extent("global")), device=device, seed=41540)
    sinks = torch.full((1, g.heads), 3.25, dtype=torch.float32, device=device)
    pt = torch.tensor([phys_pages], dtype=torch.int32, device=device)
    pos = torch.tensor([255], dtype=torch.int64, device=device)
    z = torch.zeros(1, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    scratch = torch.empty(dec.scratch_bytes(1)["scratch"], dtype=torch.uint8, device=device)
    dec.launch(q, pool[:num_pages], pos, pt, z, z, z, rel, sinks, out, scratch, scalars=_attn_scalars(dec, 1, 4, 1))
    torch.cuda.synchronize()
    oracle = _torch_inkling_bms_attention_oracle(
        q, pool[:num_pages], pt, z, pos, rel, sinks,
        kv_heads=g.kv_heads, head_dim=g.head_dim, extent=g.extent("global"),
        kv_format=kv_format, softmax_scale=g.softmax_scale,
    )
    _assert_close_to_oracle(out, oracle, label=f"option_a_e2e/{kv_format}")


# ---------------------------------------------------------------------------
# 4. Review #1152 I1 Page-Crossing Negative Clobber vs Positive Split+Seal Proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_inkling2_bms_i1_page_crossing_negative_and_positive(kv_format: str) -> None:
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.attention._shared.kv_int_quant import seal_gqa_bms_page_torch
    from b12x.integration.cuteafd import INKLING2_MINI
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_bms_seal_aot, page_stride_bytes
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    g = INKLING2_MINI
    device = torch.device("cuda")
    rec_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
    channels = integer_bms_channels(rec_layout)
    stride = page_stride_bytes(g, "global", kv_format)
    stage_slot_stride = 64 * channels

    k = _make_biased((72, g.kv_heads, g.head_dim), device=device, seed=41551)
    v = _make_biased((72, g.kv_heads, g.head_dim), device=device, seed=41552)
    pack = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=torch.bfloat16, max_rows=128, kv_format=kv_format
    )
    seal = compile_inkling2_bms_seal_aot(g, kv_format=kv_format)
    dummy_lr = torch.empty((1, channels), dtype=torch.bfloat16, device=device)
    want_page0 = seal_gqa_bms_page_torch(k[:64], v[:64], rec_layout)

    # Negative proof: unsplit launch crossing 64-token boundary (rows 0..71 all on staging_slot=0)
    # aliases rows 64..71 onto in_page 0..7 in staging[0], clobbering page 0 before seal!
    pool_bad = torch.zeros((2, stride), dtype=torch.uint8, device=device)
    stage_bad = torch.zeros((1, 64, channels), dtype=torch.bfloat16, device=device)
    pack.launch(
        k, v, torch.arange(72, dtype=torch.int64, device=device), pool_bad,
        stage_bad, torch.zeros(72, dtype=torch.int32, device=device), dummy_lr,
        scalars=(72, stage_slot_stride, 0),
    )
    seal.launch(
        stage_bad, pool_bad,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        scalars=(stage_slot_stride, 2, 1),
    )
    torch.cuda.synchronize()
    assert not torch.equal(pool_bad[0], want_page0), "Negative I1 proof failed: unsplit cross-page did not clobber!"

    # Positive proof: split at page boundary, seal page 0, then write page 1 rows 64..71.
    pool_ok = torch.zeros((2, stride), dtype=torch.uint8, device=device)
    stage_ok = torch.zeros((1, 64, channels), dtype=torch.bfloat16, device=device)
    pack.launch(
        k[:64], v[:64], torch.arange(64, dtype=torch.int64, device=device), pool_ok,
        stage_ok, torch.zeros(64, dtype=torch.int32, device=device), dummy_lr,
        scalars=(64, stage_slot_stride, 0),
    )
    seal.launch(
        stage_ok, pool_ok,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        scalars=(stage_slot_stride, 2, 1),
    )
    pack.launch(
        k[64:72], v[64:72], torch.arange(64, 72, dtype=torch.int64, device=device), pool_ok,
        stage_ok, torch.zeros(8, dtype=torch.int32, device=device), dummy_lr,
        scalars=(8, stage_slot_stride, 0),
    )
    torch.cuda.synchronize()
    assert torch.equal(pool_ok[0], want_page0), "Positive I1 split+seal proof failed!"


# ---------------------------------------------------------------------------
# 5. Big-PID > 4 GiB Int64 Pool-Tail Addressing (Writer, Sealers, Decode & M128 Prefill)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_inkling2_bms_big_pid_int64_over_4gib(kv_format: str) -> None:
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.attention._shared.kv_int_quant import seal_gqa_bms_page_torch
    from b12x.integration.cuteafd import INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import (
        compile_inkling2_attention_aot,
        compile_inkling2_bms_seal_aot,
        compile_inkling2_bms_seal_from_launch_rows_aot,
        page_stride_bytes,
        prefill_tokens,
    )
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    torch.backends.cuda.matmul.allow_tf32 = False
    g = INKLING2_SMALL
    device = torch.device("cuda")
    rec_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
    channels = integer_bms_channels(rec_layout)
    stride = page_stride_bytes(g, "global", kv_format)

    # Park live pages strictly past 4 GiB (2^32 bytes) to catch any Int32 offset truncation!
    big_pid0 = (1 << 32) // stride + 3
    big_pid1 = big_pid0 + 1
    big_pid2 = big_pid0 + 2
    num_pages = big_pid2 + 1
    assert big_pid0 * stride > (1 << 32)

    pool = torch.empty((num_pages, stride), dtype=torch.uint8, device=device)
    pool[0].fill_(0x5A)
    pool[big_pid0:].fill_(0xFF)

    length = 145  # page 0 sealed via staging, page 1 sealed via launch_rows, page 2 open (17 tokens)
    k = _make_biased((length, g.kv_heads, g.head_dim), device=device, seed=41561)
    v = _make_biased((length, g.kv_heads, g.head_dim), device=device, seed=41562)
    q = _make_biased((length, g.heads, g.head_dim), device=device, seed=41563)
    gen = torch.Generator(device=device).manual_seed(41564)
    rel = (torch.randn((length, g.heads, g.extent("global")), generator=gen, device=device) * 1.5).bfloat16()
    sinks = (torch.randn((length, g.heads), generator=gen, device=device) + 3.0).float()

    pack = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=torch.bfloat16, max_rows=256, kv_format=kv_format
    )
    seal_stage = compile_inkling2_bms_seal_aot(g, kv_format=kv_format)
    seal_lr = compile_inkling2_bms_seal_from_launch_rows_aot(g, kv_format=kv_format)

    staging = torch.empty((1, 64, channels), dtype=torch.bfloat16, device=device)
    launch_rows = torch.empty((64, channels), dtype=torch.bfloat16, device=device)
    stage_slot_stride = 64 * channels

    # Page 0 -> staging -> seal_stage at big_pid0.
    pack.launch(
        k[:64], v[:64], big_pid0 * 64 + torch.arange(64, dtype=torch.int64, device=device), pool,
        staging, torch.zeros(64, dtype=torch.int32, device=device), launch_rows,
        scalars=(64, stage_slot_stride, 0),
    )
    seal_stage.launch(
        staging, pool,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([big_pid0], dtype=torch.int32, device=device),
        scalars=(stage_slot_stride, num_pages, 1),
    )
    # Page 1 -> launch_rows (staging_slots=-1) -> seal_lr at big_pid1.
    pack.launch(
        k[64:128], v[64:128], big_pid1 * 64 + torch.arange(64, dtype=torch.int64, device=device), pool,
        staging, torch.full((64,), -1, dtype=torch.int32, device=device), launch_rows,
        scalars=(64, stage_slot_stride, channels),
    )
    seal_lr.launch(
        launch_rows, pool,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([big_pid1], dtype=torch.int32, device=device),
        scalars=(num_pages, 1),
    )
    # Page 2 -> open page at big_pid2 (headers must be zeroed from 0xFF!).
    pack.launch(
        k[128:], v[128:], big_pid2 * 64 + torch.arange(length - 128, dtype=torch.int64, device=device), pool,
        staging, torch.zeros(length - 128, dtype=torch.int32, device=device), launch_rows,
        scalars=(length - 128, stage_slot_stride, 0),
    )
    torch.cuda.synchronize()
    assert (pool[0] == 0x5A).all(), "Int32 wrap corrupted page 0!"
    assert torch.equal(pool[big_pid0], seal_gqa_bms_page_torch(k[:64], v[:64], rec_layout))
    assert torch.equal(pool[big_pid1], seal_gqa_bms_page_torch(k[64:128], v[64:128], rec_layout))
    assert (pool[big_pid2, 64 * rec_layout.record_bytes :] == 0).all()

    # Run BOTH decode (InklingGqaAttention) and prefill (InklingM128IntPrefill) against >4 GiB pages!
    pt = torch.tensor([[big_pid0, big_pid1, big_pid2]], dtype=torch.int32, device=device)
    positions = torch.arange(length, dtype=torch.int64, device=device)
    zeros = torch.zeros(length, dtype=torch.int32, device=device)

    dec = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=64, kv_format=kv_format)
    pre = compile_inkling2_attention_aot(g, kind="global", route="prefill", max_rows=256, kv_format=kv_format)
    out_pre = torch.empty_like(q)
    tiles_pre = torch.arange(0, length, prefill_tokens(g), dtype=torch.int32, device=device)
    scratch_pre = torch.empty(pre.scratch_bytes(length)["scratch"], dtype=torch.uint8, device=device)
    pre.launch(
        q, pool, positions, pt, zeros, zeros, tiles_pre, rel, sinks, out_pre, scratch_pre,
        scalars=_attn_scalars(pre, length, 3, len(tiles_pre)),
    )

    q_dec = q[-12:].contiguous()
    pos_dec = positions[-12:].contiguous()
    rel_dec = rel[-12:].contiguous()
    sinks_dec = sinks[-12:].contiguous()
    tiles_dec = torch.arange(12, dtype=torch.int32, device=device)
    out_dec = torch.empty_like(q_dec)
    scratch_dec = torch.empty(dec.scratch_bytes(12)["scratch"], dtype=torch.uint8, device=device)
    dec.launch(
        q_dec, pool, pos_dec, pt, zeros[:12], zeros[:12], tiles_dec, rel_dec, sinks_dec, out_dec, scratch_dec,
        scalars=_attn_scalars(dec, 12, 3, 12),
    )
    torch.cuda.synchronize()

    oracle_pre = _torch_inkling_bms_attention_oracle(
        q, pool, pt, zeros, positions, rel, sinks,
        kv_heads=g.kv_heads, head_dim=g.head_dim, extent=g.extent("global"),
        kv_format=kv_format, softmax_scale=g.softmax_scale,
    )
    _assert_close_to_oracle(out_pre, oracle_pre, label=f"big_pid/m128_prefill/{kv_format}")
    _assert_close_to_oracle(out_dec, oracle_pre[-12:], label=f"big_pid/decode/{kv_format}")
    assert (pool[0] == 0x5A).all()


# ---------------------------------------------------------------------------
# 6. Strict spec == decode Bitwise Invariance (rows = 1..64) under
#    kernel_resolution_guard + CUDA Graph Replay (0 Replay Allocs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["small", "mini"])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_inkling2_bms_spec_equals_decode_and_cuda_graph(family: str, kv_format: str) -> None:
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.integration.cuteafd.inkling2_attention import (
        compile_inkling2_attention_aot,
        compile_inkling2_bms_seal_aot,
        page_stride_bytes,
    )
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot

    torch.backends.cuda.matmul.allow_tf32 = False
    g = _inkling_geometries()[family]
    device = torch.device("cuda")
    rec_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
    channels = integer_bms_channels(rec_layout)
    stride = page_stride_bytes(g, "global", kv_format)

    # 10 full sealed pages (640 tokens -> multi-split > 512!) + 1 open page of 64 verify rows
    # spanning pos = 640..703 (all inside one open page, matching RFC C5 verify clamp!).
    prefix = 640
    verify_rows = 64
    total = prefix + verify_rows
    n_pages = (total + 63) // 64  # 11 pages

    k = _make_biased((total, g.kv_heads, g.head_dim), device=device, seed=41571)
    v = _make_biased((total, g.kv_heads, g.head_dim), device=device, seed=41572)
    q_all = _make_biased((verify_rows, g.heads, g.head_dim), device=device, seed=41573)
    gen = torch.Generator(device=device).manual_seed(41574)
    rel_all = (torch.randn((verify_rows, g.heads, g.extent("global")), generator=gen, device=device) * 2.0).bfloat16()
    sinks_all = (torch.randn((verify_rows, g.heads), generator=gen, device=device) * 1.5 + 4.0).float()

    pack = compile_inkling2_kv_pack_aot(
        heads=g.kv_heads, dim=g.head_dim, input_dtype=torch.bfloat16, max_rows=128, kv_format=kv_format
    )
    seal = compile_inkling2_bms_seal_aot(g, kv_format=kv_format)
    max_rows_cap = 128 if family == "mini" else 64
    dec = compile_inkling2_attention_aot(g, kind="global", route="decode", max_rows=max_rows_cap, kv_format=kv_format)

    pool = torch.zeros((n_pages, stride), dtype=torch.uint8, device=device)
    staging = torch.zeros((1, 64, channels), dtype=torch.bfloat16, device=device)
    dummy_lr = torch.zeros((1, channels), dtype=torch.bfloat16, device=device)
    stage_slot_stride = 64 * channels

    for p in range(prefix // 64):
        t0, t1 = p * 64, (p + 1) * 64
        pack.launch(
            k[t0:t1], v[t0:t1], torch.arange(t0, t1, dtype=torch.int64, device=device), pool,
            staging, torch.zeros(64, dtype=torch.int32, device=device), dummy_lr,
            scalars=(64, stage_slot_stride, 0),
        )
        seal.launch(
            staging, pool,
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([p], dtype=torch.int32, device=device),
            scalars=(stage_slot_stride, n_pages, 1),
        )
    # Write the 64 open-page verify rows (page 10 stays open!).
    pack.launch(
        k[prefix:], v[prefix:], torch.arange(prefix, total, dtype=torch.int64, device=device), pool,
        staging, torch.zeros(verify_rows, dtype=torch.int32, device=device), dummy_lr,
        scalars=(verify_rows, stage_slot_stride, 0),
    )
    torch.cuda.synchronize()

    pt = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
    positions_all = torch.arange(prefix, total, dtype=torch.int64, device=device)
    zeros_all = torch.zeros(verify_rows, dtype=torch.int32, device=device)
    tiles_all = torch.arange(verify_rows, dtype=torch.int32, device=device)
    scratch = torch.empty(dec.scratch_bytes(verify_rows)["scratch"], dtype=torch.uint8, device=device)

    # Warm up before freezing kernel resolution!
    warm_out = torch.empty((1, g.heads, g.head_dim), dtype=torch.bfloat16, device=device)
    dec.launch(
        q_all[:1], pool, positions_all[:1], pt, zeros_all[:1], zeros_all[:1], tiles_all[:1],
        rel_all[:1], sinks_all[:1], warm_out, scratch,
        scalars=_attn_scalars(dec, 1, n_pages, 1),
    )
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"Inkling {family} {kv_format} spec==decode"):
        # Reference: row-by-row decode (rows=1 for every verify position).
        solo_rows = []
        for r in range(verify_rows):
            o1 = torch.empty((1, g.heads, g.head_dim), dtype=torch.bfloat16, device=device)
            dec.launch(
                q_all[r : r + 1], pool, positions_all[r : r + 1], pt, zeros_all[:1], zeros_all[:1],
                tiles_all[:1], rel_all[r : r + 1], sinks_all[r : r + 1], o1, scratch,
                scalars=_attn_scalars(dec, 1, n_pages, 1),
            )
            solo_rows.append(o1)
        torch.cuda.synchronize()
        ref_decode = torch.cat(solo_rows, dim=0)

        # Verify bitwise invariance for batch widths 1, 2, 4, 8, 16, 32, 64!
        for width in (1, 2, 4, 8, 16, 32, 64):
            out_w = torch.empty((width, g.heads, g.head_dim), dtype=torch.bfloat16, device=device)
            dec.launch(
                q_all[:width], pool, positions_all[:width], pt, zeros_all[:width], zeros_all[:width],
                tiles_all[:width], rel_all[:width], sinks_all[:width], out_w, scratch,
                scalars=_attn_scalars(dec, width, n_pages, width),
            )
            torch.cuda.synchronize()
            assert torch.equal(out_w.view(torch.uint16), ref_decode[:width].view(torch.uint16)), (
                f"spec != decode bitwise mismatch for {family} {kv_format} width={width}"
            )

        # CUDA graph capture + replay (bitwise == eager, 0 replay allocations, stable pointers).
        g_out = torch.empty((verify_rows, g.heads, g.head_dim), dtype=torch.bfloat16, device=device)
        ptrs = tuple(t.data_ptr() for t in (q_all, pool, g_out, scratch))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dec.launch(
                q_all, pool, positions_all, pt, zeros_all, zeros_all, tiles_all,
                rel_all, sinks_all, g_out, scratch,
                scalars=_attn_scalars(dec, verify_rows, n_pages, verify_rows),
            )
        g_out.fill_(float("nan"))
        alloc_before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == alloc_before, "CUDA graph replay allocated memory!"
        assert tuple(t.data_ptr() for t in (q_all, pool, g_out, scratch)) == ptrs
        assert torch.equal(g_out.view(torch.uint16), ref_decode.view(torch.uint16))
