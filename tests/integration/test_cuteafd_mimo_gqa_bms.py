"""BMS (``sealkv_i4``, ``i4m`` / ``i8:i4m``) end-to-end validation for ``MimoQkvRope``,
``MimoGqaAttention``, Dense Qwen (``qwen_dense`` / ``qwen_dense_fp8``), LFM3
(``compile_qkv_post`` + ``compile_gqa_gated`` / ``compile_gqa``), and MiMo
(``compile_mimo_qkv_post_aot`` / ``compile_mimo_producer_aot`` / ``compile_mimo_attention_aot``).

Covers:
  - CPU contracts, #411 shared vector byte parity, fail-closed guards (``i4mr``/``i8:i4mr``
    +RHT_128, SWA BMS, ``page_rows != 64``, ``staging_slot_stride % 8 != 0``), and offline
    SM120/SM121 AOT export with ``cuobjdump`` zero-spill verification (``STACK==0``, ``LOCAL==0``)
  - End-to-end Option (a) writers -> 64-token ``gqa_bms_seal`` (staging + packed ``launch_rows``)
    -> ``MimoGqaAttention`` across Dense Qwen (``D=256``), LFM3 gated (``D=128``, TP1 & TP2),
    and MiMo (``D=(192,128)`` + ``D=256``) vs independent Torch ``unpack_gqa_bms_page_torch`` oracle
  - Exact G3 bitwise K1 parity on open pages (``i4m`` == ``i4``, ``i8:i4m`` == ``i8:i4``)
  - Review #1152 I2 Option (a) mixed prefill launch (partial leading page in staging + interior
    full pages with ``staging_slots=-1`` sealed via ``compile_gqa_bms_seal_launch_rows_aot`` +
    partial trailing page in staging) + OOB ``page_id >= num_pages`` bounds guard
  - Review #1152 I1 page-crossing negative test (unsplit 2-page clobber on 1 ``staging_slot``)
    vs positive split+seal-between-chunks test matching Torch oracle bit-for-bit
  - Big-PID ``Int64`` pool-tail test (``> 4 GiB`` page pool with poisoned lower pool)
  - Strict ``spec == decode`` bitwise equality across ``rows = 1, 2, 4, 8, 16, 32, 64`` under
    ``kernel_resolution_guard`` + CUDA graph capture/replay bitwise == eager with 0 replay allocs
"""

from __future__ import annotations

import json
import math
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


def _make_mimo_cos_sin(max_pos: int, theta: float, *, device: torch.device) -> torch.Tensor:
    inv = theta ** (-torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)
    angles = torch.arange(max_pos, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()


def _make_lfm3_cos_sin(max_pos: int, theta: float = 1_000_000.0, *, device: torch.device):
    inv = theta ** (-torch.arange(0, 128, 2, device=device, dtype=torch.float32) / 128.0)
    angles = torch.arange(max_pos, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return angles.cos().to(torch.bfloat16).contiguous(), angles.sin().to(torch.bfloat16).contiguous()


def _torch_bms_attention_oracle(
    q: torch.Tensor,
    cache_pages: torch.Tensor,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    *,
    kv_heads: int,
    k_dim: int,
    v_dim: int,
    kv_format: str,
    softmax_scale: float,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent Torch oracle: unpack physical BMS pages (open or sealed) then compute exact
    causal GQA (FP32 QK, FP32 softmax, BF16 P for PV, FP32 PV accumulate, BF16 output + optional
    headwise BF16 sigmoid gate)."""
    from b12x.attention._shared.gqa_int_cache import integer_record_layout
    from b12x.attention._shared.kv_int_quant import unpack_gqa_bms_page_torch

    layout = integer_record_layout(kv_heads, k_dim, v_dim, kv_format)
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
    shared_table = page_table.shape[0] == 1
    for r in range(rows):
        pos = int(positions[r].item())
        if pos < 0:
            outs.append(torch.zeros((heads, v_dim), dtype=torch.bfloat16, device=q.device))
            continue
        n_keys = pos + 1
        n_pages = (n_keys + 63) // 64
        pt_row = page_table[0] if shared_table else page_table[r]
        ks, vs = [], []
        for pi in range(n_pages):
            kp, vp = _get_page(int(pt_row[pi].item()))
            ks.append(kp)
            vs.append(vp)
        k_seq = torch.cat(ks, dim=0)[:n_keys]  # [n_keys, kv_heads, k_dim] bf16
        v_seq = torch.cat(vs, dim=0)[:n_keys]  # [n_keys, kv_heads, v_dim] bf16
        qr = q[r].view(kv_heads, group, k_dim).float()
        kf = k_seq.permute(1, 0, 2).float()  # [kv_heads, n_keys, k_dim]
        vf = v_seq.permute(1, 0, 2).float()  # [kv_heads, n_keys, v_dim]
        scores = torch.einsum("hgd,hnd->hgn", qr, kf) * softmax_scale
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
        o = torch.einsum("hgn,hnd->hgd", probs, vf).reshape(heads, v_dim).to(torch.bfloat16)
        if gate is not None:
            g_scale = torch.sigmoid(gate[r].float()).to(torch.bfloat16)
            o = (o.float() * g_scale.float()[:, None]).to(torch.bfloat16)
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


# ---------------------------------------------------------------------------
# 1. CPU Contracts, #411 Layout Vectors, Fail-Closed Guards & Offline AOT Export
# ---------------------------------------------------------------------------


def test_mimo_gqa_bms_contracts_411_vectors_and_fail_closed_cpu() -> None:
    from b12x.attention._shared.gqa_int_cache import (
        integer_bms_channels,
        integer_page_layout,
        integer_record_layout,
    )
    from b12x.integration.cuteafd import (
        MIMO_V2_FLASH,
        MIMO_V26_PRO,
        QWEN35_9B,
        QWEN38_27B,
        lfm3,
        mimo_attention as ma,
        qwen_dense,
        qwen_dense_fp8,
    )
    from b12x.integration.cuteafd._mimo_kernels import MimoGqaAttention, MimoQkvRope

    # 1. Exact #411 byte-vector parity across Dense Qwen (4x256), LFM3 (4x128, 2x128), MiMo (4x(192|128)).
    vectors = json.loads(FIXTURE_411.read_text(encoding="utf-8"))
    pages_by_name = {entry["name"]: entry for entry in vectors["pages"]}
    for g in (QWEN35_9B, QWEN38_27B):
        for fmt in ("i4m", "i8:i4m"):
            vec = pages_by_name[f"gqa_rows {fmt} 4x256"]
            expected_stride = 64 * vec["record_bytes"] + 4 * vec["header_bytes"]
            assert g.kv_record_bytes(fmt) == vec["record_bytes"]
            assert g.kv_page_stride_bytes(fmt) == expected_stride
            rec = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
            page = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
            assert page.header_bytes == vec["header_bytes"]
            assert integer_bms_channels(rec) == (2048 if fmt == "i4m" else 1024)

    for kv_heads, tag in ((4, "4x128"), (2, "2x128")):
        for fmt in ("i4m", "i8:i4m"):
            vec = pages_by_name[f"gqa_rows {fmt} {tag}"]
            expected_stride = 64 * vec["record_bytes"] + 4 * vec["header_bytes"]
            assert lfm3._gqa_record(kv_heads, fmt) == vec["record_bytes"]
            page = lfm3._gqa_bms_page(kv_heads, fmt)
            assert page is not None
            assert page.header_bytes == vec["header_bytes"]
            assert page.page_stride_bytes == expected_stride

    mimo_vec = pages_by_name["gqa_rows i4m 4x(192|128)"]
    assert ma.record_bytes(MIMO_V2_FLASH, "full", "i4m") == mimo_vec["record_bytes"]
    assert ma.page_stride_bytes(MIMO_V2_FLASH, "full", "i4m") == (
        64 * mimo_vec["record_bytes"] + 4 * mimo_vec["header_bytes"]
    )
    for fmt, expected_c in (("i4m", 4 * (192 + 128)), ("i8:i4m", 4 * 128)):
        rec = integer_record_layout(4, 192, 128, fmt)
        page = integer_page_layout(4, 192, 128, fmt)
        assert ma.record_bytes(MIMO_V2_FLASH, "full", fmt) == rec.record_bytes
        assert ma.page_stride_bytes(MIMO_V2_FLASH, "full", fmt) == page.page_stride_bytes
        assert integer_bms_channels(rec) == expected_c
        rec_pro = integer_record_layout(MIMO_V26_PRO.full_kv_heads, 192, 128, fmt)
        page_pro = integer_page_layout(MIMO_V26_PRO.full_kv_heads, 192, 128, fmt)
        assert ma.page_stride_bytes(MIMO_V26_PRO, "full", fmt) == page_pro.page_stride_bytes
        assert rec_pro.record_bytes == ma.record_bytes(MIMO_V26_PRO, "full", fmt)

    # 2. Fail-closed checks: rotated +RHT_128 refused everywhere; SWA BMS refused; page_rows != 64 refused.
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            MimoQkvRope(heads=32, kv_heads=4, v_scale=1.0, head=192, v_head=128, kv_int=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            MimoGqaAttention(
                heads=32, kv_heads=4, tokens=1, window=0, paged=True,
                sink=False, direct=True, head=192, v_head=128, softmax_scale=1.0, kv_int=rot_fmt,
            )
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense.compile_qwen_dense_post_aot(QWEN35_9B, max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense.compile_qwen_dense_producer_aot(QWEN35_9B, max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense_fp8.compile_qwen_dense_producer_fp8_aot(QWEN38_27B, max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense.compile_qwen_dense_full_gqa_aot(QWEN35_9B, max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_qkv_post_aot(MIMO_V2_FLASH, kind="swa", max_rows=64, kv=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_attention_aot(MIMO_V2_FLASH, kind="swa", route="decode", max_rows=64, kv=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            ma.compile_mimo_producer_aot(MIMO_V2_FLASH, kind="full", max_rows=64, kv=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            lfm3.compile_qkv_post(kv_heads=4, fmt=rot_fmt, active_pairs=32)
        with pytest.raises(ValueError, match="RHT_128"):
            lfm3.compile_gqa_gated(kv_heads=4, fmt=rot_fmt, max_rows=64)
    # MiMo permanently refuses i4mr (k_dim=192) and requires exact-row live_rows=False for i8:i4mr.
    with pytest.raises(ValueError, match="RHT_128"):
        ma.compile_mimo_qkv_post_aot(MIMO_V2_FLASH, kind="full", max_rows=64, kv="i4mr")
    with pytest.raises(ValueError, match="RHT_128"):
        ma.compile_mimo_attention_aot(MIMO_V2_FLASH, kind="full", route="decode", max_rows=64, kv="i4mr")
    with pytest.raises(ValueError, match="RHT_128"):
        ma.compile_mimo_qkv_post_aot(MIMO_V2_FLASH, kind="full", max_rows=64, kv="i8:i4mr", live_rows=True)
    with pytest.raises(ValueError, match="RHT_128"):
        ma.compile_mimo_attention_aot(MIMO_V2_FLASH, kind="full", route="decode", max_rows=64, kv="i8:i4mr", live_rows=True)

    for fmt in BMS_FORMATS:
        with pytest.raises(ValueError, match="page_rows == 64"):
            MimoQkvRope(heads=32, kv_heads=4, v_scale=1.0, head=192, v_head=128, kv_int=fmt, page_rows=32)
        with pytest.raises(ValueError, match="page_rows == 64"):
            MimoGqaAttention(
                heads=32, kv_heads=4, tokens=1, window=0, paged=True,
                sink=False, direct=True, head=192, v_head=128, softmax_scale=1.0, kv_int=fmt, page_rows=32,
            )
        with pytest.raises(ValueError):
            ma.compile_mimo_qkv_post_aot(MIMO_V2_FLASH, kind="swa", max_rows=64, kv=fmt)
        with pytest.raises(ValueError):
            ma.compile_mimo_attention_aot(MIMO_V2_FLASH, kind="swa", route="decode", max_rows=64, kv=fmt)
        with pytest.raises(ValueError):
            lfm3.compile_gqa(kv_heads=4, fmt=fmt, max_rows=64, sliding=True)
        with pytest.raises(ValueError):
            lfm3.compile_gqa_gated(kv_heads=4, fmt=fmt, max_rows=64, sliding=True)
        with pytest.raises(ValueError, match="active_pairs == 32"):
            lfm3.compile_qkv_post(kv_heads=4, fmt=fmt, active_pairs=64)
        with pytest.raises(ValueError, match="compile_qkv_post"):
            lfm3.compile_kv_pack(kv_heads=4, fmt=fmt)


@pytest.mark.parametrize("arch", [120, 121])
def test_mimo_gqa_bms_offline_aot_export_cpu(tmp_path: Path, arch: int) -> None:
    """Offline CPU-only SM120/SM121 AOT export + header contract + cuobjdump STACK==0/LOCAL==0 check."""
    script = r"""
import json, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import (
    MIMO_V2_FLASH, QWEN35_9B, QWEN38_27B,
    exportable_compilation, gqa_bms_seal, lfm3, mimo_attention as ma,
    qwen_dense, validate_exported_header,
)
from scripts.export_lfm3 import parse_resource_usage

out_dir = Path(sys.argv[1])
arch = int(sys.argv[2])
host = "x86_64" if arch == 120 else "aarch64"
describe_target(arch)
out_dir.mkdir(parents=True, exist_ok=True)
records = {}
with exportable_compilation():
    programs = {
        "qwen_dense_post_i4m": qwen_dense.compile_qwen_dense_post_aot(QWEN35_9B, max_rows=64, kv_format="i4m"),
        "qwen_dense_gqa_dec_i4m": qwen_dense.compile_qwen_dense_full_gqa_aot(
            QWEN38_27B, max_rows=64, kv_format="i4m", split_chunk=1024
        ),
        "qwen_dense_gqa_pre_i8_i4m": qwen_dense.compile_qwen_dense_full_gqa_aot(
            QWEN38_27B, max_rows=1024, kv_format="i8:i4m"
        ),
        "lfm3_qkvg_post_i4m_live": lfm3.compile_qkv_post(
            kv_heads=4, fmt="i4m", active_pairs=32, with_gate=True, live_rows=True
        ),
        "lfm3_gqa_gated_i8_i4m_tp2_live": lfm3.compile_gqa_gated(
            kv_heads=2, fmt="i8:i4m", max_rows=64, live_rows=True
        ),
        "mimo_full_qkv_post_i4m_live": ma.compile_mimo_qkv_post_aot(
            MIMO_V2_FLASH, kind="full", max_rows=64, kv="i4m", live_rows=True
        ),
        "mimo_full_attn_dec_i4m_live": ma.compile_mimo_attention_aot(
            MIMO_V2_FLASH, kind="full", route="decode", max_rows=64, kv="i4m", live_rows=True
        ),
        "mimo_full_attn_pre_i8_i4m": ma.compile_mimo_attention_aot(
            MIMO_V2_FLASH, kind="full", route="prefill", max_rows=1024, kv="i8:i4m"
        ),
        "gqa_bms_seal_from_launch_rows_d256_i4m": gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot(
            kv_heads=4, head_dim=256, kv_format="i4m"
        ),
    }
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

    # Verify Option (a) ABI shapes, metadata, and zero spills (STACK==0, LOCAL==0) on every kernel.
    qd_post = docs["qwen_dense_post_i4m"]
    assert qd_post["geometry"]["bms_version"] == 1
    assert qd_post["geometry"]["page_stride_bytes"] == 74_880
    assert qd_post["geometry"]["staging_channels"] == 2048
    assert qd_post["geometry"]["staging_row_bytes"] == 4096
    assert qd_post["abi"]["pointers"][-3:] == [
        ["staging", "bfloat16", "[staging_slots,64,2048]", "inout"],
        ["staging_slots", "int32", "[rows]", "in"],
        ["launch_rows", "bfloat16", "[rows,2048]", "out"],
    ]
    assert qd_post["abi"]["scalars"] == [
        ["rows", "int32"],
        ["staging_slot_stride", "int64"],
        ["launch_rows_stride", "int64"],
    ]

    lfm_post = docs["lfm3_qkvg_post_i4m_live"]
    assert lfm_post["geometry"]["page_stride_bytes"] == 38_016
    assert lfm_post["geometry"]["staging_channels"] == 1024
    assert lfm_post["abi"]["pointers"][-4:] == [
        ["staging", "bfloat16", "[staging_slots,64,1024]", "inout"],
        ["staging_slots", "int32", "[rows]", "in"],
        ["launch_rows", "bfloat16", "[rows,1024]", "out"],
        ["live_rows_ptr", "int32", "[1]", "in"],
    ]
    assert lfm_post["abi"]["scalars"] == [
        ["rows", "int32"],
        ["staging_slot_stride", "int64"],
        ["launch_rows_stride", "int64"],
    ]

    lfm_gqa = docs["lfm3_gqa_gated_i8_i4m_tp2_live"]
    assert lfm_gqa["geometry"]["page_stride_bytes"] == 27_200
    assert lfm_gqa["abi"]["pointers"][1] == ["cache", "uint8", "[pages,27200]", "in"]

    mimo_post = docs["mimo_full_qkv_post_i4m_live"]
    assert mimo_post["geometry"]["staging_channels"] == 1280
    assert mimo_post["abi"]["pointers"][-4:] == [
        ["staging", "bfloat16", "[staging_slots,64,1280]", "inout"],
        ["staging_slots", "int32", "[rows]", "in"],
        ["launch_rows", "bfloat16", "[rows,1280]", "out"],
        ["live_rows_ptr", "int32", "[1]", "in"],
    ]
    assert mimo_post["abi"]["scalars"] == [
        ["rows", "int32"],
        ["staging_slot_stride", "int64"],
        ["launch_rows_stride", "int64"],
    ]

    seal_lr = docs["gqa_bms_seal_from_launch_rows_d256_i4m"]
    assert seal_lr["geometry"]["mode"] == "launch_rows"
    assert seal_lr["abi"]["pointers"] == [
        ["launch_rows", "bfloat16", "[rows,2048]", "in"],
        ["kv_cache", "uint8", "[pages,74880]", "inout"],
        ["token_starts", "int32", "[count]", "in"],
        ["page_ids", "int32", "[count]", "in"],
    ]
    assert seal_lr["abi"]["scalars"] == [["num_pages", "int64"], ["count", "int32"]]

    for name, rec in docs.items():
        assert rec["header"]["argument_count"] == len(rec["abi"]["pointers"]) + len(rec["abi"]["scalars"]) + 1
        assert "_None(" not in (tmp_path / f"{name}.h").read_text(encoding="utf-8")
        for r in rec["resources"]:
            assert r.get("stack", 0) == 0, f"{name} ({r['function']}) has STACK={r.get('stack')}"
            assert r.get("local", 0) == 0, f"{name} ({r['function']}) has LOCAL={r.get('local')}"


# ---------------------------------------------------------------------------
# 2. GPU End-to-End: Dense Qwen (D=256, kv_heads=4, decode/per_row/prefill)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_qwen_dense_bms_end_to_end_oracle_and_k1_open_parity(kv_format: str) -> None:
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.integration.cuteafd import QWEN38_27B, gqa_bms_seal, qwen_dense, qwen_dense_fp8

    g = QWEN38_27B
    device = torch.device("cuda")
    torch.manual_seed(41201)
    k1_fmt = "i4" if kv_format == "i4m" else "i8:i4"
    rec_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
    channels = integer_bms_channels(rec_layout)
    stride = g.kv_page_stride_bytes(kv_format)
    k1_rec_bytes = g.kv_record_bytes(k1_fmt)

    # 2 full pages + 1 open page (29 tokens) = 157 tokens on non-sequential physical pages [2, 0, 3].
    total_tokens = 157
    num_pages = 5
    phys_pages = [2, 0, 3]
    kv_slots = torch.tensor(
        [phys_pages[t // 64] * 64 + (t % 64) for t in range(total_tokens)],
        dtype=torch.int64,
        device=device,
    )
    stage_slots = torch.tensor([t // 64 for t in range(total_tokens)], dtype=torch.int32, device=device)
    proj = _make_biased((total_tokens, g.attn_in_width), device=device, seed=11)
    q_norm = (torch.randn(256, device=device) * 0.1).bfloat16()
    k_norm = (torch.randn(256, device=device) * 0.1).bfloat16()
    rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()

    # Poison cache + staging to catch missing zeroing.
    cache_bms = torch.full((num_pages, stride), 0xA5, dtype=torch.uint8, device=device)
    staging = torch.full((4, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    launch_rows = torch.full((total_tokens, channels), float("nan"), dtype=torch.bfloat16, device=device)
    q_bms = torch.empty((total_tokens, g.heads, 256), dtype=torch.bfloat16, device=device)
    gate_bms = torch.empty((total_tokens, g.heads * 256), dtype=torch.bfloat16, device=device)

    post_bms = qwen_dense.compile_qwen_dense_post_aot(g, max_rows=256, kv_format=kv_format)
    post_k1 = qwen_dense.compile_qwen_dense_post_aot(g, max_rows=256, kv_format=k1_fmt)
    seal_stage = gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=g.kv_heads, head_dim=256, kv_format=kv_format)
    gqa_dec_bms = qwen_dense.compile_qwen_dense_full_gqa_aot(g, max_rows=64, kv_format=kv_format)
    gqa_dec_rs_bms = qwen_dense.compile_qwen_dense_full_gqa_aot(
        g, max_rows=64, kv_format=kv_format, split_chunk=64
    )
    gqa_pre_bms = qwen_dense.compile_qwen_dense_full_gqa_aot(g, max_rows=1024, kv_format=kv_format)
    gqa_dec_k1 = qwen_dense.compile_qwen_dense_full_gqa_aot(g, max_rows=64, kv_format=k1_fmt)

    # Host alignment guards: staging_slot_stride % 8 != 0 and launch_rows_stride not in (0, channels) fail closed!
    with pytest.raises(ValueError, match="staging_slot_stride"):
        post_bms.launch(
            proj[:1], q_norm, k_norm, rope[:1], kv_slots[:1], cache_bms,
            q_bms[:1], gate_bms[:1], staging, stage_slots[:1], launch_rows[:1],
            scalars=(1, 64 * channels + 4, channels),
        )
    with pytest.raises(ValueError, match="launch_rows_stride"):
        post_bms.launch(
            proj[:1], q_norm, k_norm, rope[:1], kv_slots[:1], cache_bms,
            q_bms[:1], gate_bms[:1], staging, stage_slots[:1], launch_rows[:1],
            scalars=(1, 64 * channels, channels + 8),
        )

    # Write all 157 tokens as open pages (both BMS and K1 reference).
    post_bms.launch(
        proj, q_norm, k_norm, rope, kv_slots, cache_bms, q_bms, gate_bms,
        staging, stage_slots, launch_rows, scalars=(total_tokens, 64 * channels, channels),
    )
    cache_k1 = torch.full((num_pages * 64, k1_rec_bytes), 0xA5, dtype=torch.uint8, device=device)
    q_k1 = torch.empty_like(q_bms)
    gate_k1 = torch.empty_like(gate_bms)
    post_k1.launch(proj, q_norm, k_norm, rope, kv_slots, cache_k1, q_k1, gate_k1, scalars=(total_tokens,))
    torch.cuda.synchronize()
    assert torch.equal(q_bms, q_k1) and torch.equal(gate_bms, gate_k1)

    # Verify launch_rows matches staging on all 3 pages bit-for-bit!
    for t in range(total_tokens):
        assert torch.equal(launch_rows[t], staging[t // 64, t % 64])

    # G3 bitwise K1 parity on ALL-OPEN pages before sealing!
    table = torch.tensor([phys_pages], dtype=torch.int32, device=device)
    dec_pos = torch.tensor([0, 31, 63, 64, 95, 127, 128, 156], dtype=torch.int64, device=device)
    dec_q = q_bms[dec_pos].contiguous()
    scratch = torch.empty(qwen_dense.full_attention_scratch_bytes(g, total_tokens, 32), dtype=torch.uint8, device=device)
    out_open_bms = torch.empty((len(dec_pos), g.heads, 256), dtype=torch.bfloat16, device=device)
    out_open_k1 = torch.empty_like(out_open_bms)
    gqa_dec_bms.launch(dec_q, cache_bms, dec_pos, table, out_open_bms, scratch, scalars=(len(dec_pos), 0, 2))
    gqa_dec_k1.launch(dec_q, cache_k1, dec_pos, table, out_open_k1, scratch, scalars=(len(dec_pos), 0, 2))
    torch.cuda.synchronize()
    assert torch.equal(out_open_bms.view(torch.uint16), out_open_k1.view(torch.uint16)), (
        f"G3 open-page bitwise K1 parity failed for Dense Qwen {kv_format}"
    )

    # Now seal pages 2 and 0 (leaving page 3 open -> mixed sealed + open!).
    seal_stage.launch(
        staging, cache_bms,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([2, 0], dtype=torch.int32, device=device),
        scalars=(64 * channels, num_pages, 2),
    )
    torch.cuda.synchronize()

    # Check decode (fixed splits + per_row_splits) AND prefill against independent Torch oracle!
    oracle_dec = _torch_bms_attention_oracle(
        dec_q, cache_bms, table, dec_pos,
        kv_heads=g.kv_heads, k_dim=256, v_dim=256, kv_format=kv_format, softmax_scale=g.softmax_scale,
    )
    out_dec = torch.empty_like(out_open_bms)
    out_dec_rs = torch.empty_like(out_open_bms)
    gqa_dec_bms.launch(dec_q, cache_bms, dec_pos, table, out_dec, scratch, scalars=(len(dec_pos), 0, 3))
    gqa_dec_rs_bms.launch(dec_q, cache_bms, dec_pos, table, out_dec_rs, scratch, scalars=(len(dec_pos), 0, 4))
    torch.cuda.synchronize()
    _assert_close_to_oracle(out_dec, oracle_dec, label=f"qwen_dense dec {kv_format}")
    _assert_close_to_oracle(out_dec_rs, oracle_dec, label=f"qwen_dense dec_rs {kv_format}")

    # Prefill over all 157 tokens (mixed 2 sealed pages + 1 open page, multi-token CTA path!):
    pre_pos = torch.arange(total_tokens, dtype=torch.int64, device=device)
    out_pre = torch.empty((total_tokens, g.heads, 256), dtype=torch.bfloat16, device=device)
    gqa_pre_bms.launch(q_bms, cache_bms, pre_pos, table, out_pre, scratch, scalars=(total_tokens, 0, 1))
    torch.cuda.synchronize()
    oracle_pre = _torch_bms_attention_oracle(
        q_bms, cache_bms, table, pre_pos,
        kv_heads=g.kv_heads, k_dim=256, v_dim=256, kv_format=kv_format, softmax_scale=g.softmax_scale,
    )
    _assert_close_to_oracle(out_pre, oracle_pre, label=f"qwen_dense prefill {kv_format}")

    # Smoke-test BF16 producer & FP8 producer BMS wiring (verify output + cache bytes match post!).
    prod_bf16 = qwen_dense.compile_qwen_dense_producer_aot(g, max_rows=64, kv_format=kv_format)
    prod_fp8 = qwen_dense_fp8.compile_qwen_dense_producer_fp8_aot(g, max_rows=64, kv_format=kv_format)
    x = torch.randn((4, g.hidden), dtype=torch.bfloat16, device=device) * 0.25
    w_in = torch.randn((g.attn_in_width, g.hidden), dtype=torch.bfloat16, device=device) * 0.05
    p_cache = torch.full((2, stride), 0xA5, dtype=torch.uint8, device=device)
    p_stage = torch.zeros((2, 64, channels), dtype=torch.bfloat16, device=device)
    p_lr = torch.zeros((4, channels), dtype=torch.bfloat16, device=device)
    p_q = torch.empty((4, g.heads, 256), dtype=torch.bfloat16, device=device)
    p_g = torch.empty((4, g.heads * 256), dtype=torch.bfloat16, device=device)
    p_scratch = torch.empty(prod_bf16.scratch_bytes(4)["scratch"], dtype=torch.uint8, device=device)
    p_slots = torch.arange(4, dtype=torch.int64, device=device)
    p_st_slots = torch.zeros((4,), dtype=torch.int32, device=device)
    prod_bf16.launch(
        x, w_in, q_norm, k_norm, rope[:4], p_slots, p_cache, p_q, p_g, p_scratch,
        p_stage, p_st_slots, p_lr, scalars=(4, 64 * channels, channels),
    )
    torch.cuda.synchronize()
    assert torch.isfinite(p_q).all() and torch.count_nonzero(p_q) > 0
    assert torch.equal(p_lr, p_stage[0, :4])

    w_fp8 = torch.randn((g.attn_in_width, g.hidden), device=device).clamp(-2, 2).to(torch.float8_e4m3fn)
    w_scale = torch.full((g.attn_in_width // 128, g.hidden // 128), 0.05, dtype=torch.float32, device=device)
    fp8_scratch = torch.empty(prod_fp8.scratch_bytes(4)["scratch"], dtype=torch.uint8, device=device)
    p_cache2 = torch.full((2, stride), 0xA5, dtype=torch.uint8, device=device)
    p_stage2 = torch.zeros((2, 64, channels), dtype=torch.bfloat16, device=device)
    p_lr2 = torch.zeros((4, channels), dtype=torch.bfloat16, device=device)
    prod_fp8.launch(
        x, w_fp8, w_scale, q_norm, k_norm, rope[:4], p_slots, p_cache2, p_q, p_g, fp8_scratch,
        p_stage2, p_st_slots, p_lr2, scalars=(4, 64 * channels, channels),
    )
    torch.cuda.synchronize()
    assert torch.isfinite(p_q).all() and torch.count_nonzero(p_q) > 0
    assert torch.equal(p_lr2, p_stage2[0, :4])


# ---------------------------------------------------------------------------
# 3. GPU End-to-End: LFM3 Gated & Ungated (D=128, TP1 kv=4 & TP2 kv=2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_lfm3_bms_gated_end_to_end_oracle_and_k1_open_parity(kv_heads: int, kv_format: str) -> None:
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.integration.cuteafd import gqa_bms_seal, lfm3

    device = torch.device("cuda")
    torch.manual_seed(41300 + kv_heads)
    heads = 4 * kv_heads
    k1_fmt = "i4" if kv_format == "i4m" else "i8:i4"
    rec_layout = integer_record_layout(kv_heads, 128, 128, kv_format)
    channels = integer_bms_channels(rec_layout)
    page_layout = lfm3._gqa_bms_page(kv_heads, kv_format)
    assert page_layout is not None
    stride = page_layout.page_stride_bytes
    k1_rec_bytes = lfm3._gqa_record(kv_heads, k1_fmt)

    total_tokens = 151  # 2 full pages + 23 open tokens
    num_pages = 4
    phys_pages = [3, 1, 0]
    in_width = (heads + 2 * kv_heads) * 128 + heads
    qkvg = _make_biased((total_tokens, in_width), device=device, seed=21 + kv_heads)
    qw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
    kw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
    cos, sin = _make_lfm3_cos_sin(total_tokens + 16, device=device)
    positions = torch.arange(total_tokens, dtype=torch.int64, device=device)
    slots = torch.tensor(
        [phys_pages[t // 64] * 64 + (t % 64) for t in range(total_tokens)],
        dtype=torch.int64,
        device=device,
    )
    stage_slots = torch.tensor([t // 64 for t in range(total_tokens)], dtype=torch.int32, device=device)

    post_bms = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=kv_format, active_pairs=32, with_gate=True)
    post_bms_live = lfm3.compile_qkv_post(
        kv_heads=kv_heads, fmt=kv_format, active_pairs=32, with_gate=True, live_rows=True
    )
    post_k1 = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=k1_fmt, active_pairs=32, with_gate=True)
    seal_prog = gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=kv_heads, head_dim=128, kv_format=kv_format)
    gqa_gated_bms = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=kv_format, max_rows=64)
    gqa_gated_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=kv_format, max_rows=64, live_rows=True)
    gqa_ungated_bms = lfm3.compile_gqa(kv_heads=kv_heads, fmt=kv_format, max_rows=64)
    gqa_gated_k1 = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=k1_fmt, max_rows=64)

    cache_bms = torch.full((num_pages, stride), 0xA5, dtype=torch.uint8, device=device)
    staging = torch.full((4, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    launch_rows = torch.full((total_tokens, channels), float("nan"), dtype=torch.bfloat16, device=device)
    q_bms = torch.empty((total_tokens, heads, 128), dtype=torch.bfloat16, device=device)
    gate_bms = torch.empty((total_tokens, heads), dtype=torch.bfloat16, device=device)

    post_bms.launch(
        qkvg, qw, kw, cos, sin, positions, slots, q_bms, cache_bms, gate_bms,
        staging, stage_slots, launch_rows, scalars=(total_tokens, 64 * channels, channels),
    )
    cache_k1 = torch.full((num_pages * 64, k1_rec_bytes), 0xA5, dtype=torch.uint8, device=device)
    q_k1 = torch.empty_like(q_bms)
    gate_k1 = torch.empty_like(gate_bms)
    post_k1.launch(qkvg, qw, kw, cos, sin, positions, slots, q_k1, cache_k1, gate_k1, scalars=(total_tokens,))
    torch.cuda.synchronize()
    assert torch.equal(q_bms, q_k1) and torch.equal(gate_bms, gate_k1)
    for t in range(total_tokens):
        assert torch.equal(launch_rows[t], staging[t // 64, t % 64])

    # G3 bitwise K1 parity on ALL-OPEN pages!
    table = torch.tensor([phys_pages], dtype=torch.int32, device=device)
    eval_pos = torch.tensor([0, 15, 63, 64, 100, 127, 128, 150], dtype=torch.int64, device=device)
    eval_q = q_bms[eval_pos].contiguous()
    eval_gate = gate_bms[eval_pos].contiguous()
    scratch = torch.empty(gqa_gated_bms.scratch_bytes(len(eval_pos))["scratch"], dtype=torch.uint8, device=device)
    out_open_bms = torch.empty((len(eval_pos), heads, 128), dtype=torch.bfloat16, device=device)
    out_open_k1 = torch.empty_like(out_open_bms)
    gqa_gated_bms.launch(
        eval_q, cache_bms, eval_pos, table, eval_gate, out_open_bms, scratch, scalars=(len(eval_pos), 0, 2)
    )
    gqa_gated_k1.launch(
        eval_q, cache_k1, eval_pos, table, eval_gate, out_open_k1, scratch, scalars=(len(eval_pos), 0, 2)
    )
    torch.cuda.synchronize()
    assert torch.equal(out_open_bms.view(torch.uint16), out_open_k1.view(torch.uint16)), (
        f"G3 open-page bitwise K1 parity failed for LFM3 kv_heads={kv_heads} {kv_format}"
    )

    # Seal pages 3 and 1 (leaving page 0 open -> mixed sealed + open!).
    seal_prog.launch(
        staging, cache_bms,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([3, 1], dtype=torch.int32, device=device),
        scalars=(64 * channels, num_pages, 2),
    )
    torch.cuda.synchronize()

    out_gated = torch.empty_like(out_open_bms)
    out_ungated = torch.empty_like(out_open_bms)
    gqa_gated_bms.launch(
        eval_q, cache_bms, eval_pos, table, eval_gate, out_gated, scratch, scalars=(len(eval_pos), 0, 3)
    )
    gqa_ungated_bms.launch(
        eval_q, cache_bms, eval_pos, table, out_ungated, scratch, scalars=(len(eval_pos), 0, 3)
    )
    torch.cuda.synchronize()
    oracle_gated = _torch_bms_attention_oracle(
        eval_q, cache_bms, table, eval_pos,
        kv_heads=kv_heads, k_dim=128, v_dim=128, kv_format=kv_format,
        softmax_scale=128.0 ** -0.5, gate=eval_gate,
    )
    oracle_ungated = _torch_bms_attention_oracle(
        eval_q, cache_bms, table, eval_pos,
        kv_heads=kv_heads, k_dim=128, v_dim=128, kv_format=kv_format,
        softmax_scale=128.0 ** -0.5,
    )
    _assert_close_to_oracle(out_gated, oracle_gated, label=f"lfm3 gated kv={kv_heads} {kv_format}")
    _assert_close_to_oracle(out_ungated, oracle_ungated, label=f"lfm3 ungated kv={kv_heads} {kv_format}")

    # Verify live_rows=True skips tail rows cleanly on BOTH writer and gated reader!
    d_live = torch.tensor([3], dtype=torch.int32, device=device)
    out_live = torch.full_like(out_gated, float("nan"))
    gqa_gated_live.launch(
        eval_q, cache_bms, eval_pos, table, eval_gate, out_live, scratch, d_live,
        scalars=(len(eval_pos), 0, 3),
    )
    torch.cuda.synchronize()
    assert torch.equal(out_live[:3], out_gated[:3])
    assert torch.isnan(out_live[3:]).all()

    q_live = torch.full((8, heads, 128), float("nan"), dtype=torch.bfloat16, device=device)
    g_live = torch.full((8, heads), float("nan"), dtype=torch.bfloat16, device=device)
    lr_live = torch.full((8, channels), float("nan"), dtype=torch.bfloat16, device=device)
    c_live = torch.full((1, stride), 0xA5, dtype=torch.uint8, device=device)
    st_live = torch.full((1, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    post_bms_live.launch(
        qkvg[:8], qw, kw, cos, sin, positions[:8], torch.arange(8, dtype=torch.int64, device=device),
        q_live, c_live, g_live, st_live, torch.zeros((8,), dtype=torch.int32, device=device),
        lr_live, d_live, scalars=(8, 64 * channels, channels),
    )
    torch.cuda.synchronize()
    assert torch.equal(q_live[:3], q_bms[:3]) and torch.isnan(q_live[3:]).all()
    assert torch.isnan(lr_live[3:]).all()


# ---------------------------------------------------------------------------
# 4. GPU End-to-End: MiMo (192/128 Flash + V2.6 Pro + D=256 MimoQkvRope)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_mimo_bms_end_to_end_oracle_and_k1_open_parity(kv_format: str) -> None:
    require_b12x()
    from dataclasses import replace
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.integration.cuteafd import MIMO_V2_FLASH, MIMO_V26_PRO, gqa_bms_seal, mimo_attention as ma

    device = torch.device("cuda")
    torch.manual_seed(41601)
    k1_fmt = "i4" if kv_format == "i4m" else "i8:i4"

    # Exercise both MIMO_V2_FLASH (kv_heads=4, group=16, v_scale=1.0) and
    # a non-unit v_scale geometry (kv_heads=8, group=8, v_scale=0.5 like V2.6 Pro scaling).
    for geom_tag, g in (
        ("flash", MIMO_V2_FLASH),
        ("pro_vscale", replace(MIMO_V26_PRO, v_scale=0.5)),
    ):
        kv_heads = g.kv_heads("full")
        rec_layout = integer_record_layout(kv_heads, g.qk_head_dim, g.v_head_dim, kv_format)
        channels = integer_bms_channels(rec_layout)
        stride = ma.page_stride_bytes(g, "full", kv_format)
        k1_rec_bytes = ma.record_bytes(g, "full", k1_fmt)

        total_tokens = 149  # 2 full pages + 21 open tokens
        num_pages = 4
        phys_pages = [1, 3, 2]
        qkv = _make_biased((total_tokens, g.qkv_width("full")), device=device, seed=31 + kv_heads)
        cos_sin = _make_mimo_cos_sin(total_tokens + 16, g.rope_theta("full"), device=device)
        positions = torch.arange(total_tokens, dtype=torch.int64, device=device)
        slots = torch.tensor(
            [phys_pages[t // 64] * 64 + (t % 64) for t in range(total_tokens)],
            dtype=torch.int64,
            device=device,
        )
        stage_slots = torch.tensor([t // 64 for t in range(total_tokens)], dtype=torch.int32, device=device)

        post_bms = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=256, kv=kv_format)
        post_k1 = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=256, kv=k1_fmt)
        seal_prog = gqa_bms_seal.compile_gqa_bms_seal_aot(
            kv_heads=kv_heads, k_dim=g.qk_head_dim, v_dim=g.v_head_dim, kv_format=kv_format
        )
        attn_dec_bms = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv_format)
        attn_pre_bms = ma.compile_mimo_attention_aot(g, kind="full", route="prefill", max_rows=1024, kv=kv_format)
        attn_dec_k1 = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=k1_fmt)

        cache_bms = torch.full((num_pages, stride), 0xA5, dtype=torch.uint8, device=device)
        staging = torch.full((4, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
        launch_rows = torch.full((total_tokens, channels), float("nan"), dtype=torch.bfloat16, device=device)
        q_bms = torch.empty((total_tokens, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=device)

        post_bms.launch(
            qkv, positions, cos_sin, slots, q_bms, cache_bms,
            staging, stage_slots, launch_rows, scalars=(total_tokens, 64 * channels, channels),
        )
        cache_k1 = torch.full((num_pages * 64, k1_rec_bytes), 0xA5, dtype=torch.uint8, device=device)
        q_k1 = torch.empty_like(q_bms)
        post_k1.launch(qkv, positions, cos_sin, slots, q_k1, cache_k1, scalars=(total_tokens,))
        torch.cuda.synchronize()
        assert torch.equal(q_bms, q_k1)
        for t in range(total_tokens):
            assert torch.equal(launch_rows[t], staging[t // 64, t % 64])

        # G3 bitwise K1 parity on ALL-OPEN pages!
        table = torch.tensor([phys_pages], dtype=torch.int32, device=device)
        eval_pos = torch.tensor([0, 33, 63, 64, 99, 127, 128, 148], dtype=torch.int64, device=device)
        eval_q = q_bms[eval_pos].contiguous()
        scratch_dec = torch.empty(
            ma.attention_scratch_bytes(g, "full", "decode", len(eval_pos)), dtype=torch.uint8, device=device
        )
        out_open_bms = torch.empty((len(eval_pos), g.heads, g.v_head_dim), dtype=torch.bfloat16, device=device)
        out_open_k1 = torch.empty_like(out_open_bms)
        attn_dec_bms.launch(eval_q, cache_bms, eval_pos, table, out_open_bms, scratch_dec, scalars=(len(eval_pos), 0, 2))
        attn_dec_k1.launch(eval_q, cache_k1, eval_pos, table, out_open_k1, scratch_dec, scalars=(len(eval_pos), 0, 2))
        torch.cuda.synchronize()
        assert torch.equal(out_open_bms.view(torch.uint16), out_open_k1.view(torch.uint16)), (
            f"G3 open-page bitwise K1 parity failed for MiMo {geom_tag} {kv_format}"
        )

        # Seal pages 1 and 3 (leaving page 2 open -> mixed sealed + open!).
        seal_prog.launch(
            staging, cache_bms,
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            torch.tensor([1, 3], dtype=torch.int32, device=device),
            scalars=(64 * channels, num_pages, 2),
        )
        torch.cuda.synchronize()

        out_dec = torch.empty_like(out_open_bms)
        attn_dec_bms.launch(eval_q, cache_bms, eval_pos, table, out_dec, scratch_dec, scalars=(len(eval_pos), 0, 3))
        scratch_pre = torch.empty(
            ma.attention_scratch_bytes(g, "full", "prefill", total_tokens), dtype=torch.uint8, device=device
        )
        out_pre = torch.empty((total_tokens, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=device)
        attn_pre_bms.launch(q_bms, cache_bms, positions, table, out_pre, scratch_pre, scalars=(total_tokens, 0))
        torch.cuda.synchronize()

        oracle_dec = _torch_bms_attention_oracle(
            eval_q, cache_bms, table, eval_pos,
            kv_heads=kv_heads, k_dim=g.qk_head_dim, v_dim=g.v_head_dim,
            kv_format=kv_format, softmax_scale=g.softmax_scale,
        )
        oracle_pre = _torch_bms_attention_oracle(
            q_bms, cache_bms, table, positions,
            kv_heads=kv_heads, k_dim=g.qk_head_dim, v_dim=g.v_head_dim,
            kv_format=kv_format, softmax_scale=g.softmax_scale,
        )
        _assert_close_to_oracle(out_dec, oracle_dec, label=f"mimo {geom_tag} dec {kv_format}")
        _assert_close_to_oracle(out_pre, oracle_pre, label=f"mimo {geom_tag} prefill {kv_format}")

    # Smoke-test compile_mimo_producer_aot (BF16 + fp8_only decode) with BMS!
    g = MIMO_V2_FLASH
    kv_heads = g.kv_heads("full")
    channels = integer_bms_channels(integer_record_layout(kv_heads, g.qk_head_dim, g.v_head_dim, kv_format))
    stride = ma.page_stride_bytes(g, "full", kv_format)
    prod = ma.compile_mimo_producer_aot(g, kind="full", max_rows=64, kv=kv_format)
    prod_w8 = ma.compile_mimo_producer_aot(g, kind="full", max_rows=64, fp8_only="decode", kv=kv_format)
    x = torch.randn((4, g.hidden), dtype=torch.bfloat16, device=device) * 0.25
    w_qkv = torch.randn((g.qkv_width("full"), g.hidden), dtype=torch.bfloat16, device=device) * 0.05
    cos_sin = _make_mimo_cos_sin(16, g.rope_theta("full"), device=device)
    pos4 = torch.arange(4, dtype=torch.int64, device=device)
    p_cache = torch.full((2, stride), 0xA5, dtype=torch.uint8, device=device)
    p_stage = torch.zeros((2, 64, channels), dtype=torch.bfloat16, device=device)
    p_lr = torch.zeros((4, channels), dtype=torch.bfloat16, device=device)
    p_q = torch.empty((4, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=device)
    p_scratch = torch.empty(prod.scratch_bytes(4)["scratch"], dtype=torch.uint8, device=device)
    prod.launch(
        x, pos4, pos4, cos_sin, w_qkv, p_cache, p_q, p_scratch,
        p_stage, torch.zeros((4,), dtype=torch.int32, device=device), p_lr,
        scalars=(4, 64 * channels, channels),
    )
    torch.cuda.synchronize()
    assert torch.isfinite(p_q).all() and torch.count_nonzero(p_q) > 0
    assert torch.equal(p_lr, p_stage[0, :4])

    w_fp8 = torch.randn((g.qkv_width("full"), g.hidden), device=device).clamp(-2, 2).to(torch.float8_e4m3fn)
    w_scale = torch.full((g.qkv_width("full"), g.hidden // 128), 0.05, dtype=torch.float32, device=device)
    w8_scratch = torch.empty(prod_w8.scratch_bytes(4)["scratch"], dtype=torch.uint8, device=device)
    prod_w8.launch(
        x, pos4, pos4, cos_sin, w_fp8, w_scale, p_cache, p_q, w8_scratch,
        p_stage, torch.zeros((4,), dtype=torch.int32, device=device), p_lr,
        scalars=(4, 16, 64 * channels, channels),
    )
    torch.cuda.synchronize()
    assert torch.isfinite(p_q).all() and torch.count_nonzero(p_q) > 0
    assert torch.equal(p_lr, p_stage[0, :4])


# ---------------------------------------------------------------------------
# 5. Review #1152 I2 Option (a) Mixed Prefill Launch + OOB Sealer Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["qwen_dense", "lfm3", "mimo"])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_option_a_mixed_prefill_launch_rows_and_oob_guard(family: str, kv_format: str) -> None:
    """Option (a) contract (BmsLaunchRows):
      - Step 1: leading 40 tokens populate open page 2 in persistent staging slot 0 (launch_rows=None)
      - Step 2 (mixed prefill of 170 tokens):
          * rows [0..24): finish page 2 (in_page 40..63), staging_slots=0
          * rows [24..88): complete interior page 5, staging_slots=-1 (must NOT touch staging!)
          * rows [88..152): complete interior page 1, staging_slots=-1 (must NOT touch staging!)
          * rows [152..170): trailing open page 4 (in_page 0..17), staging_slots=1
      - Seal page 2 from persistent staging[0], seal pages 5 & 1 directly from launch_rows via
        compile_gqa_bms_seal_launch_rows_aot (also testing OOB page_id == num_pages & -1 skip!),
        leave page 4 open, and assert full attention matches Torch oracle!
    """
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.integration.cuteafd import (
        MIMO_V2_FLASH, QWEN38_27B, gqa_bms_seal, lfm3, mimo_attention as ma, qwen_dense,
    )

    device = torch.device("cuda")
    torch.manual_seed(41250)

    if family == "qwen_dense":
        g = QWEN38_27B
        kv_heads, k_dim, v_dim = g.kv_heads, 256, 256
        stride = g.kv_page_stride_bytes(kv_format)
        softmax_scale = g.softmax_scale
    elif family == "lfm3":
        kv_heads, k_dim, v_dim = 4, 128, 128
        stride = lfm3._gqa_bms_page(kv_heads, kv_format).page_stride_bytes
        softmax_scale = 128.0 ** -0.5
    else:
        g = MIMO_V2_FLASH
        kv_heads, k_dim, v_dim = g.kv_heads("full"), g.qk_head_dim, g.v_head_dim
        stride = ma.page_stride_bytes(g, "full", kv_format)
        softmax_scale = g.softmax_scale

    channels = integer_bms_channels(integer_record_layout(kv_heads, k_dim, v_dim, kv_format))
    num_pages = 6
    page_seq = [2, 5, 1, 4]  # 210 tokens total: 40 + (24 + 64 + 64 + 18)
    total_tokens = 210
    all_slots = torch.tensor(
        [page_seq[t // 64] * 64 + (t % 64) for t in range(total_tokens)],
        dtype=torch.int64,
        device=device,
    )

    # Persistent staging has ONLY 2 slots (proving interior pages never need persistent slots!).
    staging = torch.full((2, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    # Allocate num_pages + 1 so we can verify sentinel page `num_pages` stays untouched on OOB page_id!
    cache_backing = torch.full((num_pages + 1, stride), 0xA5, dtype=torch.uint8, device=device)
    cache = cache_backing[:num_pages]
    oob_sentinel = cache_backing[num_pages].clone()

    seal_stage = gqa_bms_seal.compile_gqa_bms_seal_aot(
        kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )
    seal_lr = gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot(
        kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )

    # Step 2 staging_slots: [0]*24 + [-1]*128 + [1]*18
    step2_rows = total_tokens - 40  # 170
    st1 = torch.zeros((40,), dtype=torch.int32, device=device)
    st2 = torch.tensor([0] * 24 + [-1] * 128 + [1] * 18, dtype=torch.int32, device=device)
    launch_rows = torch.full((step2_rows, channels), float("nan"), dtype=torch.bfloat16, device=device)

    if family == "qwen_dense":
        post = qwen_dense.compile_qwen_dense_post_aot(g, max_rows=256, kv_format=kv_format)
        attn = qwen_dense.compile_qwen_dense_full_gqa_aot(g, max_rows=1024, kv_format=kv_format)
        proj = _make_biased((total_tokens, g.attn_in_width), device=device, seed=61)
        qn = (torch.randn(256, device=device) * 0.1).bfloat16()
        kn = (torch.randn(256, device=device) * 0.1).bfloat16()
        rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
        q_all = torch.empty((total_tokens, g.heads, 256), dtype=torch.bfloat16, device=device)
        gate_all = torch.empty((total_tokens, g.heads * 256), dtype=torch.bfloat16, device=device)
        # Step 1: decode/prefix with launch_rows_stride=0 (zero deref of launch_rows=None!)
        post.launch(
            proj[:40], qn, kn, rope[:40], all_slots[:40], cache, q_all[:40], gate_all[:40],
            staging, st1, None, scalars=(40, 64 * channels, 0),
        )
        # Step 2: mixed prefill chunk writing both staging (for leading/trailing) & launch_rows!
        post.launch(
            proj[40:], qn, kn, rope[40:], all_slots[40:], cache, q_all[40:], gate_all[40:],
            staging, st2, launch_rows, scalars=(step2_rows, 64 * channels, channels),
        )
    elif family == "lfm3":
        heads = 4 * kv_heads
        in_width = (heads + 2 * kv_heads) * 128 + heads
        post = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=kv_format, active_pairs=32, with_gate=True)
        attn = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=kv_format, max_rows=64)
        qkvg = _make_biased((total_tokens, in_width), device=device, seed=62)
        qw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
        kw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
        cos, sin = _make_lfm3_cos_sin(total_tokens + 16, device=device)
        pos_all = torch.arange(total_tokens, dtype=torch.int64, device=device)
        q_all = torch.empty((total_tokens, heads, 128), dtype=torch.bfloat16, device=device)
        gate_all = torch.empty((total_tokens, heads), dtype=torch.bfloat16, device=device)
        post.launch(
            qkvg[:40], qw, kw, cos, sin, pos_all[:40], all_slots[:40], q_all[:40], cache, gate_all[:40],
            staging, st1, None, scalars=(40, 64 * channels, 0),
        )
        post.launch(
            qkvg[40:], qw, kw, cos, sin, pos_all[40:], all_slots[40:], q_all[40:], cache, gate_all[40:],
            staging, st2, launch_rows, scalars=(step2_rows, 64 * channels, channels),
        )
    else:
        post = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=256, kv=kv_format)
        attn = ma.compile_mimo_attention_aot(g, kind="full", route="prefill", max_rows=1024, kv=kv_format)
        qkv = _make_biased((total_tokens, g.qkv_width("full")), device=device, seed=63)
        cos_sin = _make_mimo_cos_sin(total_tokens + 16, g.rope_theta("full"), device=device)
        pos_all = torch.arange(total_tokens, dtype=torch.int64, device=device)
        q_all = torch.empty((total_tokens, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=device)
        gate_all = None
        post.launch(
            qkv[:40], pos_all[:40], cos_sin, all_slots[:40], q_all[:40], cache,
            staging, st1, None, scalars=(40, 64 * channels, 0),
        )
        post.launch(
            qkv[40:], pos_all[40:], cos_sin, all_slots[40:], q_all[40:], cache,
            staging, st2, launch_rows, scalars=(step2_rows, 64 * channels, channels),
        )

    torch.cuda.synchronize()
    # Verify trailing staging[1, 18:] was NEVER touched by staging_slots=-1 interior rows!
    assert torch.isnan(staging[1, 18:]).all(), f"{family}/{kv_format}: interior rows leaked into staging!"
    assert torch.isfinite(staging[0]).all() and torch.isfinite(staging[1, :18]).all()
    assert torch.isfinite(launch_rows).all()

    # Seal leading completed page 2 from persistent staging[0].
    seal_stage.launch(
        staging, cache,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([2], dtype=torch.int32, device=device),
        scalars=(64 * channels, num_pages, 1),
    )
    # Seal interior pages 5 & 1 directly from launch_rows + include OOB page_id=num_pages and -1!
    seal_lr.launch(
        launch_rows, cache,
        torch.tensor([24, 88, 24, 88], dtype=torch.int32, device=device),
        torch.tensor([5, 1, num_pages, -1], dtype=torch.int32, device=device),
        scalars=(num_pages, 4),
    )
    torch.cuda.synchronize()
    assert torch.equal(cache_backing[num_pages], oob_sentinel), "OOB page_id corrupted past num_pages!"

    # Verify attention over all 3 sealed pages (2, 5, 1) + open trailing page (4)!
    table = torch.tensor([page_seq], dtype=torch.int32, device=device)
    eval_pos = torch.tensor([39, 63, 64, 127, 128, 191, 192, 209], dtype=torch.int64, device=device)
    eval_q = q_all[eval_pos].contiguous()
    if family == "qwen_dense":
        out = torch.empty((total_tokens, g.heads, 256), dtype=torch.bfloat16, device=device)
        scratch = torch.empty(qwen_dense.full_attention_scratch_bytes(g, total_tokens, 32), dtype=torch.uint8, device=device)
        attn.launch(q_all, cache, torch.arange(total_tokens, dtype=torch.int64, device=device), table, out, scratch,
                    scalars=(total_tokens, 0, 1))
        torch.cuda.synchronize()
        out_eval = out[eval_pos]
        oracle_gate = None
    elif family == "lfm3":
        out_eval = torch.empty((len(eval_pos), 4 * kv_heads, 128), dtype=torch.bfloat16, device=device)
        scratch = torch.empty(attn.scratch_bytes(len(eval_pos))["scratch"], dtype=torch.uint8, device=device)
        eval_gate = gate_all[eval_pos].contiguous()
        attn.launch(eval_q, cache, eval_pos, table, eval_gate, out_eval, scratch, scalars=(len(eval_pos), 0, 4))
        torch.cuda.synchronize()
        oracle_gate = eval_gate
    else:
        out = torch.empty((total_tokens, g.heads, g.v_head_dim), dtype=torch.bfloat16, device=device)
        scratch = torch.empty(ma.attention_scratch_bytes(g, "full", "prefill", total_tokens), dtype=torch.uint8, device=device)
        attn.launch(q_all, cache, torch.arange(total_tokens, dtype=torch.int64, device=device), table, out, scratch,
                    scalars=(total_tokens, 0))
        torch.cuda.synchronize()
        out_eval = out[eval_pos]
        oracle_gate = None

    oracle = _torch_bms_attention_oracle(
        eval_q, cache, table, eval_pos,
        kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim,
        kv_format=kv_format, softmax_scale=softmax_scale, gate=oracle_gate,
    )
    _assert_close_to_oracle(out_eval, oracle, label=f"option_a {family} {kv_format}")


# ---------------------------------------------------------------------------
# 6. Review #1152 I1 Negative (Unsplit Clobber) vs Positive (Split + Seal)
# ---------------------------------------------------------------------------


def test_i1_page_crossing_single_staging_slot_negative_vs_split_seal() -> None:
    """I1 contract test: writing two distinct pages to the same staging_slot before sealing
    clobbers staging[0, 0..in_page] (negative), whereas splitting at the 64-token boundary
    and sealing between chunks matches the Torch oracle bit-for-bit (positive)."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.attention._shared.kv_int_quant import seal_gqa_bms_page_torch
    from b12x.integration.cuteafd import MIMO_V2_FLASH, gqa_bms_seal, mimo_attention as ma

    g = MIMO_V2_FLASH
    fmt = "i4m"
    device = torch.device("cuda")
    torch.manual_seed(11521)
    kv_heads = g.kv_heads("full")
    rec_layout = integer_record_layout(kv_heads, g.qk_head_dim, g.v_head_dim, fmt)
    channels = integer_bms_channels(rec_layout)
    stride = ma.page_stride_bytes(g, "full", fmt)

    post = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=128, kv=fmt)
    seal = gqa_bms_seal.compile_gqa_bms_seal_aot(
        kv_heads=kv_heads, k_dim=g.qk_head_dim, v_dim=g.v_head_dim, kv_format=fmt
    )

    # 80 tokens: page 0 (0..63) + page 1 (64..79), starting after 56 tokens already in page 0.
    total_tokens = 80
    qkv = _make_biased((total_tokens, g.qkv_width("full")), device=device, seed=91)
    cos_sin = _make_mimo_cos_sin(total_tokens + 8, g.rope_theta("full"), device=device)
    positions = torch.arange(total_tokens, dtype=torch.int64, device=device)
    slots = positions.clone()
    st_zero = torch.zeros((total_tokens,), dtype=torch.int32, device=device)

    # Positive path: split at boundary (0..56 -> 56..64 -> seal page 0 -> 64..80 into staging[0])
    cache_ok = torch.full((2, stride), 0xA5, dtype=torch.uint8, device=device)
    stage_ok = torch.zeros((1, 64, channels), dtype=torch.bfloat16, device=device)
    q_ok = torch.empty((total_tokens, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=device)
    post.launch(qkv[:56], positions[:56], cos_sin, slots[:56], q_ok[:56], cache_ok,
                stage_ok, st_zero[:56], None, scalars=(56, 64 * channels, 0))
    post.launch(qkv[56:64], positions[56:64], cos_sin, slots[56:64], q_ok[56:64], cache_ok,
                stage_ok, st_zero[56:64], None, scalars=(8, 64 * channels, 0))
    # Capture clean page-0 BF16 K/V for exact Torch seal comparison:
    k_p0 = stage_ok[0, :, : kv_heads * g.qk_head_dim].reshape(64, kv_heads, g.qk_head_dim).clone()
    v_p0 = stage_ok[0, :, kv_heads * g.qk_head_dim :].reshape(64, kv_heads, g.v_head_dim).clone()
    seal.launch(stage_ok, cache_ok, torch.tensor([0], dtype=torch.int32, device=device),
                torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * channels, 2, 1))
    post.launch(qkv[64:80], positions[64:80], cos_sin, slots[64:80], q_ok[64:80], cache_ok,
                stage_ok, st_zero[64:80], None, scalars=(16, 64 * channels, 0))
    torch.cuda.synchronize()
    expected_p0 = seal_gqa_bms_page_torch(k_p0, v_p0, rec_layout, page_rows=64)
    assert torch.equal(cache_ok[0], expected_p0), "Split+seal positive path must match Torch seal bit-for-bit!"

    # Negative path: unsplit 24-token chunk (56..80) sharing staging_slot=0 clobbers rows 0..15 before seal!
    cache_bad = torch.full((2, stride), 0xA5, dtype=torch.uint8, device=device)
    stage_bad = torch.zeros((1, 64, channels), dtype=torch.bfloat16, device=device)
    q_bad = torch.empty_like(q_ok)
    post.launch(qkv[:56], positions[:56], cos_sin, slots[:56], q_bad[:56], cache_bad,
                stage_bad, st_zero[:56], None, scalars=(56, 64 * channels, 0))
    post.launch(qkv[56:80], positions[56:80], cos_sin, slots[56:80], q_bad[56:80], cache_bad,
                stage_bad, st_zero[56:80], None, scalars=(24, 64 * channels, 0))
    seal.launch(stage_bad, cache_bad, torch.tensor([0], dtype=torch.int32, device=device),
                torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * channels, 2, 1))
    torch.cuda.synchronize()
    assert not torch.equal(cache_bad[0], expected_p0), (
        "Expected unsplit cross-page write into one staging_slot to clobber page 0!"
    )


# ---------------------------------------------------------------------------
# 7. Big-PID Int64 Pool-Tail Test (> 4 GiB pool with poisoned lower pool)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["qwen_dense", "lfm3", "mimo"])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_mimo_gqa_bms_big_pid_int64_over_4gib(family: str, kv_format: str) -> None:
    """Allocate a > 4.2 GiB BMS KV pool, poison low pages, park live pages past 2^32 bytes,
    and verify writer + sealer + reader (sealed + open) match Torch oracle with Int64 addressing."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.integration.cuteafd import (
        MIMO_V2_FLASH, QWEN38_27B, gqa_bms_seal, lfm3, mimo_attention as ma, qwen_dense,
    )

    device = torch.device("cuda")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    target_bytes = 4_400_000_000  # > 2^32 (4,294,967,296 B) -> catches BOTH signed & unsigned 32-bit overflow!
    if free_bytes < target_bytes + 800_000_000:
        pytest.skip(f"need ~5.2 GiB free VRAM for >4 GiB big-pid test, have {free_bytes / 1e9:.2f} GiB")

    torch.manual_seed(41299)
    if family == "qwen_dense":
        g = QWEN38_27B
        kv_heads, k_dim, v_dim = g.kv_heads, 256, 256
        stride = g.kv_page_stride_bytes(kv_format)
        softmax_scale = g.softmax_scale
    elif family == "lfm3":
        kv_heads, k_dim, v_dim = 4, 128, 128
        stride = lfm3._gqa_bms_page(kv_heads, kv_format).page_stride_bytes
        softmax_scale = 128.0 ** -0.5
    else:
        g = MIMO_V2_FLASH
        kv_heads, k_dim, v_dim = g.kv_heads("full"), g.qk_head_dim, g.v_head_dim
        stride = ma.page_stride_bytes(g, "full", kv_format)
        softmax_scale = g.softmax_scale

    channels = integer_bms_channels(integer_record_layout(kv_heads, k_dim, v_dim, kv_format))
    num_pages = (target_bytes // stride) + 4
    p0, p1 = num_pages - 3, num_pages - 1  # BOTH > 2^32 bytes!
    assert p0 * stride > (1 << 32), f"expected p0*stride > 4 GiB, got {p0 * stride}"

    pool = torch.empty((num_pages, stride), dtype=torch.uint8, device=device)
    try:
        # Poison the first 8 pages (where 32-bit wrap-around would land) + live tail pages.
        pool[:8].fill_(0xFF)
        pool[p0].fill_(0xA5)
        pool[p1].fill_(0xA5)
        low_snapshot = pool[:8].clone()

        total_tokens = 85  # 64 tokens in p0 (sealed) + 21 tokens in p1 (open)
        slots = torch.tensor(
            [p0 * 64 + t for t in range(64)] + [p1 * 64 + t for t in range(21)],
            dtype=torch.int64,
            device=device,
        )
        st_slots = torch.tensor([0] * 64 + [1] * 21, dtype=torch.int32, device=device)
        staging = torch.zeros((2, 64, channels), dtype=torch.bfloat16, device=device)
        launch_rows = torch.zeros((total_tokens, channels), dtype=torch.bfloat16, device=device)
        seal_lr = gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot(
            kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
        )

        eval_pos = torch.tensor([0, 31, 63, 64, 84], dtype=torch.int64, device=device)
        table = torch.tensor([[p0, p1]], dtype=torch.int32, device=device)

        if family == "qwen_dense":
            post = qwen_dense.compile_qwen_dense_post_aot(g, max_rows=128, kv_format=kv_format)
            attn = qwen_dense.compile_qwen_dense_full_gqa_aot(g, max_rows=64, kv_format=kv_format)
            proj = _make_biased((total_tokens, g.attn_in_width), device=device, seed=71)
            qn = (torch.randn(256, device=device) * 0.1).bfloat16()
            kn = (torch.randn(256, device=device) * 0.1).bfloat16()
            rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
            q_all = torch.empty((total_tokens, g.heads, 256), dtype=torch.bfloat16, device=device)
            gate_all = torch.empty((total_tokens, g.heads * 256), dtype=torch.bfloat16, device=device)
            post.launch(proj, qn, kn, rope, slots, pool, q_all, gate_all,
                        staging, st_slots, launch_rows, scalars=(total_tokens, 64 * channels, channels))
            seal_lr.launch(launch_rows, pool, torch.tensor([0], dtype=torch.int32, device=device),
                           torch.tensor([p0], dtype=torch.int32, device=device), scalars=(num_pages, 1))
            eval_q = q_all[eval_pos].contiguous()
            out = torch.empty((len(eval_pos), g.heads, 256), dtype=torch.bfloat16, device=device)
            scratch = torch.empty(qwen_dense.full_attention_scratch_bytes(g, len(eval_pos), 32), dtype=torch.uint8, device=device)
            attn.launch(eval_q, pool, eval_pos, table, out, scratch, scalars=(len(eval_pos), 0, 2))
            oracle_gate = None
        elif family == "lfm3":
            heads = 4 * kv_heads
            in_width = (heads + 2 * kv_heads) * 128 + heads
            post = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=kv_format, active_pairs=32, with_gate=True)
            attn = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=kv_format, max_rows=64)
            qkvg = _make_biased((total_tokens, in_width), device=device, seed=72)
            qw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
            kw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
            cos, sin = _make_lfm3_cos_sin(total_tokens + 8, device=device)
            pos_all = torch.arange(total_tokens, dtype=torch.int64, device=device)
            q_all = torch.empty((total_tokens, heads, 128), dtype=torch.bfloat16, device=device)
            gate_all = torch.empty((total_tokens, heads), dtype=torch.bfloat16, device=device)
            post.launch(qkvg, qw, kw, cos, sin, pos_all, slots, q_all, pool, gate_all,
                        staging, st_slots, launch_rows, scalars=(total_tokens, 64 * channels, channels))
            seal_lr.launch(launch_rows, pool, torch.tensor([0], dtype=torch.int32, device=device),
                           torch.tensor([p0], dtype=torch.int32, device=device), scalars=(num_pages, 1))
            eval_q = q_all[eval_pos].contiguous()
            oracle_gate = gate_all[eval_pos].contiguous()
            out = torch.empty((len(eval_pos), heads, 128), dtype=torch.bfloat16, device=device)
            scratch = torch.empty(attn.scratch_bytes(len(eval_pos))["scratch"], dtype=torch.uint8, device=device)
            attn.launch(eval_q, pool, eval_pos, table, oracle_gate, out, scratch, scalars=(len(eval_pos), 0, 2))
        else:
            post = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=128, kv=kv_format)
            attn = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv_format)
            qkv = _make_biased((total_tokens, g.qkv_width("full")), device=device, seed=73)
            cos_sin = _make_mimo_cos_sin(total_tokens + 8, g.rope_theta("full"), device=device)
            pos_all = torch.arange(total_tokens, dtype=torch.int64, device=device)
            q_all = torch.empty((total_tokens, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=device)
            post.launch(qkv, pos_all, cos_sin, slots, q_all, pool,
                        staging, st_slots, launch_rows, scalars=(total_tokens, 64 * channels, channels))
            seal_lr.launch(launch_rows, pool, torch.tensor([0], dtype=torch.int32, device=device),
                           torch.tensor([p0], dtype=torch.int32, device=device), scalars=(num_pages, 1))
            eval_q = q_all[eval_pos].contiguous()
            out = torch.empty((len(eval_pos), g.heads, g.v_head_dim), dtype=torch.bfloat16, device=device)
            scratch = torch.empty(ma.attention_scratch_bytes(g, "full", "decode", len(eval_pos)), dtype=torch.uint8, device=device)
            attn.launch(eval_q, pool, eval_pos, table, out, scratch, scalars=(len(eval_pos), 0, 2))
            oracle_gate = None

        torch.cuda.synchronize()
        assert torch.equal(pool[:8], low_snapshot), f"{family}/{kv_format}: lower pool corrupted!"
        small_pages = torch.stack([pool[p0], pool[p1]], dim=0)
        oracle = _torch_bms_attention_oracle(
            eval_q, small_pages, torch.tensor([[0, 1]], dtype=torch.int32, device=device), eval_pos,
            kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim,
            kv_format=kv_format, softmax_scale=softmax_scale, gate=oracle_gate,
        )
        _assert_close_to_oracle(out, oracle, label=f"big_pid {family} {kv_format}")
    finally:
        del pool
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 8. Strict spec == decode Bitwise Invariance (rows=1..64) + CUDA Graph Replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["qwen_dense", "qwen_dense_row_splits", "lfm3_gated", "mimo"])
@pytest.mark.parametrize("kv_format", BMS_FORMATS)
def test_mimo_gqa_bms_spec_eq_decode_and_cuda_graph(family: str, kv_format: str) -> None:
    """Prove strict spec == decode bitwise invariance for rows = 1, 2, 4, 8, 16, 32, 64 under
    kernel_resolution_guard + CUDA graph capture/replay == eager with 0 replay allocations
    across live page-seal transitions."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_record_layout
    from b12x.integration.cuteafd import (
        MIMO_V2_FLASH, QWEN38_27B, gqa_bms_seal, lfm3, mimo_attention as ma, qwen_dense,
    )

    device = torch.device("cuda")
    torch.manual_seed(41288)
    num_pages = 4
    total_tokens = num_pages * 64  # 256 tokens

    if family in ("qwen_dense", "qwen_dense_row_splits"):
        g = QWEN38_27B
        kv_heads, heads, k_dim, v_dim = g.kv_heads, g.heads, 256, 256
        stride = g.kv_page_stride_bytes(kv_format)
        channels = integer_bms_channels(integer_record_layout(kv_heads, k_dim, v_dim, kv_format))
        post_prog = qwen_dense.compile_qwen_dense_post_aot(g, max_rows=total_tokens, kv_format=kv_format)
        attn_prog = qwen_dense.compile_qwen_dense_full_gqa_aot(
            g, max_rows=64, kv_format=kv_format,
            split_chunk=64 if family == "qwen_dense_row_splits" else 0,
        )
        attn_live = None
        seal_prog = gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=kv_heads, head_dim=256, kv_format=kv_format)
        scratch = torch.empty(qwen_dense.full_attention_scratch_bytes(g, 64, 32), dtype=torch.uint8, device=device)
    elif family == "lfm3_gated":
        kv_heads, heads, k_dim, v_dim = 4, 16, 128, 128
        stride = lfm3._gqa_bms_page(kv_heads, kv_format).page_stride_bytes
        channels = integer_bms_channels(integer_record_layout(kv_heads, k_dim, v_dim, kv_format))
        post_prog = lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=kv_format, active_pairs=32, with_gate=True)
        attn_prog = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=kv_format, max_rows=256)
        attn_live = lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=kv_format, max_rows=256, live_rows=True)
        seal_prog = gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=kv_heads, head_dim=128, kv_format=kv_format)
        scratch = torch.empty(attn_prog.scratch_bytes(256)["scratch"], dtype=torch.uint8, device=device)
    else:
        g = MIMO_V2_FLASH
        kv_heads, heads, k_dim, v_dim = g.kv_heads("full"), g.heads, g.qk_head_dim, g.v_head_dim
        stride = ma.page_stride_bytes(g, "full", kv_format)
        channels = integer_bms_channels(integer_record_layout(kv_heads, k_dim, v_dim, kv_format))
        post_prog = ma.compile_mimo_qkv_post_aot(g, kind="full", max_rows=total_tokens, kv=kv_format)
        attn_prog = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv_format)
        attn_live = ma.compile_mimo_attention_aot(g, kind="full", route="decode", max_rows=64, kv=kv_format, live_rows=True)
        seal_prog = gqa_bms_seal.compile_gqa_bms_seal_aot(
            kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
        )
        scratch = torch.empty(ma.attention_scratch_bytes(g, "full", "decode", 64), dtype=torch.uint8, device=device)

    cache = torch.full((num_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    staging = torch.zeros((num_pages, 64, channels), dtype=torch.bfloat16, device=device)
    kv_slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    stage_slots = torch.cat([torch.full((64,), p, dtype=torch.int32, device=device) for p in range(num_pages)])
    queries = torch.randn((64, heads, k_dim), dtype=torch.bfloat16, device=device)
    positions = torch.arange(192, 256, dtype=torch.int64, device=device)
    table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    out = torch.empty((64, heads, v_dim), dtype=torch.bfloat16, device=device)
    d_live = torch.tensor([64], dtype=torch.int32, device=device)
    gate_q = torch.randn((64, heads), dtype=torch.bfloat16, device=device) if family == "lfm3_gated" else None

    def _run_attn(width: int, dst: torch.Tensor) -> None:
        if family == "lfm3_gated":
            attn_prog.launch(queries[:width], cache, positions[:width], table, gate_q[:width], dst, scratch,
                             scalars=(width, 0, 4))
        else:
            attn_prog.launch(queries[:width], cache, positions[:width], table, dst, scratch,
                             scalars=(width, 0, 4))

    def _run_graph_body() -> None:
        if attn_live is not None:
            if family == "lfm3_gated":
                attn_live.launch(queries, cache, positions, table, gate_q, out, scratch, d_live,
                                 scalars=(64, 0, 4))
            else:
                attn_live.launch(queries, cache, positions, table, out, scratch, d_live,
                                 scalars=(64, 0, 4))
        else:
            attn_prog.launch(queries, cache, positions, table, out, scratch, scalars=(64, 0, 4))

    # Populate all 4 pages as open inside frozen kernel resolution guard!
    with kernel_resolution_guard(f"{family}/{kv_format} spec==decode & graphs"):
        if family in ("qwen_dense", "qwen_dense_row_splits"):
            proj = _make_biased((total_tokens, g.attn_in_width), device=device, seed=81)
            qn = (torch.randn(256, device=device) * 0.1).bfloat16()
            kn = (torch.randn(256, device=device) * 0.1).bfloat16()
            rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
            q_tmp = torch.empty((total_tokens, heads, 256), dtype=torch.bfloat16, device=device)
            g_tmp = torch.empty((total_tokens, heads * 256), dtype=torch.bfloat16, device=device)
            post_prog.launch(proj, qn, kn, rope, kv_slots, cache, q_tmp, g_tmp,
                             staging, stage_slots, None, scalars=(total_tokens, 64 * channels, 0))
        elif family == "lfm3_gated":
            in_w = (heads + 2 * kv_heads) * 128 + heads
            qkvg = _make_biased((total_tokens, in_w), device=device, seed=82)
            qw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
            kw = (torch.randn(128, device=device) * 0.2 + 1.0).bfloat16()
            cos, sin = _make_lfm3_cos_sin(total_tokens + 8, device=device)
            q_tmp = torch.empty((total_tokens, heads, 128), dtype=torch.bfloat16, device=device)
            g_tmp = torch.empty((total_tokens, heads), dtype=torch.bfloat16, device=device)
            post_prog.launch(qkvg, qw, kw, cos, sin, kv_slots, kv_slots, q_tmp, cache, g_tmp,
                             staging, stage_slots, None, scalars=(total_tokens, 64 * channels, 0))
        else:
            qkv = _make_biased((total_tokens, g.qkv_width("full")), device=device, seed=83)
            cos_sin = _make_mimo_cos_sin(total_tokens + 8, g.rope_theta("full"), device=device)
            q_tmp = torch.empty((total_tokens, heads, k_dim), dtype=torch.bfloat16, device=device)
            post_prog.launch(qkv, kv_slots, cos_sin, kv_slots, q_tmp, cache,
                             staging, stage_slots, None, scalars=(total_tokens, 64 * channels, 0))
        torch.cuda.synchronize()

        # Warm up once on stream before graph capture, then capture BEFORE sealing pages 0, 1, 2!
        _run_graph_body()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_graph_body()

        # Replay SAME graph across 3 consecutive page seals (pages 0, 1, 2), leaving page 3 open!
        for seal_page in range(3):
            seal_prog.launch(
                staging, cache,
                torch.tensor([seal_page], dtype=torch.int32, device=device),
                torch.tensor([seal_page], dtype=torch.int32, device=device),
                scalars=(64 * channels, num_pages, 1),
            )
            torch.cuda.synchronize()
            d_live.fill_(64)
            out.fill_(float("nan"))
            alloc = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc
            graph_out = out.clone()

            eager_out = torch.empty_like(out)
            _run_attn(64, eager_out)
            torch.cuda.synchronize()
            assert torch.equal(graph_out, eager_out), f"{family}/{kv_format}: graph != eager at seal={seal_page}"

        # Strict spec == decode bitwise invariance across rows = 1, 2, 4, 8, 16, 32, 64!
        decode_ref = torch.empty_like(out)
        for r in range(64):
            dst_r = decode_ref[r : r + 1]
            if family == "lfm3_gated":
                attn_prog.launch(queries[r : r + 1], cache, positions[r : r + 1], table, gate_q[r : r + 1],
                                 dst_r, scratch, scalars=(1, 0, 4))
            else:
                attn_prog.launch(queries[r : r + 1], cache, positions[r : r + 1], table,
                                 dst_r, scratch, scalars=(1, 0, 4))
        torch.cuda.synchronize()
        assert torch.isfinite(decode_ref).all() and torch.count_nonzero(decode_ref) > 0

        for width in (1, 2, 4, 8, 16, 32, 64):
            out.fill_(float("nan"))
            _run_attn(width, out[:width])
            torch.cuda.synchronize()
            assert torch.equal(out[:width], decode_ref[:width]), (
                f"{family}/{kv_format}: spec == decode mismatch at rows={width}"
            )
            if attn_live is not None:
                d_live.fill_(width)
                out.fill_(float("nan"))
                alloc = torch.cuda.memory_allocated()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == alloc
                assert torch.equal(out[:width], decode_ref[:width])
                if width < 64:
                    assert torch.isnan(out[width:]).all()
