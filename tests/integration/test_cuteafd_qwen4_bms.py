"""Qwen4 / Qwen4-MoE BMS (``sealkv_i4``) AOT writer, shared GQA sealers, and selected-position GQA.

Covers:
  - CPU contracts, #411 shared vector page layouts, fail-closed guards (i4mr/i8:i4mr,
    dense Qwen non-BMS guards, decode max_rows <= 64, pre-AOT SMEM guard, qwen4moe_core
    backwards-compatible 46-entry default vs 56-entry include_bms=True, N3 host stride
    alignment guards, offline SM120/SM121 AOT export)
  - Shared AotProgram GQA BMS sealers (staging, packed BmsLaunchRows, separate K/V) + open
    packer across all B5 GQA geometries: (2, 256), (4, 256), (4, 128), (8, 128), MiMo
    (4, 192|128), planar (4, 128|0), plus N1 byte-for-byte parity vs #403 kv_int_quant.py
    and N2 OOB page_id >= num_pages safe-skip proof
  - I1 cold-replay / multi-row page-crossing staging hazard negative proof AND split-and-seal
    positive proof reusing a single staging slot
  - I2 Option (a) mixed-prefill E2E test (37 prefix + 160 prefill across P0/P1/P2 sealed + P3
    open + decode completion) using strictly 1 persistent staging slot + reusable BmsLaunchRows
  - End-to-end Qwen4AttnPost open write -> AotProgram 64-token seal -> qwen4_sparse_gqa
    decode/verify/prefill (i4m & i8:i4m) vs Torch oracle + G3 bitwise K1 parity on open pages
  - Big-PID Int64 (> 4 GiB page pool tail with poisoned lower pool) across writer, sealer, attention
  - Strict spec == decode bitwise invariance across rows = 1, 2, 4, 8, 16, 32, 64 under frozen
    kernel resolution + CUDA graph capture/replay across 3 page-seal boundaries
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from ..conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_411 = ROOT / "tests/attention/fixtures/bms-sealkv-i4-vectors.json"
BMS_FORMATS = ("i4m", "i8:i4m")


def _make_biased_proj(
    rows: int,
    width: int,
    *,
    device: torch.device,
    seed: int = 101,
    include_adversarial: bool = False,
) -> torch.Tensor:
    """Create BF16 attention in-projection rows with realistic persistent channel bias."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    channel_bias = torch.randn((1, width), generator=gen, device=device, dtype=torch.float32) * 2.2
    token_noise = torch.randn((rows, width), generator=gen, device=device, dtype=torch.float32) * 0.35
    num_blk = (rows + 15) // 16
    blk_drift = torch.randn((num_blk, 1, width), generator=gen, device=device, dtype=torch.float32) * 0.7
    blk_drift = blk_drift.expand(num_blk, 16, width).reshape(num_blk * 16, width)[:rows]
    proj = (channel_bias + blk_drift + token_noise).to(torch.bfloat16).contiguous()
    if include_adversarial and rows >= 64:
        # Exercise zero rows, -0.0, and large values in the V slice too.
        proj[32:48].zero_()
        proj[19, -256:] = -0.0
    return proj


def _make_adversarial_kv(
    num_tokens: int,
    kv_heads: int,
    k_dim: int,
    v_dim: int,
    *,
    device: torch.device,
    seed: int = 777,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def _plane(dim: int, shift: float) -> torch.Tensor:
        mu = torch.randn((1, kv_heads, dim), generator=gen, device=device, dtype=torch.float32) * 2.5 + shift
        res = torch.randn((num_tokens, kv_heads, dim), generator=gen, device=device, dtype=torch.float32) * 0.25
        num_blk = (num_tokens + 15) // 16
        drift = torch.randn((num_blk, 1, kv_heads, dim), generator=gen, device=device, dtype=torch.float32) * 0.8
        drift = drift.expand(num_blk, 16, kv_heads, dim).reshape(num_blk * 16, kv_heads, dim)[:num_tokens]
        x = (mu + drift + res).to(torch.bfloat16)
        if num_tokens >= 64:
            x[16, 0, 0] = float("nan")
            x[17, 0, 1] = float("inf")
            x[18, 0, 2] = float("-inf")
            x[19, 0, 3] = -0.0
            x[16:32, 0, 4] = torch.tensor(2.0 ** 126, dtype=torch.bfloat16, device=device)
            x[16:32, 0, 5] = torch.tensor(-(2.0 ** 126), dtype=torch.bfloat16, device=device)
            x[32:48].zero_()
            x[48:64, 0, :] = torch.tensor(1e-6, dtype=torch.bfloat16, device=device)
        return x.contiguous()

    k = _plane(k_dim, 0.4)
    v = _plane(v_dim, -0.3) if v_dim > 0 else None
    return k, v


# ---------------------------------------------------------------------------
# CPU Contract, #411 Layout Parity, Fail-Closed Guards & Offline AOT Export
# ---------------------------------------------------------------------------


def test_qwen4_bms_contracts_411_vectors_and_fail_closed_cpu() -> None:
    from b12x.integration.cuteafd import (
        QWEN35_9B,
        QWEN38_27B,
        QWEN38_FLASH_NEXT,
        gqa_bms_seal,
        qwen4_attention as qa,
        qwen4moe_core as core,
        qwen_dense,
    )
    from b12x.integration.cuteafd._common import QWEN4_MOE
    from b12x.integration.cuteafd._qwen4_attention_kernels import Qwen4AttnPost

    # 1. Exact byte accounting matched against #411 shared vector fixture.
    vectors = json.loads(FIXTURE_411.read_text(encoding="utf-8"))
    pages_by_name = {entry["name"]: entry for entry in vectors["pages"]}
    for g, head_tag in (
        (QWEN4_MOE, "2x256"),
        (QWEN38_FLASH_NEXT, "2x256"),
        (QWEN35_9B, "4x256"),
        (QWEN38_27B, "4x256"),
    ):
        for fmt in BMS_FORMATS:
            vec = pages_by_name[f"gqa_rows {fmt} {head_tag}"]
            assert g.kv_record_bytes(fmt) == vec["record_bytes"]
            assert g.kv_page_stride_bytes(fmt) == vec["stride"]

    assert QWEN4_MOE.kv_record_bytes("i4m") == 560
    assert QWEN4_MOE.kv_page_stride_bytes("i4m") == 38_016
    assert QWEN4_MOE.kv_record_bytes("i8:i4m") == 816
    assert QWEN4_MOE.kv_page_stride_bytes("i8:i4m") == 53_312
    assert QWEN35_9B.kv_record_bytes("i4m") == 1_104
    assert QWEN35_9B.kv_page_stride_bytes("i4m") == 74_880
    assert QWEN35_9B.kv_record_bytes("i8:i4m") == 1_632
    assert QWEN35_9B.kv_page_stride_bytes("i8:i4m") == 106_560

    # 2. Explicit refusal of +RHT_128 formats (i4mr / i8:i4mr) everywhere (never aliased).
    for rotated in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            QWEN4_MOE.kv_record_bytes(rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            QWEN38_FLASH_NEXT.kv_page_stride_bytes(rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            Qwen4AttnPost(QWEN4_MOE, kv_format=rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            qa.compile_qwen4_attn_post_aot(QWEN4_MOE, max_rows=64, kv_format=rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            qa.compile_qwen4_attn_producer_aot(QWEN38_FLASH_NEXT, max_rows=64, kv_format=rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            qa.compile_qwen4_sparse_gqa_aot(QWEN4_MOE, max_rows=64, kv_format=rotated, route="decode")
        with pytest.raises(ValueError, match="RHT_128"):
            gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=2, head_dim=256, kv_format=rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot(kv_heads=2, head_dim=256, kv_format=rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            gqa_bms_seal.compile_gqa_bms_seal_from_kv_aot(kv_heads=2, head_dim=256, kv_format=rotated)
        with pytest.raises(ValueError, match="RHT_128"):
            gqa_bms_seal.compile_gqa_bms_open_pack_aot(kv_heads=2, head_dim=256, kv_format=rotated)

    # 3. BMS fail-closed guards: producer, decode > 64 (RFC C5), SMEM kv_warps=4, dense reader, planar i8:i4m.
    for fmt in BMS_FORMATS:
        with pytest.raises(ValueError, match="compile_qwen4_attn_post_aot"):
            qa.compile_qwen4_attn_producer_aot(QWEN38_FLASH_NEXT, max_rows=64, kv_format=fmt)
        with pytest.raises(ValueError, match="max_rows <= 64"):
            qa.compile_qwen4_sparse_gqa_aot(
                QWEN38_FLASH_NEXT, max_rows=128, kv_format=fmt, route="decode"
            )
        with pytest.raises(ValueError, match="kv_warps=2"):
            qa.compile_qwen4_sparse_gqa_aot(
                QWEN38_FLASH_NEXT, max_rows=64, kv_format=fmt, route="decode", split_kv_warps=4
            )
        with pytest.raises(ValueError, match="kv_warps=2"):
            qa.compile_qwen4_sparse_gqa_aot(
                QWEN4_MOE, max_rows=64, kv_format=fmt, route="prefill", direct_kv_warps=4
            )
    from b12x.integration.cuteafd import qwen_dense_fp8
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense.compile_qwen_dense_full_gqa_aot(QWEN35_9B, max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense.compile_qwen_dense_post_aot(QWEN35_9B, max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense.compile_qwen_dense_producer_aot(QWEN35_9B, max_rows=64, kv_format=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            qwen_dense_fp8.compile_qwen_dense_producer_fp8_aot(QWEN38_27B, max_rows=64, kv_format=rot_fmt)
    with pytest.raises(ValueError, match="single-plane"):
        gqa_bms_seal.compile_gqa_bms_seal_aot(kv_heads=4, k_dim=128, v_dim=0, kv_format="i8:i4m")

    # 3b. N3 host stride alignment & num_pages validation (CPU).
    assert gqa_bms_seal.validate_staging_slot_stride(0) == 0
    assert gqa_bms_seal.validate_staging_slot_stride(64 * 1024) == 64 * 1024
    for bad_stride in (-8, -1, 1, 2, 4, 7, 64 * 1024 + 4, True):
        with pytest.raises(ValueError, match="staging_slot_stride"):
            gqa_bms_seal.validate_staging_slot_stride(bad_stride)
    assert gqa_bms_seal.validate_launch_rows_stride(0, min_channels=1024) == 0
    assert gqa_bms_seal.validate_launch_rows_stride(1024, min_channels=1024) == 1024
    for bad_launch_stride in (-8, 512, 1020, 1025, 1028, 1032, 2048, False):
        with pytest.raises(ValueError, match="launch_rows_stride"):
            gqa_bms_seal.validate_launch_rows_stride(bad_launch_stride, min_channels=1024)
    assert gqa_bms_seal.validate_num_pages(0) == 0
    assert gqa_bms_seal.validate_num_pages(16) == 16
    for bad_pages in (-1, -64, True):
        with pytest.raises(ValueError, match="num_pages"):
            gqa_bms_seal.validate_num_pages(bad_pages)

    # 4. qwen4moe_core inventory backwards compatibility (49 default incl. the 3 #552 stage 3
    #    programs, 59 with include_bms=True).
    base_inv = core.program_inventory()
    full_inv = core.program_inventory(include_bms=True)
    assert len(base_inv) == 49
    assert len(full_inv) == 59
    expected_bms = {
        "qwen4moe_attn_post_kv_i8_i4m",
        "qwen4moe_attn_post_kv_i4m",
        "qwen4moe_sparse_gqa_kv_i8_i4m_m64",
        "qwen4moe_sparse_gqa_kv_i8_i4m_m4096",
        "qwen4moe_sparse_gqa_kv_i4m_m64",
        "qwen4moe_sparse_gqa_kv_i4m_m4096",
        "qwen4moe_bms_seal_kv_i8_i4m",
        "qwen4moe_bms_seal_kv_i4m",
        "qwen4moe_bms_seal_from_kv_i8_i4m",
        "qwen4moe_bms_seal_from_kv_i4m",
    }
    assert set(full_inv) - set(base_inv) == expected_bms
    with pytest.raises(ValueError, match="no Qwen4 MoE nonexpert export"):
        core.compile_qwen4moe_core("qwen4moe_sparse_gqa_kv_i4m_m128")
    for eager_seal in (
        "qwen4moe_bms_seal_kv_i4m",
        "qwen4moe_bms_seal_kv_i8_i4m",
        "qwen4moe_bms_seal_from_kv_i4m",
        "qwen4moe_bms_seal_from_kv_i8_i4m",
    ):
        with pytest.raises(ValueError, match="live_rows"):
            core.compile_qwen4moe_core(eager_seal, live_rows=True)


def test_gqa_bms_seal_aot_validate_scalars_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU-only regression test for all shared GQA BMS AOT compilers & their ``validate_scalars`` callbacks."""
    from b12x.integration.cuteafd import gqa_bms_seal
    from b12x.integration.cuteafd._common import AotProgram

    def _fake_compile_program(
        launch,
        *,
        name,
        operands,
        scalars,
        key,
        geometry=None,
        scratch=None,
        doc="",
        version=1,
        validate_scalars=None,
    ) -> AotProgram:
        return AotProgram(
            name=name,
            compiled=launch,
            operands=tuple(operands),
            scalars=tuple(scalars),
            geometry=dict(geometry or {}),
            scratch=dict(scratch or {}),
            doc=doc,
            validate_scalars=validate_scalars,
        )

    monkeypatch.setattr(gqa_bms_seal, "compile_program", _fake_compile_program)

    # Dual-plane (Qwen4, Qwen Dense, Step-5/MiMo asymmetric, Muse, LFM3/Inkling2) + single-plane (v_dim=0).
    cases = [
        # (kv_heads, k_dim, v_dim, kv_format, expected_channels)
        (2, 256, 256, "i4m", 1024),
        (2, 256, 256, "i8:i4m", 512),
        (4, 256, 256, "i4m", 2048),
        (4, 256, 256, "i8:i4m", 1024),
        (4, 192, 128, "i4m", 1280),
        (4, 192, 128, "i8:i4m", 512),
        (16, 64, 64, "i4m", 2048),
        (16, 64, 64, "i8:i4m", 1024),
        (8, 128, 128, "i4m", 2048),
        (8, 128, 128, "i8:i4m", 1024),
        (4, 128, 0, "i4m", 512),
        (2, 128, 0, "i4m", 256),
    ]

    for kv_heads, k_dim, v_dim, kv_format, channels in cases:
        min_stride = 64 * channels
        kw = dict(kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format)

        open_prog = gqa_bms_seal.compile_gqa_bms_open_pack_aot(**kw)
        seal_prog = gqa_bms_seal.compile_gqa_bms_seal_aot(**kw)
        lr_prog = gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot(**kw)
        kv_prog = gqa_bms_seal.compile_gqa_bms_seal_from_kv_aot(**kw)

        # Verify ABI & geometry metadata across all 4 AOT entry points.
        expected_open_src = ["k", "v"] if v_dim > 0 else ["k"]
        assert [o.name for o in open_prog.operands] == [
            *expected_open_src, "kv_cache", "staging", "physical_slots", "staging_slots"
        ]
        assert [s.name for s in open_prog.scalars] == ["staging_slot_stride", "num_pages", "rows"]
        assert open_prog.geometry["mode"] == "open_pack"
        assert open_prog.geometry["staging_channels"] == channels

        assert [s.name for s in seal_prog.scalars] == ["staging_slot_stride", "num_pages", "count"]
        assert seal_prog.geometry["mode"] == "staging"
        assert seal_prog.geometry["staging_channels"] == channels

        assert [s.name for s in lr_prog.scalars] == ["num_pages", "count"]
        assert lr_prog.geometry["mode"] == "launch_rows"
        assert [s.name for s in kv_prog.scalars] == ["num_pages", "count"]
        assert kv_prog.geometry["mode"] == "from_kv"

        # 1. open_pack validate_scalars: 0 disables staging (staging_slots < 0 or rows == 0);
        #    nonzero strides must be 8-aligned and >= 64 * channels.
        v_open = open_prog.validate_scalars
        assert v_open is not None
        for ok in (
            (0, 0, 0),
            (0, 16, 0),
            (0, 16, 8),
            (min_stride, 0, 0),
            (min_stride, 16, 192),
            (min_stride + 8, 16, 1),
            (3 * min_stride, 64, 192),
        ):
            v_open(ok)
        for bad_misaligned in (1, 2, 4, 7, min_stride + 2, min_stride + 4):
            with pytest.raises(ValueError, match="multiple of 8"):
                v_open((bad_misaligned, 16, 8))
            with pytest.raises(ValueError, match="multiple of 8"):
                v_open((bad_misaligned, 16, 0))
        for bad_stride in (-8, -1, 8, channels, min_stride - 8, True, False, 0.0, float(min_stride), "0", None):
            with pytest.raises(ValueError, match="staging_slot_stride"):
                v_open((bad_stride, 16, 8))
            with pytest.raises(ValueError, match="staging_slot_stride"):
                v_open((bad_stride, 16, 0))
        for bad_pages in (-1, -64, True, False, 1.0, None):
            with pytest.raises(ValueError, match="num_pages"):
                v_open((min_stride, bad_pages, 8))
            with pytest.raises(ValueError, match="num_pages"):
                v_open((0, bad_pages, 0))
        for bad_rows in (-1, -64, True, False, 1.0, None):
            with pytest.raises(ValueError, match="rows"):
                v_open((min_stride, 16, bad_rows))
            with pytest.raises(ValueError, match="rows"):
                v_open((0, 16, bad_rows))

        # 2. staging seal validate_scalars: requires >= 64 * channels when count > 0;
        #    0 allowed only when count == 0.
        v_seal = seal_prog.validate_scalars
        assert v_seal is not None
        for ok in (
            (0, 0, 0),
            (0, 16, 0),
            (min_stride, 0, 0),
            (min_stride, 16, 3),
            (min_stride + 8, 16, 1),
            (3 * min_stride, 64, 4),
        ):
            v_seal(ok)
        with pytest.raises(ValueError, match="staging_slot_stride"):
            v_seal((0, 16, 1))
        for bad_misaligned in (1, 4, 7, min_stride + 4):
            with pytest.raises(ValueError, match="multiple of 8"):
                v_seal((bad_misaligned, 16, 1))
            with pytest.raises(ValueError, match="multiple of 8"):
                v_seal((bad_misaligned, 16, 0))
        for bad_stride in (-8, -1, 8, channels, min_stride - 8, True, False, 0.0, float(min_stride), "0", None):
            with pytest.raises(ValueError, match="staging_slot_stride"):
                v_seal((bad_stride, 16, 2))
            with pytest.raises(ValueError, match="staging_slot_stride"):
                v_seal((bad_stride, 16, 0))
        for bad_pages in (-1, -64, True, False, 1.0, None):
            with pytest.raises(ValueError, match="num_pages"):
                v_seal((min_stride, bad_pages, 2))
        for bad_count in (-1, -64, True, False, 1.0, None):
            with pytest.raises(ValueError, match="count"):
                v_seal((min_stride, 16, bad_count))

        # 3. direct sealers (launch_rows & from_kv): validate num_pages >= 0 and count >= 0.
        for direct_prog in (lr_prog, kv_prog):
            v_dir = direct_prog.validate_scalars
            assert v_dir is not None
            for ok in ((0, 0), (16, 0), (16, 3), (1_000_000, 64)):
                v_dir(ok)
            for bad_pages in (-1, -64, True, False, 1.0, None):
                with pytest.raises(ValueError, match="num_pages"):
                    v_dir((bad_pages, 2))
            for bad_count in (-1, -64, True, False, 1.0, None):
                with pytest.raises(ValueError, match="count"):
                    v_dir((16, bad_count))

    # Explicit padded staging_channels + geometry_kv_format (Wave B planar sealers) binds min_stride to staging_channels.
    padded_seal = gqa_bms_seal.compile_gqa_bms_seal_aot(
        kv_heads=4, k_dim=192, v_dim=0, kv_format="i4m", staging_channels=1536, geometry_kv_format="i8:i4m"
    )
    assert padded_seal.validate_scalars is not None
    padded_seal.validate_scalars((64 * 1536, 8, 2))
    padded_seal.validate_scalars((0, 8, 0))
    with pytest.raises(ValueError, match="staging_slot_stride"):
        padded_seal.validate_scalars((64 * 768, 8, 2))

    # Unsupported formats fail closed on all 4 compilers (including i4m:i8 and single-plane i8:i4m).
    for bad_kw in (
        dict(kv_heads=4, k_dim=128, v_dim=128, kv_format="i4m:i8"),
        dict(kv_heads=4, k_dim=128, v_dim=0, kv_format="i4m:i8"),
        dict(kv_heads=4, k_dim=128, v_dim=0, kv_format="i8:i4m"),
    ):
        for fn in (
            gqa_bms_seal.compile_gqa_bms_open_pack_aot,
            gqa_bms_seal.compile_gqa_bms_seal_aot,
            gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot,
            gqa_bms_seal.compile_gqa_bms_seal_from_kv_aot,
        ):
            with pytest.raises(ValueError):
                fn(**bad_kw)

    assert not torch.cuda.is_initialized(), "CPU regression test must not initialize CUDA"


@pytest.mark.parametrize("arch", (120, 121))
def test_shared_gqa_bms_direct_kv_export(tmp_path: Path, arch: int) -> None:
    # Target setup patches Torch globally, so isolate each architecture.
    script = """
import sys
from pathlib import Path

import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.gqa_bms_seal import compile_gqa_bms_seal_from_kv_aot

arch = int(sys.argv[1])
describe_target(arch)
host = "x86_64" if arch == 120 else "aarch64"
output = Path(sys.argv[2])
with exportable_compilation():
    for fmt, v_dim, sources in (("i4m", 0, ("k",)), ("i8:i4m", 128, ("v",)), ("i4m", 128, ("k", "v"))):
        name = "direct_seal_" + "_".join(sources)
        program = compile_gqa_bms_seal_from_kv_aot(
            kv_heads=4, k_dim=128, v_dim=v_dim, kv_format=fmt, name=name
        )
        assert tuple(o.name for o in program.operands) == (*sources, "kv_cache", "token_starts", "page_ids")
        program.export_to_c(str(output), name, name, host_machine=host)
        validate_exported_header(program, output / f"{name}.h", name)
assert not torch.cuda.is_initialized()
"""
    subprocess.run(
        [sys.executable, "-c", script, str(arch), str(tmp_path)],
        cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True,
    )


@pytest.mark.parametrize("arch", (120, 121))
def test_qwen4moe_bms_offline_aot_export(tmp_path: Path, arch: int) -> None:
    ops = (
        "qwen4moe_attn_post_kv_i4m",
        "qwen4moe_attn_post_kv_i8_i4m",
        "qwen4moe_sparse_gqa_kv_i4m_m64",
        "qwen4moe_bms_seal_kv_i4m",
        "qwen4moe_bms_seal_kv_i8_i4m",
        "qwen4moe_bms_seal_from_kv_i4m",
        "qwen4moe_bms_seal_from_kv_i8_i4m",
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/export_qwen4moe_core.py"),
            "--arch",
            str(arch),
            "--output",
            str(tmp_path),
            *(arg for name in ops for arg in ("--program", name)),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""},
    )
    docs = {name: json.loads((tmp_path / f"{name}.json").read_text()) for name in ops}
    post_i4m = docs["qwen4moe_attn_post_kv_i4m"]
    post_i8 = docs["qwen4moe_attn_post_kv_i8_i4m"]
    gqa_i4m = docs["qwen4moe_sparse_gqa_kv_i4m_m64"]
    seal_i4m = docs["qwen4moe_bms_seal_kv_i4m"]
    seal_i8 = docs["qwen4moe_bms_seal_kv_i8_i4m"]
    seal_from_i4m = docs["qwen4moe_bms_seal_from_kv_i4m"]
    seal_from_i8 = docs["qwen4moe_bms_seal_from_kv_i8_i4m"]

    assert post_i4m["geometry"]["bms_version"] == 1
    assert post_i4m["geometry"]["kv_bms_page_version"] == 1
    assert post_i4m["geometry"]["page_stride_bytes"] == 38_016
    assert post_i4m["geometry"]["staging_channels"] == 1024
    assert post_i4m["geometry"]["staging_row_bytes"] == 2048
    assert post_i4m["abi"]["pointers"][-3:] == [
        ["staging", "bfloat16", "[staging_slots,64,1024]", "inout"],
        ["staging_slots", "int32", "[rows]", "in"],
        ["launch_rows", "bfloat16", "[rows,1024]", "out"],
    ]
    assert post_i4m["abi"]["scalars"] == [
        ["rows", "int32"],
        ["staging_slot_stride", "int64"],
        ["launch_rows_stride", "int64"],
    ]

    assert post_i8["geometry"]["page_stride_bytes"] == 53_312
    assert post_i8["geometry"]["staging_channels"] == 512
    assert post_i8["geometry"]["staging_row_bytes"] == 1024
    assert post_i8["abi"]["pointers"][-1] == ["launch_rows", "bfloat16", "[rows,512]", "out"]

    assert gqa_i4m["geometry"]["bms_version"] == 1
    assert gqa_i4m["geometry"]["page_stride_bytes"] == 38_016
    assert gqa_i4m["abi"]["pointers"][1] == ["kv_cache", "uint8", "[pages,38016]", "in"]

    assert seal_i4m["geometry"]["kv_cache"] == "i4m"
    assert seal_i4m["geometry"]["kv_bms_page_version"] == 1
    assert seal_i4m["geometry"]["page_stride_bytes"] == 38_016
    assert seal_i4m["geometry"]["staging_channels"] == 1024
    assert seal_i4m["geometry"]["staging_row_bytes"] == 2048
    assert seal_i4m["abi"]["scalars"] == [
        ["staging_slot_stride", "int64"],
        ["num_pages", "int64"],
        ["count", "int32"],
    ]
    assert seal_i8["geometry"]["kv_cache"] == "i8:i4m"
    assert seal_i8["geometry"]["page_stride_bytes"] == 53_312
    assert seal_i8["geometry"]["staging_channels"] == 512
    assert seal_i8["geometry"]["staging_row_bytes"] == 1024

    assert seal_from_i4m["geometry"]["mode"] == "launch_rows"
    assert seal_from_i4m["geometry"]["kv_cache"] == "i4m"
    assert seal_from_i4m["geometry"]["page_stride_bytes"] == 38_016
    assert seal_from_i4m["geometry"]["staging_row_bytes"] == 2048
    assert seal_from_i4m["abi"]["pointers"] == [
        ["launch_rows", "bfloat16", "[rows,1024]", "in"],
        ["kv_cache", "uint8", "[pages,38016]", "inout"],
        ["token_starts", "int32", "[count]", "in"],
        ["page_ids", "int32", "[count]", "in"],
    ]
    assert seal_from_i4m["abi"]["scalars"] == [["num_pages", "int64"], ["count", "int32"]]
    assert seal_from_i8["geometry"]["mode"] == "launch_rows"
    assert seal_from_i8["geometry"]["kv_cache"] == "i8:i4m"
    assert seal_from_i8["geometry"]["page_stride_bytes"] == 53_312
    assert seal_from_i8["abi"]["pointers"][0] == ["launch_rows", "bfloat16", "[rows,512]", "in"]
    assert seal_from_i8["abi"]["scalars"] == [["num_pages", "int64"], ["count", "int32"]]

    expected_machine = 62 if arch == 120 else 183
    for name, rec in docs.items():
        blob = (tmp_path / f"{name}.o").read_bytes()
        assert int.from_bytes(blob[18:20], "little") == expected_machine
        assert rec["header"]["argument_count"] == len(rec["abi"]["pointers"]) + len(rec["abi"]["scalars"]) + 1


# ---------------------------------------------------------------------------
# GPU: Shared AotProgram GQA BMS Sealers & Open Packer (All B5 Geometries)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kv_heads,k_dim,v_dim,kv_format",
    [
        (2, 256, 256, "i4m"),
        (2, 256, 256, "i8:i4m"),
        (4, 256, 256, "i4m"),
        (4, 256, 256, "i8:i4m"),
        (4, 128, 128, "i4m"),
        (4, 128, 128, "i8:i4m"),
        (8, 128, 128, "i4m"),
        (8, 128, 128, "i8:i4m"),
        (4, 192, 128, "i4m"),
        (4, 192, 128, "i8:i4m"),
        (4, 128, 0, "i4m"),
    ],
)
def test_shared_gqa_bms_seal_aot_geometries(kv_heads: int, k_dim: int, v_dim: int, kv_format: str) -> None:
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels
    from b12x.attention._shared.kv_int_quant import (
        gqa_bms_page_layout,
        gqa_record_layout,
        pack_gqa_record_torch,
        seal_gqa_bms_page_torch,
    )
    from b12x.integration.cuteafd.gqa_bms_seal import (
        compile_gqa_bms_open_pack_aot,
        compile_gqa_bms_seal_from_kv_aot,
        compile_gqa_bms_seal_from_launch_rows_aot,
        compile_gqa_bms_seal_pages_aot,
    )

    device = torch.device("cuda")
    k_fmt, _, v_fmt = kv_format.partition(":")
    layout = gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt or k_fmt if v_dim > 0 else "bf16")
    page_layout = gqa_bms_page_layout(layout, page_rows=64)
    channels = integer_bms_channels(layout)
    stride = page_layout.page_stride_bytes

    num_pages = 3
    pool_pages = num_pages + 2
    k, v = _make_adversarial_kv(num_pages * 64, kv_heads, k_dim, v_dim, device=device, seed=19 + kv_heads)

    # Multi-layer strided BmsStaging layout: [req_slots, layers, 64, C] (testing layer 1 slice).
    num_layers = 3
    req_slots = 4
    staging_all = torch.full((req_slots, num_layers, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    staging_layer = staging_all[:, 1]
    slot_stride_elems = num_layers * 64 * channels

    # Packed BmsLaunchRows [tokens, C] matching staging per-row layout.
    if kv_format == "i4m" and v is not None:
        launch_rows = torch.cat([k.reshape(-1, kv_heads * k_dim), v.reshape(-1, kv_heads * v_dim)], dim=1).contiguous()
    elif kv_format == "i8:i4m":
        assert v is not None
        launch_rows = v.reshape(-1, kv_heads * v_dim).contiguous()
    else:
        launch_rows = k.reshape(-1, kv_heads * k_dim).contiguous()

    # Pool layout with poison 0xFF and sentinel page 0 (0x5A) untouched.
    pool_staging = torch.full((pool_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    pool_staging[0].fill_(0x5A)
    pool_staging[-1].fill_(0xA5)
    pool_direct = pool_staging.clone()
    pool_launch = pool_staging.clone()

    kw = dict(kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format)
    open_prog = compile_gqa_bms_open_pack_aot(**kw)
    seal_prog = compile_gqa_bms_seal_pages_aot(**kw)
    launch_prog = compile_gqa_bms_seal_from_launch_rows_aot(**kw)
    direct_prog = compile_gqa_bms_seal_from_kv_aot(**kw)
    assert seal_prog.geometry["page_stride_bytes"] == stride
    assert seal_prog.geometry["staging_channels"] == channels
    assert launch_prog.geometry["staging_row_bytes"] == channels * 2

    # Map logical pages 0,1,2 -> physical pages 3,1,2 and staging slots 2,0,3.
    phys_pages = [3, 1, 2]
    src_slots = [2, 0, 3]
    phys_slots = torch.cat(
        [torch.arange(p * 64, p * 64 + 64, dtype=torch.int64, device=device) for p in phys_pages]
    )
    stage_slots = torch.cat(
        [torch.full((64,), s, dtype=torch.int32, device=device) for s in src_slots]
    )

    with kernel_resolution_guard("shared GQA BMS AOT sealers"):
        # Open-pack all 3 pages (plus 0-row no-op check).
        if v is not None:
            open_prog.launch(
                k, v, pool_staging, staging_layer, phys_slots, stage_slots,
                scalars=(slot_stride_elems, pool_pages, 0),
            )
            open_prog.launch(
                k, v, pool_staging, staging_layer, phys_slots, stage_slots,
                scalars=(slot_stride_elems, pool_pages, 192),
            )
        else:
            open_prog.launch(
                k, pool_staging, staging_layer, phys_slots, stage_slots,
                scalars=(slot_stride_elems, pool_pages, 0),
            )
            open_prog.launch(
                k, pool_staging, staging_layer, phys_slots, stage_slots,
                scalars=(slot_stride_elems, pool_pages, 192),
            )
        torch.cuda.synchronize()

        # Verify open-page K1 bytes & all-zero headers on every page.
        expected_open = pack_gqa_record_torch(k, v, layout)
        for lp, pp in enumerate(phys_pages):
            rec_bytes = pool_staging[pp, : page_layout.headers_offset].view(64, layout.record_bytes)
            hdr_bytes = pool_staging[pp, page_layout.headers_offset :]
            assert torch.equal(rec_bytes, expected_open[lp * 64 : (lp + 1) * 64])
            assert torch.count_nonzero(hdr_bytes) == 0

        # Copy open-packed pages into pool_direct & pool_launch (for i8:i4m, K stays from open pack).
        pool_direct.copy_(pool_staging)
        pool_launch.copy_(pool_staging)

        # Seal dynamically: count=0 (no-op), count=1, then count=3 (including negative-skip entry).
        seal_slots_t = torch.tensor([src_slots[0], -1, src_slots[1], src_slots[2]], dtype=torch.int32, device=device)
        seal_pages_t = torch.tensor([phys_pages[0], 0, phys_pages[1], phys_pages[2]], dtype=torch.int32, device=device)
        tok_starts_t = torch.tensor([0, -1, 64, 128], dtype=torch.int32, device=device)

        seal_prog.launch(
            staging_layer, pool_staging, seal_slots_t, seal_pages_t,
            scalars=(slot_stride_elems, pool_pages, 0),
        )
        seal_prog.launch(
            staging_layer, pool_staging, seal_slots_t[:1], seal_pages_t[:1],
            scalars=(slot_stride_elems, pool_pages, 1),
        )
        seal_prog.launch(
            staging_layer, pool_staging, seal_slots_t[1:], seal_pages_t[1:],
            scalars=(slot_stride_elems, pool_pages, 3),
        )

        launch_prog.launch(launch_rows, pool_launch, tok_starts_t, seal_pages_t, scalars=(pool_pages, 0))
        launch_prog.launch(launch_rows, pool_launch, tok_starts_t, seal_pages_t, scalars=(pool_pages, 4))

        if kv_format == "i4m" and v is not None:
            direct_prog.launch(k, v, pool_direct, tok_starts_t, seal_pages_t, scalars=(pool_pages, 0))
            direct_prog.launch(k, v, pool_direct, tok_starts_t, seal_pages_t, scalars=(pool_pages, 4))
        elif kv_format == "i8:i4m":
            assert v is not None
            direct_prog.launch(v, pool_direct, tok_starts_t, seal_pages_t, scalars=(pool_pages, 0))
            direct_prog.launch(v, pool_direct, tok_starts_t, seal_pages_t, scalars=(pool_pages, 4))
        else:
            direct_prog.launch(k, pool_direct, tok_starts_t, seal_pages_t, scalars=(pool_pages, 0))
            direct_prog.launch(k, pool_direct, tok_starts_t, seal_pages_t, scalars=(pool_pages, 4))
        torch.cuda.synchronize()

    # G1 + G2: staging seal == launch_rows seal == direct-KV seal == Torch oracle BYTE-FOR-BYTE!
    for lp, pp in enumerate(phys_pages):
        span = slice(lp * 64, (lp + 1) * 64)
        want = seal_gqa_bms_page_torch(k[span], None if v is None else v[span], layout)
        assert torch.equal(pool_staging[pp], want)
        assert torch.equal(pool_launch[pp], want)
        assert torch.equal(pool_direct[pp], want)
    assert (pool_staging[0] == 0x5A).all() and (pool_staging[-1] == 0xA5).all()
    assert (pool_launch[0] == 0x5A).all() and (pool_launch[-1] == 0xA5).all()
    assert (pool_direct[0] == 0x5A).all() and (pool_direct[-1] == 0xA5).all()


def test_shared_gqa_bms_seal_aot_411_vectors_and_big_pid_graph() -> None:
    """Verify #411 block-mean vectors + >4 GiB big-pid Int64 + CUDA graph replay on sealer AOT."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_page_layout, integer_record_layout
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, seal_gqa_bms_page_torch
    from b12x.integration.cuteafd.gqa_bms_seal import compile_gqa_bms_seal_aot

    device = torch.device("cuda")
    vectors = json.loads(FIXTURE_411.read_text(encoding="utf-8"))

    # Feed all 13 #411 block-mean vector rows into channels of a (2, 256) i4m page and verify exact bits.
    layout = integer_record_layout(2, 256, 256, "i4m")
    page_layout = integer_page_layout(2, 256, 256, "i4m")
    stride = page_layout.page_stride_bytes
    k = torch.zeros((64, 2, 256), dtype=torch.bfloat16, device=device)
    v = torch.zeros((64, 2, 256), dtype=torch.bfloat16, device=device)
    for idx, entry in enumerate(vectors["block_means"]):
        f32_vals = [struct.unpack("<f", bytes.fromhex(h))[0] for h in entry["rows_f32_bits"]]
        vals = torch.tensor(f32_vals, dtype=torch.float32, device=device).to(torch.bfloat16)
        k[:16, 0, idx] = vals
        v[16:32, 1, idx] = vals

    high_page = (1 << 32) // stride + 2
    pool = torch.empty((high_page + 2, stride), dtype=torch.uint8, device=device)
    pool[0].fill_(0x5A)
    pool[high_page].fill_(0xFF)
    pool[high_page, : page_layout.headers_offset].copy_(
        pack_gqa_record_torch(k, v, layout).reshape(-1)
    )

    staging = torch.empty((2, 64, 1024), dtype=torch.bfloat16, device=device)
    staging[1, :, :512].copy_(k.reshape(64, 512))
    staging[1, :, 512:].copy_(v.reshape(64, 512))
    src_slots = torch.tensor([1], dtype=torch.int32, device=device)
    pids = torch.tensor([high_page], dtype=torch.int32, device=device)

    seal_prog = compile_gqa_bms_seal_aot(kv_heads=2, head_dim=256, kv_format="i4m")
    want = seal_gqa_bms_page_torch(k, v, layout)

    pool_pages = high_page + 2
    with kernel_resolution_guard("big-pid sealer graph"):
        seal_prog.launch(staging, pool, src_slots, pids, scalars=(64 * 1024, pool_pages, 1))
        torch.cuda.synchronize()
        assert torch.equal(pool[high_page], want)
        assert (pool[0] == 0x5A).all()

        # CUDA graph capture/replay of sealer (direct outside-decode-graph launch is also graph-safe).
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            seal_prog.launch(staging, pool, src_slots, pids, scalars=(64 * 1024, pool_pages, 1))
        pool[high_page].fill_(0xFF)
        alloc = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == alloc
        assert torch.equal(pool[high_page], want)
        assert (pool[0] == 0x5A).all()


# ---------------------------------------------------------------------------
# GPU: End-to-End Qwen4AttnPost -> AotProgram Sealer -> qwen4_sparse_gqa
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", BMS_FORMATS)
@pytest.mark.parametrize(
    "geom_kind,route",
    [("qwen4_moe", "decode"), ("qwen4_moe", "prefill"), ("qwen4", "decode"), ("qwen4", "prefill")],
)
def test_qwen4_bms_end_to_end_open_seal_attend(fmt: str, geom_kind: str, route: str) -> None:
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import (
        integer_bms_channels,
        integer_page_layout,
        integer_record_layout,
    )
    from b12x.attention._shared.kv_int_quant import (
        pack_gqa_record_torch,
        seal_gqa_bms_page_torch,
        unpack_gqa_bms_page_torch,
        unpack_gqa_record_torch,
    )
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT
    from b12x.integration.cuteafd._common import QWEN4_MOE
    from b12x.integration.cuteafd.gqa_bms_seal import compile_gqa_bms_seal_aot
    from b12x.integration.cuteafd.qwen4_attention import (
        compile_qwen4_attn_post_aot,
        compile_qwen4_sparse_gqa_aot,
        sparse_gqa_scratch_bytes,
    )

    g = QWEN4_MOE if geom_kind == "qwen4_moe" else QWEN38_FLASH_NEXT
    device = torch.device("cuda")
    torch.manual_seed(2026)

    num_pages = 4
    total_tokens = num_pages * 64  # 256 tokens = 4 BMS pages
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    page_layout = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    k1_fmt = "i4" if fmt == "i4m" else "i8:i4"
    k1_layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, k1_fmt)
    channels = integer_bms_channels(layout)
    page_stride = page_layout.page_stride_bytes

    proj = _make_biased_proj(total_tokens, g.attn_in_width, device=device, seed=31, include_adversarial=True)
    norms = [(torch.randn(d, device=device) * 0.1).bfloat16() for d in (256, 256, 128, 128)]
    rope_pos = torch.arange(total_tokens, device=device, dtype=torch.int32)[:, None].expand(-1, 3).contiguous()
    block_pos = (rope_pos // 4) * 4
    pool_slots = torch.where(
        (torch.arange(total_tokens, device=device) % 4) == 3,
        torch.arange(total_tokens, device=device, dtype=torch.int64) // 4,
        torch.full((total_tokens,), -1, device=device, dtype=torch.int64),
    )

    # Non-monotonic physical pages [3, 1, 4, 2] with sentinel page 0 (0x5A).
    phys_pages = [3, 1, 4, 2]
    kv_slots = torch.cat(
        [torch.arange(p * 64, p * 64 + 64, dtype=torch.int64, device=device) for p in phys_pages]
    )

    # 1. Ground-truth BF16 Qwen4AttnPost run.
    bf16_cache = torch.zeros((num_pages + 2, 64 * g.kv_record_bytes("bf16")), dtype=torch.uint8, device=device)
    bf16_raw = torch.zeros((num_pages + 2) * 64, 128, dtype=torch.bfloat16, device=device)
    bf16_idx = torch.zeros(total_tokens // 4, 128, dtype=torch.bfloat16, device=device)
    ref_q = torch.empty(total_tokens, g.heads, 256, dtype=torch.bfloat16, device=device)
    ref_gate = torch.empty(total_tokens, g.heads * 256, dtype=torch.bfloat16, device=device)
    ref_iq = torch.empty(total_tokens, g.index_heads, 128, dtype=torch.bfloat16, device=device)
    bf16_post = compile_qwen4_attn_post_aot(g, max_rows=total_tokens, kv_format="bf16")
    bf16_post.launch(
        proj, *norms, rope_pos, block_pos, kv_slots, pool_slots,
        bf16_cache, bf16_raw, bf16_idx, ref_q, ref_gate, ref_iq,
        scalars=(total_tokens,),
    )
    torch.cuda.synchronize()
    # Extract logical K [256, 2, 256] and V [256, 2, 256] from physical BF16 pages.
    bf16_pages = bf16_cache.view(torch.bfloat16).reshape(num_pages + 2, 64, 2, g.kv_heads, g.head_dim)
    k_ref = torch.cat([bf16_pages[p, :, 0] for p in phys_pages], dim=0).contiguous()
    v_ref = torch.cat([bf16_pages[p, :, 1] for p in phys_pages], dim=0).contiguous()

    # 2. Run BMS Qwen4AttnPost into dirty 0xFF pool and multi-layer strided BmsStaging.
    num_layers = 3
    staging_all = torch.full((num_pages + 1, num_layers, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    staging_layer = staging_all[:, 1]
    slot_stride_elems = num_layers * 64 * channels
    staging_slots = torch.cat([torch.full((64,), lp + 1, dtype=torch.int32, device=device) for lp in range(num_pages)])

    bms_cache = torch.full((num_pages + 2, page_stride), 0xFF, dtype=torch.uint8, device=device)
    bms_cache[0].fill_(0x5A)
    bms_raw = torch.zeros_like(bf16_raw)
    bms_idx = torch.zeros_like(bf16_idx)
    bms_q = torch.empty_like(ref_q)
    bms_gate = torch.empty_like(ref_gate)
    bms_iq = torch.empty_like(ref_iq)

    bms_post = compile_qwen4_attn_post_aot(g, max_rows=total_tokens, kv_format=fmt)
    assert bms_post.geometry["bms_version"] == 1
    assert bms_post.geometry["page_stride_bytes"] == page_stride
    assert bms_post.geometry["staging_channels"] == channels

    # Also test negative kv_slots skip, negative staging_slots skip, and disabled launch_rows (None, stride=0).
    probe_cache = torch.full((2, page_stride), 0xA5, dtype=torch.uint8, device=device)
    probe_stage = torch.full((2, 64, channels), 3.0, dtype=torch.bfloat16, device=device)
    probe_kv_slots = torch.tensor([-1, 64], dtype=torch.int64, device=device)
    probe_stage_slots = torch.tensor([0, -1], dtype=torch.int32, device=device)
    probe_raw = torch.full((128, 128), 7.0, dtype=torch.bfloat16, device=device)
    probe_idx = torch.zeros((2, 128), dtype=torch.bfloat16, device=device)
    probe_q = torch.empty(2, g.heads, 256, dtype=torch.bfloat16, device=device)
    probe_gate = torch.empty(2, g.heads * 256, dtype=torch.bfloat16, device=device)
    probe_iq = torch.empty(2, g.index_heads, 128, dtype=torch.bfloat16, device=device)
    bms_post.launch(
        proj[:2], *norms, rope_pos[:2], block_pos[:2], probe_kv_slots,
        torch.tensor([-1, -1], dtype=torch.int64, device=device),
        probe_cache, probe_raw, probe_idx, probe_q, probe_gate, probe_iq,
        probe_stage, probe_stage_slots, None, scalars=(2, 64 * channels, 0),
    )
    torch.cuda.synchronize()
    assert (probe_cache[0] == 0xA5).all()  # negative kv_slots skipped page 0
    assert (probe_stage == 3.0).all()  # negative kv_slots (row 0) & negative staging_slots (row 1) skipped staging
    assert torch.count_nonzero(probe_cache[1, page_layout.headers_offset :]) == 0  # row 1 wrote in_page==0 & zeroed headers!
    assert (probe_raw[:64] == 7.0).all()  # negative kv_slots skipped token_keys

    # Main 256-token open-page write (with launch_rows enabled too!).
    bms_launch_rows = torch.full((total_tokens, channels), float("nan"), dtype=torch.bfloat16, device=device)
    bms_post.launch(
        proj, *norms, rope_pos, block_pos, kv_slots, pool_slots,
        bms_cache, bms_raw, bms_idx, bms_q, bms_gate, bms_iq,
        staging_layer, staging_slots, bms_launch_rows, scalars=(total_tokens, slot_stride_elems, channels),
    )
    torch.cuda.synchronize()

    assert torch.equal(bms_q, ref_q)
    assert torch.equal(bms_gate, ref_gate)
    assert torch.equal(bms_iq, ref_iq)
    assert torch.equal(bms_raw, bf16_raw)
    assert torch.equal(bms_idx, bf16_idx)
    assert (bms_cache[0] == 0x5A).all()

    want_open = pack_gqa_record_torch(k_ref, v_ref, layout)
    for lp, pp in enumerate(phys_pages):
        assert torch.equal(
            bms_cache[pp, : page_layout.headers_offset].view(64, layout.record_bytes),
            want_open[lp * 64 : (lp + 1) * 64],
        )
        assert torch.count_nonzero(bms_cache[pp, page_layout.headers_offset :]) == 0
        # Verify staging mirror contents.
        staged = staging_layer[lp + 1]
        if fmt == "i4m":
            assert torch.equal(staged[:, :512].view(torch.int16), k_ref[lp * 64 : (lp + 1) * 64].reshape(64, 512).view(torch.int16))
            assert torch.equal(staged[:, 512:].view(torch.int16), v_ref[lp * 64 : (lp + 1) * 64].reshape(64, 512).view(torch.int16))
        else:
            assert torch.equal(staged.view(torch.int16), v_ref[lp * 64 : (lp + 1) * 64].reshape(64, 512).view(torch.int16))

    # 3. G3 Bitwise K1 Parity on all-open BMS pages!
    k1_cache = torch.zeros((num_pages + 2, 64 * k1_layout.record_bytes), dtype=torch.uint8, device=device)
    for lp, pp in enumerate(phys_pages):
        k1_cache[pp].copy_(want_open[lp * 64 : (lp + 1) * 64].reshape(-1))

    rows = 5
    query = ref_q[:rows].contiguous()
    table = torch.tensor(
        [phys_pages, phys_pages, phys_pages, phys_pages, phys_pages],
        dtype=torch.int32,
        device=device,
    )
    positions = torch.tensor([0, 255, 191, 127, 255], dtype=torch.int64, device=device)
    indices = torch.full((rows, g.sparse_topk), -1, dtype=torch.int32, device=device)
    indices[0, :2] = torch.tensor([0, 1], device=device)  # includes future pos 1 (masked)
    indices[1, :150] = torch.randperm(256, device=device)[:150].sort().values
    indices[2, :192] = torch.arange(192, device=device)
    indices[3, :65] = torch.arange(65, device=device)
    # Row 4 is empty.

    plan_rows = 4
    k1_gqa = compile_qwen4_sparse_gqa_aot(g, max_rows=rows, kv_format=k1_fmt, route=route)
    bms_gqa = compile_qwen4_sparse_gqa_aot(g, max_rows=rows, kv_format=fmt, route=route)
    assert bms_gqa.geometry["bms_version"] == 1
    assert bms_gqa.geometry["page_stride_bytes"] == page_stride
    phys_route = "prefill" if geom_kind == "qwen4_moe" else route
    scratch_n = sparse_gqa_scratch_bytes(g, rows, route=phys_route, plan_rows=plan_rows)
    scratch = torch.empty(scratch_n, dtype=torch.uint8, device=device)
    out_k1 = torch.empty(rows, g.heads * 256, dtype=torch.bfloat16, device=device)
    out_bms_open = torch.empty_like(out_k1)

    with kernel_resolution_guard("Qwen4 BMS open vs K1"):
        k1_gqa.launch(query, k1_cache, positions, table, indices, out_k1, scratch, scalars=(rows, 4, 4, plan_rows))
        bms_gqa.launch(query, bms_cache, positions, table, indices, out_bms_open, scratch, scalars=(rows, 4, 4, plan_rows))
        torch.cuda.synchronize()
    assert torch.equal(out_bms_open, out_k1), f"G3 open-page K1 parity failed for {geom_kind} {fmt} {route}"

    # 4. Seal pages 0, 1, 2 via shared AotProgram sealer; leave page 3 open -> mixed sealed+open!
    seal_prog = compile_gqa_bms_seal_aot(kv_heads=g.kv_heads, head_dim=g.head_dim, kv_format=fmt)
    seal_src = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    seal_pids = torch.tensor(phys_pages[:3], dtype=torch.int32, device=device)
    seal_prog.launch(staging_layer, bms_cache, seal_src, seal_pids, scalars=(slot_stride_elems, num_pages + 2, 3))
    torch.cuda.synchronize()

    # Check sealed page bytes bit-exact vs Torch oracle & unpack mixed sealed + open oracle!
    kd_list, vd_list = [], []
    for lp, pp in enumerate(phys_pages):
        span = slice(lp * 64, (lp + 1) * 64)
        if lp < 3:
            want_sealed = seal_gqa_bms_page_torch(k_ref[span], v_ref[span], layout)
            assert torch.equal(bms_cache[pp], want_sealed)
            kd, vd = unpack_gqa_bms_page_torch(bms_cache[pp], layout)
        else:
            assert torch.count_nonzero(bms_cache[pp, page_layout.headers_offset :]) == 0
            kd, vd = unpack_gqa_record_torch(
                bms_cache[pp, : page_layout.headers_offset].view(64, layout.record_bytes), layout
            )
        kd_list.append(kd)
        vd_list.append(vd)
    kd_all = torch.cat(kd_list, dim=0)
    vd_all = torch.cat(vd_list, dim=0)

    out_mixed = torch.empty_like(out_k1)
    bms_gqa.launch(query, bms_cache, positions, table, indices, out_mixed, scratch, scalars=(rows, 4, 4, plan_rows))
    torch.cuda.synchronize()

    heads_per_kv = g.heads // g.kv_heads
    for r in range(rows):
        sel = indices[r][(indices[r] >= 0) & (indices[r] <= positions[r])].long()
        if not sel.numel():
            assert torch.count_nonzero(out_mixed[r]) == 0
            continue
        keys = kd_all[sel].double().repeat_interleave(heads_per_kv, dim=1)
        vals = vd_all[sel].double().repeat_interleave(heads_per_kv, dim=1)
        scores = torch.einsum("hd,thd->ht", query[r].double(), keys) / 16.0
        expected = torch.einsum("ht,thd->hd", scores.softmax(-1), vals).flatten()
        rel = (out_mixed[r].double() - expected).norm() / expected.norm()
        cos = F.cosine_similarity(out_mixed[r].double().unsqueeze(0), expected.unsqueeze(0)).item()
        assert torch.isfinite(out_mixed[r]).all() and torch.count_nonzero(out_mixed[r]) > 0
        assert rel < 0.01 and cos > 0.9999, (geom_kind, fmt, route, r, rel.item(), cos)

    # 5. Page-reuse header reset: writing row 0 of a new owner resets previously sealed page 0's headers to 0!
    assert torch.count_nonzero(bms_cache[phys_pages[0], page_layout.headers_offset :]) > 0
    bms_post.launch(
        proj[:1], *norms, rope_pos[:1], block_pos[:1],
        torch.tensor([phys_pages[0] * 64], dtype=torch.int64, device=device),
        torch.tensor([-1], dtype=torch.int64, device=device),
        bms_cache, bms_raw, bms_idx, bms_q[:1], bms_gate[:1], bms_iq[:1],
        staging_layer, torch.tensor([0], dtype=torch.int32, device=device), None,
        scalars=(1, slot_stride_elems, 0),
    )
    torch.cuda.synchronize()
    assert torch.count_nonzero(bms_cache[phys_pages[0], page_layout.headers_offset :]) == 0
    assert (bms_cache[0] == 0x5A).all()


@pytest.mark.parametrize("fmt", BMS_FORMATS)
def test_qwen4moe_bms_live_rows_and_core_inventory_gpu(fmt: str) -> None:
    """Verify qwen4moe_core BMS programs with live_rows=True leave inactive tail rows untouched."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_page_layout
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    device = torch.device("cuda")
    torch.manual_seed(99)
    tag = fmt.replace(":", "_")
    page_layout = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    channels = integer_bms_channels(
        __import__("b12x.attention._shared.gqa_int_cache", fromlist=["integer_record_layout"]).integer_record_layout(
            g.kv_heads, g.head_dim, g.head_dim, fmt
        )
    )
    stride = page_layout.page_stride_bytes

    post_eager = compile_qwen4moe_core(f"qwen4moe_attn_post_kv_{tag}", live_rows=False)
    post_live = compile_qwen4moe_core(f"qwen4moe_attn_post_kv_{tag}", live_rows=True)
    gqa_eager = compile_qwen4moe_core(f"qwen4moe_sparse_gqa_kv_{tag}_m64", live_rows=False)
    gqa_live = compile_qwen4moe_core(f"qwen4moe_sparse_gqa_kv_{tag}_m64", live_rows=True)
    seal_prog = compile_qwen4moe_core(f"qwen4moe_bms_seal_kv_{tag}")

    bucket = 8
    live = 3
    d_live = torch.tensor([live], dtype=torch.int32, device=device)
    proj = _make_biased_proj(64, g.attn_in_width, device=device, seed=42)
    norms = [(torch.randn(d, device=device) * 0.1).bfloat16() for d in (256, 256, 128, 128)]
    rope = torch.arange(64, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
    block_rope = (rope // 4) * 4
    kv_slots = torch.arange(64, dtype=torch.int64, device=device)
    pool_slots = torch.full((64,), -1, dtype=torch.int64, device=device)
    stage_slots = torch.zeros(64, dtype=torch.int32, device=device)

    cache_e = torch.full((2, stride), 0xFF, dtype=torch.uint8, device=device)
    cache_l = cache_e.clone()
    stage_e = torch.full((2, 64, channels), 1.5, dtype=torch.bfloat16, device=device)
    stage_l = stage_e.clone()
    raw_e = torch.zeros(128, 128, dtype=torch.bfloat16, device=device)
    raw_l = raw_e.clone()
    idx_e = torch.zeros(16, 128, dtype=torch.bfloat16, device=device)
    idx_l = idx_e.clone()
    q_e = torch.full((bucket, g.heads, 256), float("nan"), dtype=torch.bfloat16, device=device)
    q_l = q_e.clone()
    gate_e = torch.full((bucket, g.heads * 256), float("nan"), dtype=torch.bfloat16, device=device)
    gate_l = gate_e.clone()
    iq_e = torch.full((bucket, g.index_heads, 128), float("nan"), dtype=torch.bfloat16, device=device)
    iq_l = iq_e.clone()

    # Populate full page 0 first, then seal page 0, then compare live_rows=3 on page 1 (launch_rows disabled).
    full_q = torch.empty(64, g.heads, 256, dtype=torch.bfloat16, device=device)
    full_gate = torch.empty(64, g.heads * 256, dtype=torch.bfloat16, device=device)
    full_iq = torch.empty(64, g.index_heads, 128, dtype=torch.bfloat16, device=device)
    post_eager.launch(
        proj, *norms, rope, block_rope, kv_slots, pool_slots,
        cache_e, raw_e, idx_e, full_q, full_gate, full_iq,
        stage_e, stage_slots, None, scalars=(64, 64 * channels, 0),
    )
    seal_prog.launch(
        stage_e, cache_e, torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * channels, 2, 1),
    )
    torch.cuda.synchronize()
    cache_l.copy_(cache_e)
    stage_l.copy_(stage_e)

    slots_p1 = torch.arange(64, 64 + bucket, dtype=torch.int64, device=device)
    stage_slots_p1 = torch.ones(bucket, dtype=torch.int32, device=device)
    post_eager.launch(
        proj[:live], *norms, rope[:live], block_rope[:live], slots_p1[:live], pool_slots[:live],
        cache_e, raw_e, idx_e, q_e[:live], gate_e[:live], iq_e[:live],
        stage_e, stage_slots_p1[:live], None, scalars=(live, 64 * channels, 0),
    )
    post_live.launch(
        proj[:bucket], *norms, rope[:bucket], block_rope[:bucket], slots_p1, pool_slots[:bucket],
        cache_l, raw_l, idx_l, q_l, gate_l, iq_l,
        stage_l, stage_slots_p1, None, d_live, scalars=(bucket, 64 * channels, 0),
    )
    torch.cuda.synchronize()

    assert torch.equal(cache_l, cache_e)
    assert torch.equal(stage_l, stage_e)
    assert torch.equal(q_l[:live], q_e[:live]) and torch.isnan(q_l[live:]).all()
    assert torch.equal(gate_l[:live], gate_e[:live]) and torch.isnan(gate_l[live:]).all()
    assert torch.equal(iq_l[:live], iq_e[:live]) and torch.isnan(iq_l[live:]).all()

    # Now compare sparse_gqa eager vs live_rows=True reading sealed page 0 + open page 1.
    q_in = full_q[:bucket].contiguous()
    pos_in = torch.arange(64, 64 + bucket, dtype=torch.int64, device=device)
    table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    sel = torch.full((bucket, g.sparse_topk), -1, dtype=torch.int32, device=device)
    for r in range(bucket):
        sel[r, : 64 + r + 1] = torch.arange(64 + r + 1, dtype=torch.int32, device=device)
    scratch = torch.empty(gqa_live.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    out_e = torch.full((bucket, g.heads * 256), float("nan"), dtype=torch.bfloat16, device=device)
    out_l = out_e.clone()

    gqa_eager.launch(q_in[:live], cache_e, pos_in[:live], table, sel[:live], out_e[:live], scratch, scalars=(live, 2, 0, 64))
    gqa_live.launch(q_in, cache_l, pos_in, table, sel, out_l, scratch, d_live, scalars=(bucket, 2, 0, 64))
    torch.cuda.synchronize()
    assert torch.equal(out_l[:live], out_e[:live]) and torch.isnan(out_l[live:]).all()


# ---------------------------------------------------------------------------
# GPU: Big-PID Int64 (> 4 GiB Pool Tail) End-to-End Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", BMS_FORMATS)
@pytest.mark.parametrize("route", ("decode", "prefill"))
def test_qwen4_bms_big_pid_int64(fmt: str, route: str) -> None:
    """Exercise >4 GiB physical page offsets across Qwen4AttnPost, sealer AOT, and sparse_gqa."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import (
        integer_bms_channels,
        integer_page_layout,
        integer_record_layout,
    )
    from b12x.attention._shared.kv_int_quant import seal_gqa_bms_page_torch
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT as g
    from b12x.integration.cuteafd.gqa_bms_seal import compile_gqa_bms_seal_aot
    from b12x.integration.cuteafd.qwen4_attention import (
        compile_qwen4_attn_post_aot,
        compile_qwen4_sparse_gqa_aot,
        sparse_gqa_scratch_bytes,
    )

    device = torch.device("cuda")
    torch.manual_seed(6400)
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    page_layout = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    channels = integer_bms_channels(layout)
    stride = page_layout.page_stride_bytes
    high_page = (1 << 32) // stride + 2  # guaranteed > 4 GiB byte offset!
    assert high_page * stride > (1 << 32)

    num_pages = 4
    total_tokens = num_pages * 64
    proj = _make_biased_proj(total_tokens, g.attn_in_width, device=device, seed=88)
    norms = [(torch.randn(d, device=device) * 0.1).bfloat16() for d in (256, 256, 128, 128)]
    rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
    block_rope = (rope // 4) * 4
    pool_slots = torch.full((total_tokens,), -1, dtype=torch.int64, device=device)

    post_prog = compile_qwen4_attn_post_aot(g, max_rows=total_tokens, kv_format=fmt)
    seal_prog = compile_gqa_bms_seal_aot(kv_heads=g.kv_heads, head_dim=g.head_dim, kv_format=fmt)
    gqa_prog = compile_qwen4_sparse_gqa_aot(g, max_rows=4, kv_format=fmt, route=route)

    # Low-page reference run (pages 1..4).
    low_pages = [1, 2, 3, 4]
    low_cache = torch.full((6, stride), 0xFF, dtype=torch.uint8, device=device)
    low_cache[0].fill_(0x5A)
    low_stage = torch.empty((4, 64, channels), dtype=torch.bfloat16, device=device)
    low_raw = torch.zeros(6 * 64, 128, dtype=torch.bfloat16, device=device)
    low_idx = torch.zeros(4, 128, dtype=torch.bfloat16, device=device)
    q_low = torch.empty(total_tokens, g.heads, 256, dtype=torch.bfloat16, device=device)
    gate_low = torch.empty(total_tokens, g.heads * 256, dtype=torch.bfloat16, device=device)
    iq_low = torch.empty(total_tokens, g.index_heads, 128, dtype=torch.bfloat16, device=device)
    low_slots = torch.cat([torch.arange(p * 64, p * 64 + 64, dtype=torch.int64, device=device) for p in low_pages])
    stage_slots = torch.cat([torch.full((64,), lp, dtype=torch.int32, device=device) for lp in range(num_pages)])

    post_prog.launch(
        proj, *norms, rope, block_rope, low_slots, pool_slots,
        low_cache, low_raw, low_idx, q_low, gate_low, iq_low,
        low_stage, stage_slots, None, scalars=(total_tokens, 64 * channels, 0),
    )
    seal_prog.launch(
        low_stage, low_cache,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        torch.tensor(low_pages[:3], dtype=torch.int32, device=device),
        scalars=(64 * channels, 6, 3),
    )
    torch.cuda.synchronize()

    # High-page (>4 GiB) run (pages high_page..high_page+3).
    high_pages = [high_page + i for i in range(num_pages)]
    big_cache = torch.empty((high_page + num_pages, stride), dtype=torch.uint8, device=device)
    big_cache[0].fill_(0x5A)
    big_cache[high_page:].fill_(0xFF)
    big_stage = torch.empty((4, 64, channels), dtype=torch.bfloat16, device=device)
    # Use a small token_keys tail view or matching capacity; index keys use slot * 256 B (~1.8 GB).
    # Keep token_keys valid at high_page * 64 + 256 slots (1.85 GiB for i4m, 1.32 GiB for i8:i4m).
    big_raw = torch.empty((high_page + num_pages) * 64, 128, dtype=torch.bfloat16, device=device)
    big_idx = torch.zeros(4, 128, dtype=torch.bfloat16, device=device)
    q_big = torch.empty_like(q_low)
    gate_big = torch.empty_like(gate_low)
    iq_big = torch.empty_like(iq_low)
    high_slots = torch.cat([torch.arange(p * 64, p * 64 + 64, dtype=torch.int64, device=device) for p in high_pages])

    post_prog.launch(
        proj, *norms, rope, block_rope, high_slots, pool_slots,
        big_cache, big_raw, big_idx, q_big, gate_big, iq_big,
        big_stage, stage_slots, None, scalars=(total_tokens, 64 * channels, 0),
    )
    seal_prog.launch(
        big_stage, big_cache,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        torch.tensor(high_pages[:3], dtype=torch.int32, device=device),
        scalars=(64 * channels, high_page + num_pages, 3),
    )
    torch.cuda.synchronize()

    assert (big_cache[0] == 0x5A).all()
    for lp in range(num_pages):
        assert torch.equal(big_cache[high_pages[lp]], low_cache[low_pages[lp]])

    # Compare sparse_gqa output on low pages vs >4 GiB high pages -> MUST BE BITWISE IDENTICAL!
    rows = 4
    q_test = q_low[:rows].contiguous()
    pos_test = torch.tensor([63, 127, 191, 255], dtype=torch.int64, device=device)
    sel_test = torch.full((rows, g.sparse_topk), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        n = int(pos_test[r].item()) + 1
        sel_test[r, :n] = torch.arange(n, dtype=torch.int32, device=device)

    low_table = torch.tensor([low_pages] * rows, dtype=torch.int32, device=device)
    high_table = torch.tensor([high_pages] * rows, dtype=torch.int32, device=device)
    scratch = torch.empty(sparse_gqa_scratch_bytes(g, rows, route=route, plan_rows=4), dtype=torch.uint8, device=device)
    out_low = torch.empty(rows, g.heads * 256, dtype=torch.bfloat16, device=device)
    out_big = torch.empty_like(out_low)

    gqa_prog.launch(q_test, low_cache, pos_test, low_table, sel_test, out_low, scratch, scalars=(rows, 4, 4, 4))
    gqa_prog.launch(q_test, big_cache, pos_test, high_table, sel_test, out_big, scratch, scalars=(rows, 4, 4, 4))
    torch.cuda.synchronize()
    assert torch.equal(out_big, out_low)
    assert torch.isfinite(out_big).all() and torch.count_nonzero(out_big) > 0
    assert (big_cache[0] == 0x5A).all()


# ---------------------------------------------------------------------------
# GPU: Strict spec == decode Bitwise Equality (rows = 1..64) + CUDA Graphs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", BMS_FORMATS)
@pytest.mark.parametrize(
    "geom_kind,plan_rows",
    [("qwen4_moe", 64), ("qwen4", 1), ("qwen4", 4), ("qwen4", 64)],
)
def test_qwen4_bms_spec_eq_decode_and_cuda_graph(fmt: str, geom_kind: str, plan_rows: int) -> None:
    """Prove strict spec == decode bitwise invariance for rows=1,2,4,8,16,32,64 + graph replay."""
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels, integer_page_layout
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT
    from b12x.integration.cuteafd._common import QWEN4_MOE
    from b12x.integration.cuteafd.gqa_bms_seal import compile_gqa_bms_seal_aot
    from b12x.integration.cuteafd.qwen4_attention import (
        compile_qwen4_attn_post_aot,
        compile_qwen4_sparse_gqa_aot,
        sparse_gqa_scratch_bytes,
    )

    g = QWEN4_MOE if geom_kind == "qwen4_moe" else QWEN38_FLASH_NEXT
    device = torch.device("cuda")
    torch.manual_seed(4028)

    num_pages = 4
    total_tokens = num_pages * 64  # 256 tokens
    page_layout = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    channels = integer_bms_channels(
        __import__("b12x.attention._shared.gqa_int_cache", fromlist=["integer_record_layout"]).integer_record_layout(
            g.kv_heads, g.head_dim, g.head_dim, fmt
        )
    )
    stride = page_layout.page_stride_bytes

    # Compile all programs BEFORE kernel_resolution_guard & graph capture!
    post_prog = compile_qwen4_attn_post_aot(g, max_rows=total_tokens, kv_format=fmt)
    post_live = compile_qwen4_attn_post_aot(g, max_rows=64, kv_format=fmt, live_rows=True)
    seal_prog = compile_gqa_bms_seal_aot(kv_heads=g.kv_heads, head_dim=g.head_dim, kv_format=fmt)
    gqa_decode = compile_qwen4_sparse_gqa_aot(g, max_rows=64, kv_format=fmt, route="decode")
    gqa_decode_live = compile_qwen4_sparse_gqa_aot(
        g, max_rows=64, kv_format=fmt, route="decode", live_rows=True
    )

    proj = _make_biased_proj(total_tokens, g.attn_in_width, device=device, seed=55)
    norms = [(torch.randn(d, device=device) * 0.1).bfloat16() for d in (256, 256, 128, 128)]
    rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
    block_rope = (rope // 4) * 4
    kv_slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    pool_slots = torch.full((total_tokens,), -1, dtype=torch.int64, device=device)
    stage_slots = torch.cat([torch.full((64,), p, dtype=torch.int32, device=device) for p in range(num_pages)])

    cache = torch.full((num_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    staging = torch.empty((num_pages, 64, channels), dtype=torch.bfloat16, device=device)
    raw = torch.zeros(total_tokens, 128, dtype=torch.bfloat16, device=device)
    idx_cache = torch.zeros(num_pages * 16, 128, dtype=torch.bfloat16, device=device)
    q_all = torch.empty(total_tokens, g.heads, 256, dtype=torch.bfloat16, device=device)
    gate_all = torch.empty(total_tokens, g.heads * 256, dtype=torch.bfloat16, device=device)
    iq_all = torch.empty(total_tokens, g.index_heads, 128, dtype=torch.bfloat16, device=device)

    # 64 verify queries inside open page 3 (positions 192..255) attending sealed pages 0..2 + open page 3.
    queries = torch.randn(64, g.heads, 256, dtype=torch.bfloat16, device=device)
    positions = torch.arange(192, 256, dtype=torch.int64, device=device)
    table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    indices = torch.full((64, g.sparse_topk), -1, dtype=torch.int32, device=device)
    for r in range(64):
        n = int(positions[r].item()) + 1
        indices[r, :n] = torch.arange(n, dtype=torch.int32, device=device)

    phys_route = "prefill" if geom_kind == "qwen4_moe" else "decode"
    scratch = torch.empty(
        sparse_gqa_scratch_bytes(g, 64, route=phys_route, plan_rows=plan_rows),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.empty(64, g.heads * 256, dtype=torch.bfloat16, device=device)
    d_live = torch.tensor([64], dtype=torch.int32, device=device)

    with kernel_resolution_guard("Qwen4 BMS spec == decode & graphs"):
        # Populate all 4 pages as open first (launch_rows disabled).
        post_prog.launch(
            proj, *norms, rope, block_rope, kv_slots, pool_slots,
            cache, raw, idx_cache, q_all, gate_all, iq_all,
            staging, stage_slots, None, scalars=(total_tokens, 64 * channels, 0),
        )
        torch.cuda.synchronize()

        # Capture CUDA graph of decode attention (with live_rows_ptr) BEFORE sealing pages 0, 1, 2!
        gqa_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gqa_graph):
            gqa_decode_live.launch(
                queries, cache, positions, table, indices, out, scratch, d_live,
                scalars=(64, 4, 0, plan_rows),
            )

        # Replay the SAME captured graph across 3 consecutive direct page seals (pages 0, 1, 2),
        # keeping page 3 open. Every step must match eager bitwise with 0 allocations!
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
            gqa_graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc
            graph_out = out.clone()

            eager_out = torch.empty_like(out)
            gqa_decode.launch(
                queries, cache, positions, table, indices, eager_out, scratch,
                scalars=(64, 4, 0, plan_rows),
            )
            torch.cuda.synchronize()
            assert torch.equal(graph_out, eager_out), (geom_kind, fmt, plan_rows, seal_page)

        # Strict spec == decode bitwise equality across rows = 1, 2, 4, 8, 16, 32, 64 on mixed sealed+open!
        decode_ref = torch.empty_like(out)
        for r in range(64):
            gqa_decode.launch(
                queries[r : r + 1], cache, positions[r : r + 1], table, indices[r : r + 1],
                decode_ref[r : r + 1], scratch, scalars=(1, 4, 0, plan_rows),
            )
        torch.cuda.synchronize()
        assert torch.isfinite(decode_ref).all() and torch.count_nonzero(decode_ref) > 0

        for width in (1, 2, 4, 8, 16, 32, 64):
            out.fill_(float("nan"))
            gqa_decode.launch(
                queries[:width], cache, positions[:width], table, indices[:width],
                out[:width], scratch, scalars=(width, 4, 0, plan_rows),
            )
            torch.cuda.synchronize()
            assert torch.equal(out[:width], decode_ref[:width]), (
                f"spec == decode mismatch at width={width} ({geom_kind}, {fmt}, plan_rows={plan_rows})"
            )

            # Also verify live_rows graph replay at each dynamic width!
            d_live.fill_(width)
            out.fill_(float("nan"))
            alloc = torch.cuda.memory_allocated()
            gqa_graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == alloc
            assert torch.equal(out[:width], decode_ref[:width])
            if width < 64:
                assert torch.isnan(out[width:]).all()

        # Also verify CUDA graph capture/replay of Qwen4AttnPost (live_rows=True) writing open page 3.
        post_q = torch.empty(64, g.heads, 256, dtype=torch.bfloat16, device=device)
        post_gate = torch.empty(64, g.heads * 256, dtype=torch.bfloat16, device=device)
        post_iq = torch.empty(64, g.index_heads, 128, dtype=torch.bfloat16, device=device)
        p3_slots = kv_slots[192:256].contiguous()
        p3_stage_slots = stage_slots[192:256].contiguous()
        post_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(post_graph):
            post_live.launch(
                proj[192:256], *norms, rope[192:256], block_rope[192:256], p3_slots, pool_slots[192:256],
                cache, raw, idx_cache, post_q, post_gate, post_iq,
                staging, p3_stage_slots, None, d_live, scalars=(64, 64 * channels, 0),
            )
        ref_p3 = cache[3].clone()
        ref_stage3 = staging[3].clone()
        cache[3].fill_(0xFF)
        staging[3].fill_(float("nan"))
        d_live.fill_(64)
        alloc = torch.cuda.memory_allocated()
        post_graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == alloc
        assert torch.equal(cache[3], ref_p3)
        assert torch.equal(staging[3].view(torch.int16), ref_stage3.view(torch.int16))


# ---------------------------------------------------------------------------
# GPU: Review #1152 N1 (#403 Parity), N2 (OOB page_id Guard), N3 (Host Stride Guards)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kv_heads,k_dim,v_dim,kv_format",
    [
        (2, 256, 256, "i4m"),
        (2, 256, 256, "i8:i4m"),
        (4, 192, 128, "i4m"),
        (4, 128, 0, "i4m"),
    ],
)
def test_gqa_bms_seal_aot_matches_403_kernels_byte_for_byte(
    kv_heads: int, k_dim: int, v_dim: int, kv_format: str
) -> None:
    """N1: Verify gqa_bms_seal.py AOT programs match #403 kv_int_quant.py kernels byte-for-byte."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import integer_bms_channels
    from b12x.attention._shared.kv_int_quant import (
        allocate_bms_kv_cache,
        gqa_bms_page_layout,
        gqa_record_layout,
        pack_gqa_bms_open_kv,
        seal_gqa_bms_pages,
        seal_gqa_bms_pages_from_kv,
    )
    from b12x.integration.cuteafd.gqa_bms_seal import (
        compile_gqa_bms_open_pack_aot,
        compile_gqa_bms_seal_aot,
        compile_gqa_bms_seal_from_kv_aot,
        compile_gqa_bms_seal_from_launch_rows_aot,
    )

    device = torch.device("cuda")
    k_fmt, _, v_fmt = kv_format.partition(":")
    layout = gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt or k_fmt if v_dim > 0 else "bf16")
    page_layout = gqa_bms_page_layout(layout, page_rows=64)
    channels = integer_bms_channels(layout)

    def _strided_view(raw: torch.Tensor) -> torch.Tensor:
        return torch.as_strided(
            raw,
            size=(raw.shape[0], page_layout.page_rows, page_layout.record_bytes),
            stride=(page_layout.page_stride_bytes, page_layout.record_bytes, 1),
        )

    num_pages = 3
    pool_pages = 5
    k, v = _make_adversarial_kv(num_pages * 64, kv_heads, k_dim, v_dim, device=device, seed=1152 + kv_heads)

    phys_pages = [3, 1, 2]
    src_slots = [2, 0, 1]
    phys_slots = torch.cat([torch.arange(p * 64, p * 64 + 64, dtype=torch.int64, device=device) for p in phys_pages])
    stage_slots = torch.cat([torch.full((64,), s, dtype=torch.int32, device=device) for s in src_slots])
    seal_slots = torch.tensor(src_slots, dtype=torch.int32, device=device)
    seal_pages = torch.tensor(phys_pages, dtype=torch.int32, device=device)
    tok_starts = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)

    # 1. Open-pack parity vs #403 pack_gqa_bms_open_kv.
    pool_403, view_403 = allocate_bms_kv_cache(pool_pages, page_layout, device=device, fill=0xEE)
    pool_aot = pool_403.clone()
    stage_403 = torch.full((3, 64, channels), 1.25, dtype=torch.bfloat16, device=device)
    stage_aot = stage_403.clone()

    pack_gqa_bms_open_kv(k, v, view_403, stage_403, phys_slots, stage_slots, layout)
    open_prog = compile_gqa_bms_open_pack_aot(kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format)
    if v is not None:
        open_prog.launch(k, v, pool_aot, stage_aot, phys_slots, stage_slots, scalars=(64 * channels, pool_pages, 192))
    else:
        open_prog.launch(k, pool_aot, stage_aot, phys_slots, stage_slots, scalars=(64 * channels, pool_pages, 192))
    torch.cuda.synchronize()

    assert torch.equal(pool_aot, pool_403)
    assert torch.equal(stage_aot.view(torch.int16), stage_403.view(torch.int16))

    # 2. Staging seal parity vs #403 seal_gqa_bms_pages.
    pool_seal_403 = pool_403.clone()
    pool_seal_aot = pool_403.clone()
    seal_gqa_bms_pages(stage_403, _strided_view(pool_seal_403), seal_slots, seal_pages, layout)
    seal_prog = compile_gqa_bms_seal_aot(kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format)
    seal_prog.launch(stage_aot, pool_seal_aot, seal_slots, seal_pages, scalars=(64 * channels, pool_pages, 3))
    torch.cuda.synchronize()
    assert torch.equal(pool_seal_aot, pool_seal_403)

    # 3. Direct KV seal & packed launch_rows seal parity vs #403 seal_gqa_bms_pages_from_kv.
    pool_kv_403 = pool_403.clone()
    pool_kv_aot = pool_403.clone()
    pool_lr_aot = pool_403.clone()
    seal_gqa_bms_pages_from_kv(
        None if kv_format == "i8:i4m" else k,
        None if v_dim == 0 else v,
        _strided_view(pool_kv_403),
        tok_starts,
        seal_pages,
        layout,
    )
    direct_prog = compile_gqa_bms_seal_from_kv_aot(kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format)
    if kv_format == "i4m" and v is not None:
        direct_prog.launch(k, v, pool_kv_aot, tok_starts, seal_pages, scalars=(pool_pages, 3))
        launch_rows = torch.cat([k.reshape(-1, kv_heads * k_dim), v.reshape(-1, kv_heads * v_dim)], dim=1).contiguous()
    elif kv_format == "i8:i4m":
        assert v is not None
        direct_prog.launch(v, pool_kv_aot, tok_starts, seal_pages, scalars=(pool_pages, 3))
        launch_rows = v.reshape(-1, kv_heads * v_dim).contiguous()
    else:
        direct_prog.launch(k, pool_kv_aot, tok_starts, seal_pages, scalars=(pool_pages, 3))
        launch_rows = k.reshape(-1, kv_heads * k_dim).contiguous()

    lr_prog = compile_gqa_bms_seal_from_launch_rows_aot(
        kv_heads=kv_heads, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )
    lr_prog.launch(launch_rows, pool_lr_aot, tok_starts, seal_pages, scalars=(pool_pages, 3))
    torch.cuda.synchronize()

    assert torch.equal(pool_kv_aot, pool_kv_403)
    assert torch.equal(pool_lr_aot, pool_kv_403)
    assert torch.equal(pool_lr_aot, pool_seal_403)


@pytest.mark.parametrize("fmt", BMS_FORMATS)
def test_gqa_bms_oob_page_id_and_stride_alignment_guards(fmt: str) -> None:
    """N2 + N3: Prove OOB page_id >= num_pages skips safely with 0 writes and host stride checks reject misalignment."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import (
        integer_bms_channels,
        integer_page_layout,
        integer_record_layout,
    )
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, seal_gqa_bms_page_torch
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd.gqa_bms_seal import (
        compile_gqa_bms_open_pack_aot,
        compile_gqa_bms_seal_aot,
        compile_gqa_bms_seal_from_kv_aot,
        compile_gqa_bms_seal_from_launch_rows_aot,
    )
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_post_aot

    device = torch.device("cuda")
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    page_layout = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    channels = integer_bms_channels(layout)
    stride = page_layout.page_stride_bytes

    k, v = _make_adversarial_kv(64, g.kv_heads, g.head_dim, g.head_dim, device=device, seed=222)
    assert v is not None
    staging = torch.empty((2, 64, channels), dtype=torch.bfloat16, device=device)
    if fmt == "i4m":
        launch_rows = torch.cat([k.reshape(64, 512), v.reshape(64, 512)], dim=1).contiguous()
    else:
        launch_rows = v.reshape(64, 512).contiguous()
    staging[0].copy_(launch_rows)
    staging[1].copy_(launch_rows)

    kw = dict(kv_heads=g.kv_heads, head_dim=g.head_dim, kv_format=fmt)
    seal_prog = compile_gqa_bms_seal_aot(**kw)
    lr_prog = compile_gqa_bms_seal_from_launch_rows_aot(**kw)
    kv_prog = compile_gqa_bms_seal_from_kv_aot(**kw)
    open_prog = compile_gqa_bms_open_pack_aot(**kw)
    post_prog = compile_qwen4_attn_post_aot(g, max_rows=64, kv_format=fmt)

    # N2: Allocate a 5-page backing buffer filled with sentinel 0x5A, expose only num_pages=3 to the kernels,
    # and include OOB page_ids [3, 4, 1<<29] alongside in-bounds page 1 and negative -1.
    num_pages = 3
    backing = torch.full((5, stride), 0x5A, dtype=torch.uint8, device=device)
    backing[1, : page_layout.headers_offset].copy_(pack_gqa_record_torch(k, v, layout).reshape(-1))
    backing[1, page_layout.headers_offset :].zero_()
    want_sealed = seal_gqa_bms_page_torch(k, v, layout)

    src_slots = torch.tensor([0, 0, 1, 1, 0], dtype=torch.int32, device=device)
    tok_starts = torch.tensor([0, 0, 0, 0, 0], dtype=torch.int32, device=device)
    oob_pages = torch.tensor([1, 3, 4, 1 << 29, -1], dtype=torch.int32, device=device)

    for label, run in (
        ("staging", lambda buf: seal_prog.launch(staging, buf[:num_pages], src_slots, oob_pages, scalars=(64 * channels, num_pages, 5))),
        ("launch_rows", lambda buf: lr_prog.launch(launch_rows, buf[:num_pages], tok_starts, oob_pages, scalars=(num_pages, 5))),
        ("from_kv", lambda buf: kv_prog.launch(*( (k, v) if fmt == "i4m" else (v,) ), buf[:num_pages], tok_starts, oob_pages, scalars=(num_pages, 5))),
    ):
        buf = backing.clone()
        run(buf)
        torch.cuda.synchronize()
        assert torch.equal(buf[1], want_sealed), label
        assert (buf[0] == 0x5A).all() and (buf[2] == 0x5A).all(), label
        assert (buf[3] == 0x5A).all() and (buf[4] == 0x5A).all(), f"{label} wrote OOB page_id >= num_pages!"

    # Also verify open_pack skips slot >= num_pages * 64 with 0 writes.
    open_buf = torch.full((5, stride), 0x5A, dtype=torch.uint8, device=device)
    open_stage = torch.full((2, 64, channels), 9.0, dtype=torch.bfloat16, device=device)
    open_slots = torch.tensor([64, 3 * 64, 4 * 64 + 7, (1 << 29) * 64, -1], dtype=torch.int64, device=device)
    open_stage_slots = torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32, device=device)
    open_prog.launch(k[:5], v[:5], open_buf[:num_pages], open_stage, open_slots, open_stage_slots, scalars=(64 * channels, num_pages, 5))
    torch.cuda.synchronize()
    assert (open_buf[0] == 0x5A).all() and (open_buf[2] == 0x5A).all()
    assert (open_buf[3] == 0x5A).all() and (open_buf[4] == 0x5A).all()
    assert (open_stage[1] == 9.0).all()

    # N3: Host validation on .launch() rejects staging_slot_stride % 8 != 0 and invalid launch_rows_stride.
    with pytest.raises(ValueError, match="multiple of 8"):
        seal_prog.launch(staging, backing[:num_pages], src_slots[:1], oob_pages[:1], scalars=(64 * channels + 4, num_pages, 1))
    with pytest.raises(ValueError, match="multiple of 8"):
        open_prog.launch(k[:1], v[:1], open_buf[:num_pages], open_stage, open_slots[:1], open_stage_slots[:1], scalars=(64 * channels + 2, num_pages, 1))
    with pytest.raises(ValueError, match="num_pages"):
        lr_prog.launch(launch_rows, backing[:num_pages], tok_starts[:1], oob_pages[:1], scalars=(-1, 1))

    proj = torch.zeros(1, g.attn_in_width, dtype=torch.bfloat16, device=device)
    norms = [torch.zeros(d, dtype=torch.bfloat16, device=device) for d in (256, 256, 128, 128)]
    rope = torch.zeros(1, 3, dtype=torch.int32, device=device)
    z_i64 = torch.tensor([0], dtype=torch.int64, device=device)
    z_i32 = torch.tensor([0], dtype=torch.int32, device=device)
    raw = torch.zeros(64, 128, dtype=torch.bfloat16, device=device)
    idx_c = torch.zeros(1, 128, dtype=torch.bfloat16, device=device)
    q_o = torch.empty(1, g.heads, 256, dtype=torch.bfloat16, device=device)
    g_o = torch.empty(1, g.heads * 256, dtype=torch.bfloat16, device=device)
    iq_o = torch.empty(1, g.index_heads, 128, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="staging_slot_stride"):
        post_prog.launch(
            proj, *norms, rope, rope, z_i64, z_i64, backing[:num_pages], raw, idx_c, q_o, g_o, iq_o,
            staging, z_i32, None, scalars=(1, 64 * channels + 4, 0),
        )
    with pytest.raises(ValueError, match="launch_rows_stride"):
        post_prog.launch(
            proj, *norms, rope, rope, z_i64, z_i64, backing[:num_pages], raw, idx_c, q_o, g_o, iq_o,
            staging, z_i32, launch_rows[:1], scalars=(1, 64 * channels, channels + 8),
        )
    with pytest.raises(ValueError, match="launch_rows_stride"):
        post_prog.launch(
            proj, *norms, rope, rope, z_i64, z_i64, backing[:num_pages], raw, idx_c, q_o, g_o, iq_o,
            staging, z_i32, launch_rows[:1], scalars=(1, 64 * channels, channels - 8),
        )


# ---------------------------------------------------------------------------
# GPU: Review #1152 I1 — Cold-Replay / Page-Crossing Staging Hazard & Split Proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", BMS_FORMATS)
def test_qwen4_bms_page_crossing_staging_hazard_and_split_contract(fmt: str) -> None:
    """I1: Negative proof of unsplit page-crossing overwrite + positive proof of split-and-seal reusing 1 slot."""
    require_b12x()
    from b12x.attention._shared.gqa_int_cache import (
        integer_bms_channels,
        integer_page_layout,
        integer_record_layout,
    )
    from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, seal_gqa_bms_page_torch
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd.gqa_bms_seal import compile_gqa_bms_seal_aot
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_post_aot

    device = torch.device("cuda")
    torch.manual_seed(115201)
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    page_layout = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    channels = integer_bms_channels(layout)
    stride = page_layout.page_stride_bytes

    total_tokens = 128  # Page N (0..64) and Page N+1 (64..128)
    phys_pages = [2, 1]  # non-contiguous physical pages
    pool_pages = 4
    proj = _make_biased_proj(total_tokens, g.attn_in_width, device=device, seed=4121)
    norms = [(torch.randn(d, device=device) * 0.1).bfloat16() for d in (256, 256, 128, 128)]
    rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
    block_rope = (rope // 4) * 4
    kv_slots = torch.cat([torch.arange(p * 64, p * 64 + 64, dtype=torch.int64, device=device) for p in phys_pages])
    pool_slots = torch.full((total_tokens,), -1, dtype=torch.int64, device=device)

    # Reference post-RoPE BF16 K and V for both pages.
    bf16_cache = torch.zeros((pool_pages, 64 * g.kv_record_bytes("bf16")), dtype=torch.uint8, device=device)
    raw_ref = torch.zeros(pool_pages * 64, 128, dtype=torch.bfloat16, device=device)
    idx_ref = torch.zeros(total_tokens // 4, 128, dtype=torch.bfloat16, device=device)
    q_tmp = torch.empty(total_tokens, g.heads, 256, dtype=torch.bfloat16, device=device)
    gate_tmp = torch.empty(total_tokens, g.heads * 256, dtype=torch.bfloat16, device=device)
    iq_tmp = torch.empty(total_tokens, g.index_heads, 128, dtype=torch.bfloat16, device=device)
    bf16_post = compile_qwen4_attn_post_aot(g, max_rows=total_tokens, kv_format="bf16")
    bf16_post.launch(
        proj, *norms, rope, block_rope, kv_slots, pool_slots,
        bf16_cache, raw_ref, idx_ref, q_tmp, gate_tmp, iq_tmp, scalars=(total_tokens,),
    )
    torch.cuda.synchronize()
    bf16_pages = bf16_cache.view(torch.bfloat16).reshape(pool_pages, 64, 2, g.kv_heads, g.head_dim)
    k_ref = torch.cat([bf16_pages[p, :, 0] for p in phys_pages], dim=0).contiguous()
    v_ref = torch.cat([bf16_pages[p, :, 1] for p in phys_pages], dim=0).contiguous()
    want_page0 = seal_gqa_bms_page_torch(k_ref[:64], v_ref[:64], layout)
    want_page1 = seal_gqa_bms_page_torch(k_ref[64:], v_ref[64:], layout)

    bms_post = compile_qwen4_attn_post_aot(g, max_rows=64, kv_format=fmt)
    seal_prog = compile_gqa_bms_seal_aot(kv_heads=g.kv_heads, head_dim=g.head_dim, kv_format=fmt)

    # Strictly 1 persistent staging slot (shape [1, 64, C]).
    def _init_prefix_62():
        cache = torch.full((pool_pages, stride), 0xFF, dtype=torch.uint8, device=device)
        cache[0].fill_(0x5A)
        staging = torch.full((1, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
        raw = torch.zeros_like(raw_ref)
        idx_c = torch.zeros_like(idx_ref)
        s0 = torch.zeros(62, dtype=torch.int32, device=device)
        bms_post.launch(
            proj[:62], *norms, rope[:62], block_rope[:62], kv_slots[:62], pool_slots[:62],
            cache, raw, idx_c, q_tmp[:62], gate_tmp[:62], iq_tmp[:62],
            staging, s0, None, scalars=(62, 64 * channels, 0),
        )
        torch.cuda.synchronize()
        return cache, staging, raw, idx_c

    # 1. NEGATIVE PROOF: unsplit page-crossing chunk [62, 63, 64, 65] sharing staging_slot=0
    #    overwrites staging[0, 0:2] with page N+1's rows before page N seals!
    neg_cache, neg_stage, neg_raw, neg_idx = _init_prefix_62()
    orig_rows_0_2 = neg_stage[0, :2].clone()
    cross_slice = slice(62, 66)  # 62, 63 on page N; 64, 65 (in_page 0, 1) on page N+1
    bms_post.launch(
        proj[cross_slice], *norms, rope[cross_slice], block_rope[cross_slice],
        kv_slots[cross_slice], pool_slots[cross_slice],
        neg_cache, neg_raw, neg_idx, q_tmp[:4], gate_tmp[:4], iq_tmp[:4],
        neg_stage, torch.zeros(4, dtype=torch.int32, device=device), None,
        scalars=(4, 64 * channels, 0),
    )
    seal_prog.launch(
        neg_stage, neg_cache,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([phys_pages[0]], dtype=torch.int32, device=device),
        scalars=(64 * channels, pool_pages, 1),
    )
    torch.cuda.synchronize()
    # Rows 0..2 of staging[0] were overwritten by page N+1's rows 64..66!
    assert not torch.equal(neg_stage[0, :2].view(torch.int16), orig_rows_0_2.view(torch.int16))
    # Sealing page N from corrupted staging[0] MUST NOT match Torch oracle for page N!
    assert not torch.equal(neg_cache[phys_pages[0]], want_page0)

    # 2. POSITIVE PROOF: split exact same [62, 63, 64, 65] chunk at page boundary:
    #    [62..64] -> seal page N -> [64..66] on page N+1 reusing the exact same staging_slot=0!
    pos_cache, pos_stage, pos_raw, pos_idx = _init_prefix_62()
    # Chunk A: [62, 63] completes page N in staging[0].
    bms_post.launch(
        proj[62:64], *norms, rope[62:64], block_rope[62:64], kv_slots[62:64], pool_slots[62:64],
        pos_cache, pos_raw, pos_idx, q_tmp[:2], gate_tmp[:2], iq_tmp[:2],
        pos_stage, torch.zeros(2, dtype=torch.int32, device=device), None,
        scalars=(2, 64 * channels, 0),
    )
    # Seal page N from staging[0] before touching page N+1.
    seal_prog.launch(
        pos_stage, pos_cache,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([phys_pages[0]], dtype=torch.int32, device=device),
        scalars=(64 * channels, pool_pages, 1),
    )
    # Chunk B: [64, 65] opens page N+1, reusing the SAME staging_slot=0!
    bms_post.launch(
        proj[64:66], *norms, rope[64:66], block_rope[64:66], kv_slots[64:66], pool_slots[64:66],
        pos_cache, pos_raw, pos_idx, q_tmp[:2], gate_tmp[:2], iq_tmp[:2],
        pos_stage, torch.zeros(2, dtype=torch.int32, device=device), None,
        scalars=(2, 64 * channels, 0),
    )
    torch.cuda.synchronize()
    # Verify open page N+1 right after chunk B has zeroed headers and exact K1 records for rows 0..2.
    assert torch.count_nonzero(pos_cache[phys_pages[1], page_layout.headers_offset :]) == 0
    want_open_p1 = pack_gqa_record_torch(k_ref[64:66], v_ref[64:66], layout)
    assert torch.equal(
        pos_cache[phys_pages[1], : 2 * layout.record_bytes].view(2, layout.record_bytes),
        want_open_p1,
    )
    # Complete remaining 62 tokens [66..128] of page N+1 into staging[0] and seal page N+1!
    bms_post.launch(
        proj[66:128], *norms, rope[66:128], block_rope[66:128], kv_slots[66:128], pool_slots[66:128],
        pos_cache, pos_raw, pos_idx, q_tmp[:62], gate_tmp[:62], iq_tmp[:62],
        pos_stage, torch.zeros(62, dtype=torch.int32, device=device), None,
        scalars=(62, 64 * channels, 0),
    )
    seal_prog.launch(
        pos_stage, pos_cache,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([phys_pages[1]], dtype=torch.int32, device=device),
        scalars=(64 * channels, pool_pages, 1),
    )
    torch.cuda.synchronize()

    # BOTH sealed pages match Torch oracle BYTE-FOR-BYTE using 1 staging slot!
    assert torch.equal(pos_cache[phys_pages[0]], want_page0)
    assert torch.equal(pos_cache[phys_pages[1]], want_page1)
    assert (pos_cache[0] == 0x5A).all()


# ---------------------------------------------------------------------------
# GPU: Review #1152 I2 Option (a) — Mixed Prefill E2E (1 Staging Slot + BmsLaunchRows)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", BMS_FORMATS)
def test_qwen4_bms_mixed_prefill_single_staging_slot_e2e(fmt: str) -> None:
    """I2 Option (a): Prefix-cached 37 tokens + 160-token prefill across P0/P1/P2/P3 with strictly 1 staging slot.

    Follows CuteAFD's BmsLaunchRows + prefill_unit_end / prefill_stages contract:
      - Prefix restored: 37 tokens on P0 in open cache + staging[0, 0:37] (staging.shape == [1, 64, C]).
      - Unit 1 (mid-page resume 37..64, 27 tokens): staging_slots=0 completes P0 -> seal P0 from staging[0].
      - Unit 2 (aligned prefill 64..197, 133 tokens in ONE Qwen4AttnPost launch):
          * P1 (64..128) & P2 (128..192): staging_slots=-1 (skip persistent staging), written to launch_rows[0:128],
            then sealed in ONE launch via qwen4moe_bms_seal_from_kv_{tag}!
          * P3 (192..197, 5 trailing open tokens): staging_slots=0 reuses staging[0, 0:5] after P0 sealed!
      - Verifies exact Torch oracle bytes across ALL 4 pages (P0, P1, P2 sealed + P3 open),
        attention accuracy over all 197 tokens, and seamless decode completion (59 rows, launch_rows=None,
        launch_rows_stride=0) sealing P3 byte-exact!
    """
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.gqa_int_cache import (
        integer_bms_channels,
        integer_page_layout,
        integer_record_layout,
    )
    from b12x.attention._shared.kv_int_quant import (
        pack_gqa_record_torch,
        seal_gqa_bms_page_torch,
        unpack_gqa_bms_page_torch,
        unpack_gqa_record_torch,
    )
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_post_aot
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

    device = torch.device("cuda")
    torch.manual_seed(115202)
    tag = fmt.replace(":", "_")
    layout = integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    page_layout = integer_page_layout(g.kv_heads, g.head_dim, g.head_dim, fmt)
    channels = integer_bms_channels(layout)
    stride = page_layout.page_stride_bytes

    total_tokens = 256  # 4 full pages: 37 prefix + 160 prefill (=197) + 59 decode (=256)
    phys_pages = [4, 2, 5, 1]  # non-contiguous physical pages with sentinel page 0
    pool_pages = 7
    proj = _make_biased_proj(total_tokens, g.attn_in_width, device=device, seed=4122, include_adversarial=True)
    norms = [(torch.randn(d, device=device) * 0.1).bfloat16() for d in (256, 256, 128, 128)]
    rope = torch.arange(total_tokens, dtype=torch.int32, device=device)[:, None].expand(-1, 3).contiguous()
    block_rope = (rope // 4) * 4
    kv_slots = torch.cat([torch.arange(p * 64, p * 64 + 64, dtype=torch.int64, device=device) for p in phys_pages])
    pool_slots = torch.full((total_tokens,), -1, dtype=torch.int64, device=device)

    # Ground-truth post-RoPE BF16 K/V and queries for all 256 tokens.
    bf16_cache = torch.zeros((pool_pages, 64 * g.kv_record_bytes("bf16")), dtype=torch.uint8, device=device)
    raw_ref = torch.zeros(pool_pages * 64, 128, dtype=torch.bfloat16, device=device)
    idx_ref = torch.zeros(total_tokens // 4, 128, dtype=torch.bfloat16, device=device)
    q_ref = torch.empty(total_tokens, g.heads, 256, dtype=torch.bfloat16, device=device)
    gate_ref = torch.empty(total_tokens, g.heads * 256, dtype=torch.bfloat16, device=device)
    iq_ref = torch.empty(total_tokens, g.index_heads, 128, dtype=torch.bfloat16, device=device)
    bf16_post = compile_qwen4_attn_post_aot(g, max_rows=total_tokens, kv_format="bf16")
    bf16_post.launch(
        proj, *norms, rope, block_rope, kv_slots, pool_slots,
        bf16_cache, raw_ref, idx_ref, q_ref, gate_ref, iq_ref, scalars=(total_tokens,),
    )
    torch.cuda.synchronize()
    bf16_pages = bf16_cache.view(torch.bfloat16).reshape(pool_pages, 64, 2, g.kv_heads, g.head_dim)
    k_ref = torch.cat([bf16_pages[p, :, 0] for p in phys_pages], dim=0).contiguous()
    v_ref = torch.cat([bf16_pages[p, :, 1] for p in phys_pages], dim=0).contiguous()

    # Compile real qwen4moe_core BMS exports!
    post_prog = compile_qwen4moe_core(f"qwen4moe_attn_post_kv_{tag}")
    seal_staging_prog = compile_qwen4moe_core(f"qwen4moe_bms_seal_kv_{tag}")
    seal_launch_prog = compile_qwen4moe_core(f"qwen4moe_bms_seal_from_kv_{tag}")
    gqa_prefill_prog = compile_qwen4moe_core(f"qwen4moe_sparse_gqa_kv_{tag}_m4096")

    # Strictly 1 persistent staging slot for the ENTIRE request (multi-layer strided [1, num_layers, 64, C]).
    num_layers = 3
    staging_all = torch.full((1, num_layers, 64, channels), float("nan"), dtype=torch.bfloat16, device=device)
    staging_layer = staging_all[:, 1]
    slot_stride_elems = num_layers * 64 * channels

    # Reusable per-launch BmsLaunchRows scratch (133 rows x C BF16).
    launch_rows = torch.full((133, channels), float("nan"), dtype=torch.bfloat16, device=device)

    bms_cache = torch.full((pool_pages, stride), 0xFF, dtype=torch.uint8, device=device)
    bms_cache[0].fill_(0x5A)
    bms_raw = torch.zeros_like(raw_ref)
    bms_idx = torch.zeros_like(idx_ref)
    bms_q = torch.empty_like(q_ref)
    bms_gate = torch.empty_like(gate_ref)
    bms_iq = torch.empty_like(iq_ref)

    with kernel_resolution_guard("mixed-prefill single staging slot E2E"):
        # Step 0: Prefix-cached partial leading page P0 (37 tokens in open cache + staging[0, 0:37]).
        post_prog.launch(
            proj[:37], *norms, rope[:37], block_rope[:37], kv_slots[:37], pool_slots[:37],
            bms_cache, bms_raw, bms_idx, bms_q[:37], bms_gate[:37], bms_iq[:37],
            staging_layer, torch.zeros(37, dtype=torch.int32, device=device), None,
            scalars=(37, slot_stride_elems, 0),
        )

        # Step 1: Prefill Unit 1 (mid-page resume 37..64, 27 tokens completing P0 -> staging_slots=0).
        post_prog.launch(
            proj[37:64], *norms, rope[37:64], block_rope[37:64], kv_slots[37:64], pool_slots[37:64],
            bms_cache, bms_raw, bms_idx, bms_q[37:64], bms_gate[37:64], bms_iq[37:64],
            staging_layer, torch.zeros(27, dtype=torch.int32, device=device), None,
            scalars=(27, slot_stride_elems, 0),
        )
        # Seal P0 from staging[0] BEFORE Unit 2 reuses staging[0] for P3!
        seal_staging_prog.launch(
            staging_layer, bms_cache,
            torch.tensor([0], dtype=torch.int32, device=device),
            torch.tensor([phys_pages[0]], dtype=torch.int32, device=device),
            scalars=(slot_stride_elems, pool_pages, 1),
        )

        # Step 2: Prefill Unit 2 (133 tokens: 64..197):
        #   - 128 interior tokens (P1, P2) have staging_slots=-1 (skip staging!) -> launch_rows[0:128]
        #   - 5 trailing open tokens (P3) have staging_slots=0 -> reuse staging[0, 0:5]!
        # Fill staging[0, 5:] with sentinel NaN to prove interior rows (staging_slots=-1) NEVER touch staging!
        staging_layer[0, 5:].fill_(float("nan"))
        unit2_stage_slots = torch.cat([
            torch.full((128,), -1, dtype=torch.int32, device=device),
            torch.zeros(5, dtype=torch.int32, device=device),
        ])
        post_prog.launch(
            proj[64:197], *norms, rope[64:197], block_rope[64:197], kv_slots[64:197], pool_slots[64:197],
            bms_cache, bms_raw, bms_idx, bms_q[64:197], bms_gate[64:197], bms_iq[64:197],
            staging_layer, unit2_stage_slots, launch_rows,
            scalars=(133, slot_stride_elems, channels),
        )
        # Seal BOTH interior complete pages P1 & P2 directly from launch_rows in ONE launch!
        seal_launch_prog.launch(
            launch_rows, bms_cache,
            torch.tensor([0, 64], dtype=torch.int32, device=device),
            torch.tensor([phys_pages[1], phys_pages[2]], dtype=torch.int32, device=device),
            scalars=(pool_pages, 2),
        )
        torch.cuda.synchronize()

    # Verify sentinel untouched & staging[0, 5:] untouched by the 128 interior rows (staging_slots == -1)!
    assert (bms_cache[0] == 0x5A).all()
    assert torch.isnan(staging_layer[0, 5:]).all()

    # Verify exact Torch oracle match across ALL 4 pages: P0, P1, P2 sealed + P3 open (5 tokens)!
    for lp in (0, 1, 2):
        want_sealed = seal_gqa_bms_page_torch(k_ref[lp * 64 : (lp + 1) * 64], v_ref[lp * 64 : (lp + 1) * 64], layout)
        assert torch.equal(bms_cache[phys_pages[lp]], want_sealed), f"sealed page P{lp} mismatch"

    want_p3_open = pack_gqa_record_torch(k_ref[192:197], v_ref[192:197], layout)
    assert torch.equal(
        bms_cache[phys_pages[3], : 5 * layout.record_bytes].view(5, layout.record_bytes),
        want_p3_open,
    )
    assert torch.count_nonzero(bms_cache[phys_pages[3], page_layout.headers_offset :]) == 0
    if fmt == "i4m":
        assert torch.equal(staging_layer[0, :5, :512].view(torch.int16), k_ref[192:197].reshape(5, 512).view(torch.int16))
        assert torch.equal(staging_layer[0, :5, 512:].view(torch.int16), v_ref[192:197].reshape(5, 512).view(torch.int16))
    else:
        assert torch.equal(staging_layer[0, :5].view(torch.int16), v_ref[192:197].reshape(5, 512).view(torch.int16))

    # Verify sparse GQA prefill attention over all 197 tokens (P0, P1, P2 sealed + P3 open 5 tokens)!
    kd_list, vd_list = [], []
    for lp in (0, 1, 2):
        kd, vd = unpack_gqa_bms_page_torch(bms_cache[phys_pages[lp]], layout)
        kd_list.append(kd)
        vd_list.append(vd)
    kd3, vd3 = unpack_gqa_record_torch(
        bms_cache[phys_pages[3], : 5 * layout.record_bytes].view(5, layout.record_bytes), layout
    )
    kd_all = torch.cat([*kd_list, kd3], dim=0)
    vd_all = torch.cat([*vd_list, vd3], dim=0)

    q_att = bms_q[192:197].contiguous()
    pos_att = torch.arange(192, 197, dtype=torch.int64, device=device)
    table = torch.tensor([phys_pages], dtype=torch.int32, device=device)
    sel = torch.full((5, g.sparse_topk), -1, dtype=torch.int32, device=device)
    for r in range(5):
        n = 192 + r + 1
        sel[r, :n] = torch.arange(n, dtype=torch.int32, device=device)
    scratch = torch.empty(gqa_prefill_prog.scratch_bytes(4096)["scratch"], dtype=torch.uint8, device=device)
    out_att = torch.empty(5, g.heads * 256, dtype=torch.bfloat16, device=device)
    gqa_prefill_prog.launch(q_att, bms_cache, pos_att, table, sel, out_att, scratch, scalars=(5, 4, 0, 5))
    torch.cuda.synchronize()

    heads_per_kv = g.heads // g.kv_heads
    for r in range(5):
        n = 192 + r + 1
        keys = kd_all[:n].double().repeat_interleave(heads_per_kv, dim=1)
        vals = vd_all[:n].double().repeat_interleave(heads_per_kv, dim=1)
        scores = torch.einsum("hd,thd->ht", q_att[r].double(), keys) / 16.0
        expected = torch.einsum("ht,thd->hd", scores.softmax(-1), vals).flatten()
        rel = (out_att[r].double() - expected).norm() / expected.norm()
        cos = F.cosine_similarity(out_att[r].double().unsqueeze(0), expected.unsqueeze(0)).item()
        assert torch.isfinite(out_att[r]).all() and rel < 0.01 and cos > 0.9999, (fmt, r, rel.item(), cos)

    # Step 3: Decode continuation completes P3 (59 tokens 197..256 with launch_rows=None, stride=0) and seals P3!
    post_prog.launch(
        proj[197:256], *norms, rope[197:256], block_rope[197:256], kv_slots[197:256], pool_slots[197:256],
        bms_cache, bms_raw, bms_idx, bms_q[197:256], bms_gate[197:256], bms_iq[197:256],
        staging_layer, torch.zeros(59, dtype=torch.int32, device=device), None,
        scalars=(59, slot_stride_elems, 0),
    )
    seal_staging_prog.launch(
        staging_layer, bms_cache,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([phys_pages[3]], dtype=torch.int32, device=device),
        scalars=(slot_stride_elems, pool_pages, 1),
    )
    torch.cuda.synchronize()
    want_p3_sealed = seal_gqa_bms_page_torch(k_ref[192:256], v_ref[192:256], layout)
    assert torch.equal(bms_cache[phys_pages[3]], want_p3_sealed)
    assert (bms_cache[0] == 0x5A).all()
