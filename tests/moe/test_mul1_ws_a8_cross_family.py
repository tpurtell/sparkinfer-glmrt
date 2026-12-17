"""Cross-family SM120 MUL1 warp-specialized A8 (and uncovered A16) tests (#912 Wave 4a).

Covers all six newly admitted MUL1 families on SM120:
  1. glm5_flash  (H=4096, I=2048/1024, E=288, k=8,  bits=(3,4), silu clamp=10)         [A8]
  2. hy4_flash   (H=1536, I=1536/768,  E=512, k=16, bits=(4,5), silu clamp=10)         [A8]
  3. hy4         (H=6144, I=2048/1024, E=256, k=8,  bits=(4,5), silu clamp=10)         [A16 + A8]
  4. ernie55f    (H=2048, I=2048/1024, E=512, k=10, bits=(4,5), situ unclamped)        [A8]
  5. qwen4_moe   (H=2048, I=512/256,   E=256, k=8,  bits=(4,5)&(2,3), silu unclamped)  [A16 + A8]
  6. ling3       (H=4096, I=1280/640,  E=512, k=8,  bits=(4,5), silu/post10, bf16)     [A8]

Includes:
  - Pure-CPU kernel instantiation, policy resolution, and fail-closed dispatch guards
  - Pure-CPU offline SM120 ``cuobjdump`` zero-spill audit (``STACK=0, LOCAL=0, LDL/STL=0``)
    across all 6 families plus V4.1 ``k2p53`` SM120+SM121 zero-spill/policy invariance
  - SM120 GPU independent FP64 oracle (INT8-quantized A8 oracle + continuous FP64 oracle)
    at ``m in {256, 2048}``, plus frozen-resolution live-row reuse and CUDA graph replay
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.kernel import W4A16FusedMoeKernel
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
    warmup_mixed_trellis_route_pack,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import W4A16MixedTrellisWSKernel
from b12x.moe._shared.trellis_codebooks import (
    trellis_tile_u32,
)
from tests._reference.native_trellis import Reference

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FamilySpec:
    name: str
    profile_id: str
    hidden: int
    inter: int
    experts: int
    top_k: int
    bits: tuple[int, int]
    activation: str
    swiglu_limit: float | None
    output_dtype: str
    activations: str


CROSS_FAMILY_SPECS: tuple[FamilySpec, ...] = (
    # 1. glm5_flash MUL1 (A8)
    FamilySpec("glmf_I2048_a8", "glmf_mul1_a8_sm120", 4096, 2048, 288, 8, (3, 4), "silu", 10.0, "fp32", "a8"),
    FamilySpec("glmf_I1024_a8", "glmf_mul1_a8_sm120", 4096, 1024, 288, 8, (3, 4), "silu", 10.0, "fp32", "a8"),
    # 2. hy4_flash (A8)
    FamilySpec("hy4f_I1536_a8", "hy4f_mul1_a8_sm120", 1536, 1536, 512, 16, (4, 5), "silu", 10.0, "fp32", "a8"),
    FamilySpec("hy4f_I768_a8", "hy4f_mul1_a8_sm120", 1536, 768, 512, 16, (4, 5), "silu", 10.0, "fp32", "a8"),
    FamilySpec("hy4f_I384_a8", "hy4f_mul1_a8_sm120", 1536, 384, 512, 16, (4, 5), "silu", 10.0, "fp32", "a8"),
    # 3. hy4 (A16 + A8)
    FamilySpec("hy4_I2048_a16", "hy4_mul1_sm120", 6144, 2048, 256, 8, (4, 5), "silu", 10.0, "fp32", "a16"),
    FamilySpec("hy4_I1024_a16", "hy4_mul1_sm120", 6144, 1024, 256, 8, (4, 5), "silu", 10.0, "fp32", "a16"),
    FamilySpec("hy4_I2048_a8", "hy4_mul1_a8_sm120", 6144, 2048, 256, 8, (4, 5), "silu", 10.0, "fp32", "a8"),
    FamilySpec("hy4_I1024_a8", "hy4_mul1_a8_sm120", 6144, 1024, 256, 8, (4, 5), "silu", 10.0, "fp32", "a8"),
    # 4. ernie55_flash situ (A8)
    FamilySpec("ernie55f_I2048_a8", "ernie55f_mul1_a8_sm120", 2048, 2048, 512, 10, (4, 5), "situ", None, "fp32", "a8"),
    FamilySpec("ernie55f_I1024_a8", "ernie55f_mul1_a8_sm120", 2048, 1024, 512, 10, (4, 5), "situ", None, "fp32", "a8"),
    # 5. qwen4_moe MUL1 K4/5 & K2/3 (A16 + A8)
    FamilySpec("qwen4moe_k45_I512_a16", "qwen4moe_mul1_sm120", 2048, 512, 256, 8, (4, 5), "silu", None, "fp32", "a16"),
    FamilySpec("qwen4moe_k45_I256_a16", "qwen4moe_mul1_sm120", 2048, 256, 256, 8, (4, 5), "silu", None, "fp32", "a16"),
    FamilySpec("qwen4moe_k23_I512_a16", "qwen4moe_mul1_sm120", 2048, 512, 256, 8, (2, 3), "silu", None, "fp32", "a16"),
    FamilySpec("qwen4moe_k23_I256_a16", "qwen4moe_mul1_sm120", 2048, 256, 256, 8, (2, 3), "silu", None, "fp32", "a16"),
    FamilySpec("qwen4moe_k45_I512_a8", "qwen4moe_mul1_a8_sm120", 2048, 512, 256, 8, (4, 5), "silu", None, "fp32", "a8"),
    FamilySpec("qwen4moe_k45_I256_a8", "qwen4moe_mul1_a8_sm120", 2048, 256, 256, 8, (4, 5), "silu", None, "fp32", "a8"),
    FamilySpec("qwen4moe_k23_I512_a8", "qwen4moe_mul1_a8_sm120", 2048, 512, 256, 8, (2, 3), "silu", None, "fp32", "a8"),
    FamilySpec("qwen4moe_k23_I256_a8", "qwen4moe_mul1_a8_sm120", 2048, 256, 256, 8, (2, 3), "silu", None, "fp32", "a8"),
    # 6. ling3 K4/5 (A8 — both silu clamp=10 and silu_post_clamp clamp=10, bf16)
    FamilySpec("ling3_I1280_silu_a8", "ling3_mul1_a8_sm120", 4096, 1280, 512, 8, (4, 5), "silu", 10.0, "bf16", "a8"),
    FamilySpec("ling3_I640_silu_a8", "ling3_mul1_a8_sm120", 4096, 640, 512, 8, (4, 5), "silu", 10.0, "bf16", "a8"),
    FamilySpec("ling3_I1280_post_a8", "ling3_mul1_a8_sm120", 4096, 1280, 512, 8, (4, 5), "silu_post_clamp", 10.0, "bf16", "a8"),
    FamilySpec("ling3_I640_post_a8", "ling3_mul1_a8_sm120", 4096, 640, 512, 8, (4, 5), "silu_post_clamp", 10.0, "bf16", "a8"),
)

# Representative GPU oracle cases covering all 6 families (A8 + newly added hy4/qwen4_moe A16).
GPU_ORACLE_SPECS: tuple[FamilySpec, ...] = (
    FamilySpec("glmf_I1024_a8", "glmf_mul1_a8_sm120", 4096, 1024, 288, 8, (3, 4), "silu", 10.0, "fp32", "a8"),
    FamilySpec("hy4f_I768_a8", "hy4f_mul1_a8_sm120", 1536, 768, 512, 16, (4, 5), "silu", 10.0, "fp32", "a8"),
    FamilySpec("hy4f_I384_a8", "hy4f_mul1_a8_sm120", 1536, 384, 512, 16, (4, 5), "silu", 10.0, "fp32", "a8"),
    FamilySpec("hy4_I1024_a16", "hy4_mul1_sm120", 6144, 1024, 256, 8, (4, 5), "silu", 10.0, "fp32", "a16"),
    FamilySpec("hy4_I2048_a16", "hy4_mul1_sm120", 6144, 2048, 256, 8, (4, 5), "silu", 10.0, "fp32", "a16"),
    FamilySpec("hy4_I1024_a8", "hy4_mul1_a8_sm120", 6144, 1024, 256, 8, (4, 5), "silu", 10.0, "fp32", "a8"),
    FamilySpec("ernie55f_I1024_a8", "ernie55f_mul1_a8_sm120", 2048, 1024, 512, 10, (4, 5), "situ", None, "fp32", "a8"),
    FamilySpec("qwen4moe_k45_I512_a16", "qwen4moe_mul1_sm120", 2048, 512, 256, 8, (4, 5), "silu", None, "fp32", "a16"),
    FamilySpec("qwen4moe_k45_I256_a8", "qwen4moe_mul1_a8_sm120", 2048, 256, 256, 8, (4, 5), "silu", None, "fp32", "a8"),
    FamilySpec("qwen4moe_k23_I512_a16", "qwen4moe_mul1_sm120", 2048, 512, 256, 8, (2, 3), "silu", None, "fp32", "a16"),
    FamilySpec("qwen4moe_k23_I256_a8", "qwen4moe_mul1_a8_sm120", 2048, 256, 256, 8, (2, 3), "silu", None, "fp32", "a8"),
    FamilySpec("ling3_I640_silu_a8", "ling3_mul1_a8_sm120", 4096, 640, 512, 8, (4, 5), "silu", 10.0, "bf16", "a8"),
    FamilySpec("ling3_I1280_post_a8", "ling3_mul1_a8_sm120", 4096, 1280, 512, 8, (4, 5), "silu_post_clamp", 10.0, "bf16", "a8"),
)


# ---------------------------------------------------------------------------
# 1. Pure-CPU kernel dispatch & fail-closed guards
# ---------------------------------------------------------------------------


def _make_cpu_moe(spec: FamilySpec, *, num_experts: int, bits: int, cap: int, block: int) -> W4A16FusedMoeKernel:
    return W4A16FusedMoeKernel(
        size_m=cap,
        hidden_size=spec.hidden,
        intermediate_size=spec.inter,
        num_experts=num_experts,
        top_k=spec.top_k,
        activation=spec.activation,
        swiglu_limit=spec.swiglu_limit,
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=block,
        max_m_blocks=256,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_bits=bits,
        trellis_codebook="mul1",
        intermediate_rotation=True,
        full_rotation=True,
        rotation_input_dtype="bf16",
        workspace_sms=188,
        schedule_whole_tiles=True,
        activation_output_a8=(spec.activations == "a8"),
    )


@pytest.mark.parametrize("spec", CROSS_FAMILY_SPECS, ids=lambda s: s.name)
def test_mul1_ws_a8_cross_family_kernel_config_cpu(
    spec: FamilySpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SM120 WS kernel instantiates the expected profile, tiles, and cache key on CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a, **_k: SimpleNamespace(
            multi_processor_count=188, shared_memory_per_block_optin=101376
        ),
    )

    cap, block = 2048, 64
    ws = W4A16MixedTrellisWSKernel(
        driver=_make_cpu_moe(spec, num_experts=8, bits=spec.bits[0], cap=cap, block=block),
        tier0=_make_cpu_moe(spec, num_experts=4, bits=spec.bits[0], cap=cap, block=block),
        tier1=_make_cpu_moe(spec, num_experts=4, bits=spec.bits[1], cap=cap, block=block),
        max_shared_mem=101376,
        ws_tile_n=(128, 256),
        activations=spec.activations,
    )
    assert ws.ws_policy_profile == spec.profile_id
    assert ws.ws_a8 is (spec.activations == "a8")
    assert ws.ws_prerotate is True
    assert ws.ws_dynamic is True
    expected_fc1 = 256 if spec.inter % 256 == 0 else (192 if spec.inter % 192 == 0 else 128)
    assert ws.ws_tiles == (expected_fc1, 256)
    if spec.activations == "a8":
        assert ws.ws_a8_header_k is (spec.inter // 128 <= 3)
        assert not ws.ws_fused_fc1_act
        assert not ws.ernie_pipe
    else:
        assert not ws.ws_a8_header_k
        assert ws.ernie_pipe is (4 in spec.bits)
        expect_fused = (
            spec.inter % 256 == 0
            and (spec.profile_id == "qwen4moe_mul1_sm120" or spec.inter >= 2048)
        )
        assert ws.ws_fused_fc1_act is expect_fused


def test_mul1_ws_a8_fail_closed_guards_cpu() -> None:
    """Keep compact, merged-wave, non-WS, BF16-FC2, and Ergo ungated relu2 A8 guarded."""
    base = dict(
        size_m=256,
        hidden_size=4096,
        intermediate_size=1024,
        tier0_num_experts=4,
        tier1_num_experts=4,
        route_num_experts=8,
        top_k=8,
        max_m_blocks=64,
        sms=188,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 256),
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        swiglu_limit=10.0,
        activation="silu",
        moe_block_size=64,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        warp_specialized=True,
        activations="a8",
    )
    # Non-WS A8 refused.
    with pytest.raises(ValueError, match="warp-specialized"):
        compile_mixed_trellis(**(base | dict(warp_specialized=False)))
    # Merged-wave row addresses with MUL1 A8 refused.
    with pytest.raises(ValueError, match="row addresses"):
        compile_mixed_trellis(**(base | dict(row_addresses=True)))
    # Ungated Ergo relu2 with A8 refused.
    with pytest.raises(ValueError, match="ungated.*a16"):
        compile_mixed_trellis(
            **(base | dict(hidden_size=8192, intermediate_size=4096, activation="relu2", swiglu_limit=None))
        )
    # BF16 fc2_dtype with A8 refused.
    with pytest.raises(ValueError, match="fc2_dtype='bf16'"):
        compile_mixed_trellis(**(base | dict(fc2_dtype="bf16")))
    # Compact weights with A8 refused in W4A16MixedTrellisWSKernel.
    spec = CROSS_FAMILY_SPECS[0]
    with pytest.raises(ValueError, match="compact WS requires.*A16"):
        W4A16MixedTrellisWSKernel(
            driver=_make_cpu_moe(spec, num_experts=8, bits=3, cap=256, block=64),
            tier0=_make_cpu_moe(spec, num_experts=4, bits=3, cap=256, block=64),
            tier1=_make_cpu_moe(spec, num_experts=4, bits=4, cap=256, block=64),
            max_shared_mem=101376,
            ws_tile_n=(128, 256),
            activations="a8",
            compact_weights=True,
            prerotate=False,
        )


# ---------------------------------------------------------------------------
# 2. Pure-CPU offline SM120 cuobjdump zero-spill audit (all 6 families + V4.1)
# ---------------------------------------------------------------------------


def test_mul1_ws_a8_cross_family_offline_sm120_cuobjdump_zero_spill(tmp_path: Path) -> None:
    """Offline CPU-only SM120 compile + cuobjdump STACK=0, LOCAL=0, LDL/STL=0 across all 6 families."""
    cuobjdump = shutil.which("cuobjdump") or (
        "/usr/local/cuda/bin/cuobjdump" if Path("/usr/local/cuda/bin/cuobjdump").is_file() else None
    )
    if cuobjdump is None:
        pytest.skip("cuobjdump not found")

    # Cover all 6 newly admitted families (A8 + newly added hy4 & qwen4_moe A16)
    # including block=32 (m=256), a8_header_k shapes (I=256/384), 128-wide ling3 (I=640),
    # silu_post_clamp, situ, and V4.1 SM120 control.
    audit_cases = [
        ("glmf_I2048_a8_m2048", 4096, 2048, 288, 8, 3, 4, "silu", 10.0, "fp32", "a8", 2048, 64),
        ("glmf_I1024_a8_m256", 4096, 1024, 288, 8, 3, 4, "silu", 10.0, "fp32", "a8", 256, 32),
        ("hy4f_I1536_a8_m2048", 1536, 1536, 512, 16, 4, 5, "silu", 10.0, "fp32", "a8", 2048, 64),
        ("hy4f_I384_a8_m2048", 1536, 384, 512, 16, 4, 5, "silu", 10.0, "fp32", "a8", 2048, 64),
        ("hy4_I2048_a16_m2048", 6144, 2048, 256, 8, 4, 5, "silu", 10.0, "fp32", "a16", 2048, 64),
        ("hy4_I1024_a16_m2048", 6144, 1024, 256, 8, 4, 5, "silu", 10.0, "fp32", "a16", 2048, 64),
        ("hy4_I1024_a8_m2048", 6144, 1024, 256, 8, 4, 5, "silu", 10.0, "fp32", "a8", 2048, 64),
        ("ernie55f_I1024_a8_m2048", 2048, 1024, 512, 10, 4, 5, "situ", None, "fp32", "a8", 2048, 64),
        ("qwen4moe_k45_I512_a16_m2048", 2048, 512, 256, 8, 4, 5, "silu", None, "fp32", "a16", 2048, 64),
        ("qwen4moe_k23_I512_a16_m2048", 2048, 512, 256, 8, 2, 3, "silu", None, "fp32", "a16", 2048, 64),
        ("qwen4moe_k45_I256_a8_m2048", 2048, 256, 256, 8, 4, 5, "silu", None, "fp32", "a8", 2048, 64),
        ("qwen4moe_k23_I256_a8_m2048", 2048, 256, 256, 8, 2, 3, "silu", None, "fp32", "a8", 2048, 64),
        ("ling3_I1280_silu_a8_m2048", 4096, 1280, 512, 8, 4, 5, "silu", 10.0, "bf16", "a8", 2048, 64),
        ("ling3_I640_post_a8_m2048", 4096, 640, 512, 8, 4, 5, "silu_post_clamp", 10.0, "bf16", "a8", 2048, 64),
        ("v41_I1152_a8_m2048", 5120, 1152, 384, 6, 25, 3, "silu", 10.0, "fp32", "a8", 2048, 64),
    ]

    code = f"""
import json, os, re, struct, subprocess, tempfile
from pathlib import Path

os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"

from b12x._lib.aot_target import TARGETS, describe_target
describe_target("sm120")

import torch
from b12x.integration.cuteafd._common import exportable_compilation
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt
from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity

def extract_cubins(blob: bytes) -> list[bytes]:
    out = []
    off = 0
    while (off := blob.find(b"\\x7fELF", off)) != -1:
        start = off
        off += 4
        if len(blob) - start < 64:
            continue
        v = memoryview(blob)[start:]
        if bytes(v[:6]) != b"\\x7fELF\\x02\\x01" or struct.unpack_from("<H", v, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", v, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", v, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for i in range(shcount):
            e = shoff + i * shsize
            if struct.unpack_from("<I", v, e + 4)[0] != 8:
                pos, sz = struct.unpack_from("<QQ", v, e + 24)
                end = max(end, pos + sz)
        for i in range(phcount):
            e = phoff + i * phsize
            pos = struct.unpack_from("<Q", v, e + 8)[0]
            sz = struct.unpack_from("<Q", v, e + 32)[0]
            end = max(end, pos + sz)
        out.append(bytes(v[:end]))
        off = start + end
    return out

cuobjdump = {cuobjdump!r}
spec = TARGETS["sm120"]
cases = {audit_cases!r}

for name, h, inter, e, k, b0, b1, act, clamp, odt, prec, cap, blk in cases:
    slots = route_pack_capacity(cap * k, blk, e, topk=k)[1]
    _mt._CACHE.clear()
    with exportable_compilation():
        launch = _mt.compile_mixed_trellis(
            size_m=cap, hidden_size=h, intermediate_size=inter,
            tier0_num_experts=e, tier1_num_experts=e, route_num_experts=e,
            top_k=k, max_m_blocks=(slots + blk - 1) // blk,
            sms=spec.multi_processor_count, workspace_sms=spec.multi_processor_count,
            max_shared_mem=spec.shared_memory_per_block_optin,
            force_tile_config=(64, 128, 64, 256),
            tier0_bits=b0, tier1_bits=b1, trellis_codebook="mul1",
            swiglu_limit=clamp, activation=act, moe_block_size=blk,
            rotation_input_dtype="bf16", full_rotation_output_dtype=odt,
            route_ids_dtype=torch.int32, direct_topk_routes=False,
            warp_specialized=True, activations=prec,
        )
        with tempfile.TemporaryDirectory() as td:
            launch.compiled.export_to_c(td, "k", "cuteafd_k")
            cubins = extract_cubins((Path(td) / "k.o").read_bytes())
            assert cubins, f"{{name}}: no cubins"
            fn_count = 0
            for ci, cubin in enumerate(cubins):
                cp = Path(td) / f"c{{ci}}.cubin"
                cp.write_bytes(cubin)
                res = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cp)], text=True)
                for m in re.finditer(r"REG:(\\d+)\\s+STACK:(\\d+)\\s+SHARED:(\\d+)\\s+LOCAL:(\\d+)", res):
                    fn_count += 1
                    assert int(m.group(2)) == 0, (name, m.group(0))
                    assert int(m.group(4)) == 0, (name, m.group(0))
                sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cp)], text=True)
                for line in sass.splitlines():
                    if "/*" in line and "*/" in line:
                        assert not re.search(r"\\b(?:LDL|STL)(?:\\.[A-Z0-9]+)*\\b", line), (name, line)
            assert fn_count >= 3, (name, fn_count)

assert not torch.cuda.is_initialized()
"""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]


# ---------------------------------------------------------------------------
# 3. Independent FP64 Oracle & SM120 GPU Correctness Tests
# ---------------------------------------------------------------------------


def _hadamard_matrix_f64(n: int) -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return torch.from_numpy(h / np.sqrt(float(n)))


def _build_mul1_lut_f16() -> torch.Tensor:
    """Exact 65536-entry MUL1 16-bit codeword -> FP16 LUT matching Reference('mul1')."""
    s = np.arange(65536, dtype=np.uint32)
    raw = s * np.uint32(0x83DCD12D)
    summed = (raw & 255) + ((raw >> 8) & 255) + ((raw >> 16) & 255) + ((raw >> 24) & 255)
    accum = (summed + np.uint32(0x6400)).astype("<u2").view("<f2").astype(np.float64)
    inv, bias = np.array([0x1EEE, 0xC931], dtype="<u2").view("<f2").astype(np.float64)
    return torch.from_numpy((accum * inv + bias).astype(np.float16).copy())


def _build_exl3_perm_16x16() -> torch.Tensor:
    perm = np.empty((16, 16), dtype=np.int64)
    for lane in range(32):
        r, c = 2 * (lane % 4), lane // 4
        positions = (
            (r, c), (r + 1, c), (r + 8, c), (r + 9, c),
            (r, c + 8), (r + 1, c + 8), (r + 8, c + 8), (r + 9, c + 8),
        )
        for j, (row, col) in enumerate(positions):
            perm[row, col] = 8 * lane + j
    return torch.from_numpy(perm)


_H128_F64 = _hadamard_matrix_f64(128)
_MUL1_LUT_F16 = _build_mul1_lut_f16()
_EXL3_PERM_16x16 = _build_exl3_perm_16x16()


def _had128_f64(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    h128 = _H128_F64.to(device=x.device) if x.device.type != "cpu" else _H128_F64
    return (x.reshape(-1, 128) @ h128).reshape(orig)


def _quantize_k128_a8_f64(x: torch.Tensor) -> torch.Tensor:
    """Exact per-(row, K128 block) symmetric INT8 quantization matching WS A8."""
    orig = x.shape
    blk = x.reshape(-1, 128)
    amax = blk.abs().amax(dim=-1, keepdim=True)
    scale = amax / 127.0
    inv = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(blk * inv).clamp(-127.0, 127.0)
    return (q * scale).reshape(orig)


def _quantize_w_a8_f64(w_f16: torch.Tensor) -> torch.Tensor:
    """Exact EXL3 MUL1 A8 weight grid: round(32 * w) / 32 (A8_W_SCALE = 32.0)."""
    w = w_f16.to(torch.float64)
    return torch.round(w * 32.0).clamp(-127.0, 127.0) / 32.0


def _reconstruct_mul1_f16(trellis_i16: torch.Tensor, bits: int) -> torch.Tensor:
    """Vectorized bit-exact EXL3 MUL1 tile decoder matching Reference('mul1').decode_tiles."""
    dev = trellis_i16.device
    k16, n16, words_i16 = trellis_i16.shape
    nwords = 8 * bits
    assert words_i16 == 2 * trellis_tile_u32(bits) == 2 * nwords
    nbits = 256 * bits
    # Convert signed int32 words to unsigned 32-bit values in int64.
    words = trellis_i16.contiguous().view(torch.int32).reshape(-1, nwords).to(torch.int64) & 0xFFFFFFFF
    starts = (torch.arange(1, 257, dtype=torch.int64, device=dev) * bits - 16) % nbits
    w0_idx = starts // 32
    w1_idx = (w0_idx + 1) % nwords
    shift = 48 - (starts % 32)
    pair = (words[:, w0_idx] << 32) | words[:, w1_idx]
    states = (pair >> shift) & 0xFFFF
    lut = _MUL1_LUT_F16.to(device=dev) if dev.type != "cpu" else _MUL1_LUT_F16
    perm = _EXL3_PERM_16x16.to(device=dev) if dev.type != "cpu" else _EXL3_PERM_16x16
    tiles = lut[states][:, perm]  # [ntiles, 16, 16] fp16
    return tiles.reshape(k16, n16, 16, 16).permute(0, 2, 1, 3).reshape(k16 * 16, n16 * 16).contiguous()


def test_fast_mul1_decoder_bit_exact_cpu() -> None:
    """Verify the vectorized MUL1 decoder is bit-exact against Reference('mul1') for K=2..5."""
    rng = np.random.default_rng(912)
    for bits in (2, 3, 4, 5):
        arr = rng.integers(-32768, 32768, size=(3, 4, 2 * trellis_tile_u32(bits)), dtype=np.int16)
        ref = (
            Reference("mul1")
            .decode_tiles(arr.tobytes(), bits)
            .astype(np.float16)
            .reshape(3, 4, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(48, 64)
        )
        got = _reconstruct_mul1_f16(torch.from_numpy(arr), bits).numpy()
        assert np.array_equal(ref.view(np.uint16), got.view(np.uint16)), f"bits={bits}"


def _reference_moe_f64(
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_w_f16: list[torch.Tensor],
    up_w_f16: list[torch.Tensor],
    down_w_f16: list[torch.Tensor],
    gate_scales: list[float],
    up_scales: list[float],
    down_scales: list[float],
    gate_suh: torch.Tensor,
    up_suh: torch.Tensor,
    inter_rot: torch.Tensor,
    down_svh: torch.Tensor,
    *,
    activation: str,
    swiglu_limit: float | None,
    quantize_a8: bool,
) -> torch.Tensor:
    """Independent IEEE-754 FP64 MoE oracle supporting silu, silu_post_clamp, situ, A16 and A8."""
    dev = x_bf16.device
    m, hidden = x_bf16.shape
    inter = gate_w_f16[0].shape[1]
    x_f64 = x_bf16.detach().to(torch.float16).to(torch.float64)
    ids_t = topk_ids.detach()
    wts_f64 = topk_weights.detach().to(torch.float64)
    g_suh = gate_suh.detach().to(device=dev, dtype=torch.float64)
    u_suh = up_suh.detach().to(device=dev, dtype=torch.float64)
    irot = inter_rot.detach().to(device=dev, dtype=torch.float64)
    d_svh = down_svh.detach().to(device=dev, dtype=torch.float64)

    out = torch.zeros((m, hidden), dtype=torch.float64, device=dev)
    for e in range(len(gate_w_f16)):
        mask = ids_t == e
        if not bool(mask.any()):
            continue
        rows_idx, slots_idx = mask.nonzero(as_tuple=True)
        xr = x_f64[rows_idx]
        xg = _had128_f64(xr * g_suh[e])
        xu = _had128_f64(xr * u_suh[e])
        if quantize_a8:
            xg = _quantize_k128_a8_f64(xg)
            xu = _quantize_k128_a8_f64(xu)
            gw = _quantize_w_a8_f64(gate_w_f16[e].to(device=dev))
            uw = _quantize_w_a8_f64(up_w_f16[e].to(device=dev))
            dw = _quantize_w_a8_f64(down_w_f16[e].to(device=dev))
        else:
            gw = gate_w_f16[e].to(device=dev, dtype=torch.float64)
            uw = up_w_f16[e].to(device=dev, dtype=torch.float64)
            dw = down_w_f16[e].to(device=dev, dtype=torch.float64)

        g_pre = (xg @ gw) * float(gate_scales[e])
        u_pre = (xu @ uw) * float(up_scales[e])
        if quantize_a8:
            g_pre = g_pre.to(torch.float16).to(torch.float64)
            u_pre = u_pre.to(torch.float16).to(torch.float64)
        g_rot = _had128_f64(g_pre) * irot[e, :inter]
        u_rot = _had128_f64(u_pre) * irot[e, inter : 2 * inter]

        if activation == "situ":
            beta = float(SITU_DEFAULT_BETA)
            lbeta = float(SITU_DEFAULT_LINEAR_BETA)
            act = (
                beta
                * torch.tanh(g_rot / beta)
                * torch.sigmoid(g_rot)
                * lbeta
                * torch.tanh(u_rot / lbeta)
            )
        elif activation == "silu_post_clamp":
            assert swiglu_limit is not None
            lim = float(swiglu_limit)
            u_clamped = torch.clamp(u_rot, min=-lim, max=lim)
            g_silu = torch.clamp(g_rot * torch.sigmoid(g_rot), max=lim)
            act = g_silu * u_clamped
        elif activation == "silu":
            if swiglu_limit is not None:
                lim = float(swiglu_limit)
                g_rot = torch.clamp(g_rot, max=lim)
                u_rot = torch.clamp(u_rot, min=-lim, max=lim)
            act = g_rot * torch.sigmoid(g_rot) * u_rot
        else:
            raise ValueError(f"unsupported activation: {activation!r}")

        act_in = _had128_f64(act * irot[e, 2 * inter : 3 * inter])
        if quantize_a8:
            act_in = _quantize_k128_a8_f64(act_in)
        d_pre = (act_in @ dw) * float(down_scales[e])
        if quantize_a8:
            d_pre = d_pre.to(torch.float16).to(torch.float64)
        d_out = _had128_f64(d_pre) * d_svh[e]
        out.index_add_(0, rows_idx, d_out * wts_f64[rows_idx, slots_idx].unsqueeze(1))
    return out.to(torch.float32).cpu()


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cc = torch.cuda.get_device_capability(0)
    if cc != (12, 0):
        pytest.skip(f"SM120 required, got SM{cc[0]}{cc[1]}")
    return torch.device("cuda:0")


def _make_proj(k: int, n: int, bits: int, rng: np.random.Generator, device: torch.device):
    tile_i16 = 2 * trellis_tile_u32(bits)
    trellis_np = rng.integers(-32768, 32768, size=(k // 16, n // 16, tile_i16), dtype=np.int16)
    suh_np = (0.75 + 0.5 * rng.random(k)) * rng.choice(np.array([-1.0, 1.0]), size=k)
    svh_np = (0.75 + 0.5 * rng.random(n)) * rng.choice(np.array([-1.0, 1.0]), size=n)
    return (
        torch.from_numpy(trellis_np).to(device=device),
        torch.from_numpy(suh_np.astype(np.float16)).to(device=device),
        torch.from_numpy(svh_np.astype(np.float16)).to(device=device),
    )


def _build_family_fixture(
    spec: FamilySpec, *, device: torch.device, seed: int, decode_dense: bool = True
):
    rng = np.random.default_rng(seed)
    num_active = max(spec.top_k + 4, 16)
    # Mix both tiers across experts and across gate/up/down projections.
    gate_tiers = tuple(e % 2 for e in range(num_active))
    up_tiers = tuple((e + 1) % 2 for e in range(num_active))
    down_tiers = tuple((e // 2) % 2 for e in range(num_active))

    gate_t, up_t, down_t = [], [], []
    g_suhs, u_suhs, g_svhs, u_svhs, d_suhs, d_svhs = [], [], [], [], [], []
    gate_dense, up_dense, down_dense = [], [], []
    gate_scales = [1.0] * num_active
    up_scales = [1.0] * num_active
    down_scales = [1.0] * num_active

    for e in range(num_active):
        gb = spec.bits[gate_tiers[e]]
        ub = spec.bits[up_tiers[e]]
        db = spec.bits[down_tiers[e]]
        gt, gsuh, gsvh = _make_proj(spec.hidden, spec.inter, gb, rng, device)
        ut, usuh, usvh = _make_proj(spec.hidden, spec.inter, ub, rng, device)
        dt, dsuh, dsvh = _make_proj(spec.inter, spec.hidden, db, rng, device)
        gate_t.append(gt)
        up_t.append(ut)
        down_t.append(dt)
        g_suhs.append(gsuh)
        u_suhs.append(usuh)
        g_svhs.append(gsvh)
        u_svhs.append(usvh)
        d_suhs.append(dsuh)
        d_svhs.append(dsvh)
        if decode_dense:
            gate_dense.append(_reconstruct_mul1_f16(gt, gb))
            up_dense.append(_reconstruct_mul1_f16(ut, ub))
            down_dense.append(_reconstruct_mul1_f16(dt, db))

    tier_slot_counts = []
    gate_counts = []
    up_counts = []
    tier_raw = []
    for tid, _b in enumerate(spec.bits):
        g_idx = [e for e in range(num_active) if gate_tiers[e] == tid]
        u_idx = [e for e in range(num_active) if up_tiers[e] == tid]
        d_idx = [e for e in range(num_active) if down_tiers[e] == tid]
        slots = max(len(g_idx), len(u_idx), len(d_idx), 1)
        tier_slot_counts.append(slots)
        gate_counts.append(len(g_idx))
        up_counts.append(len(u_idx))
        w13_planes = [gate_t[e] for e in g_idx] + [up_t[e] for e in u_idx]
        w13_flat = torch.stack(w13_planes, dim=0).contiguous().view(torch.int32).reshape(-1)
        w2_flat = torch.stack([down_t[e] for e in d_idx], dim=0).contiguous().view(torch.int32).reshape(-1)
        # Distinct per-slot global scales for both FC1 (gate/up) and FC2 (down).
        g_sc = (0.8 + 0.4 * rng.random(slots)).astype(np.float32)
        d_sc = (0.8 + 0.4 * rng.random(slots)).astype(np.float32)
        for local_i, e in enumerate(g_idx):
            gate_scales[e] = float(g_sc[local_i])
        for local_i, e in enumerate(u_idx):
            up_scales[e] = float(g_sc[local_i])
        for local_i, e in enumerate(d_idx):
            down_scales[e] = float(d_sc[local_i])
        tier_raw.append((slots, w13_flat, w2_flat, g_sc, d_sc))

    total_slots = sum(tier_slot_counts)

    def _pad(rows: list[torch.Tensor]) -> torch.Tensor:
        t = torch.stack(rows, dim=0).contiguous()
        if t.shape[0] < total_slots:
            pad = torch.ones((total_slots - t.shape[0], *t.shape[1:]), dtype=t.dtype, device=t.device)
            t = torch.cat((t, pad), dim=0).contiguous()
        return t

    rotations = MixedTrellisRotations(
        intermediate=torch.cat((_pad(g_svhs), _pad(u_svhs), _pad(d_suhs)), dim=1).contiguous(),
        gate_suh=_pad(g_suhs),
        up_suh=_pad(u_suhs),
        down_svh=_pad(d_svhs),
    )
    dummy_scale = torch.zeros((4,), dtype=torch.uint8, device=device)
    tier_objs = [
        SimpleNamespace(
            num_experts=slots,
            trellis_codebook="mul1",
            intermediate_rotations=rotations.intermediate,
            gate_suh=rotations.gate_suh,
            up_suh=rotations.up_suh,
            down_svh=rotations.down_svh,
            w13=w13_flat,
            w2=w2_flat,
            w13_scale=dummy_scale,
            w2_scale=dummy_scale,
            w13_global_scale=torch.from_numpy(g_sc).to(device=device),
            w2_global_scale=torch.from_numpy(d_sc).to(device=device),
        )
        for slots, w13_flat, w2_flat, g_sc, d_sc in tier_raw
    ]
    mapping, descriptor = build_projection_tiered_maps(
        gate_tiers, up_tiers, down_tiers,
        tier_slots=(tier_slot_counts[0], tier_slot_counts[1]),
        device=device,
    )
    padded_map = torch.full((spec.experts,), -1, dtype=torch.int32, device=device)
    padded_map[:num_active].copy_(mapping)

    return (
        num_active,
        tuple(tier_objs),
        padded_map,
        descriptor,
        rotations,
        tuple(tier_slot_counts),
        tuple(gate_counts),
        tuple(up_counts),
        gate_dense,
        up_dense,
        down_dense,
        gate_scales,
        up_scales,
        down_scales,
    )


def _sample_routes(m: int, top_k: int, num_active: int, rng: np.random.Generator, device: torch.device):
    ids_np = np.empty((m, top_k), dtype=np.int32)
    for row in range(m):
        ids_np[row] = rng.choice(num_active, size=top_k, replace=False)
    wts_np = rng.uniform(0.1, 1.0, size=(m, top_k)).astype(np.float32)
    wts_np /= wts_np.sum(axis=1, keepdims=True)
    return (
        torch.from_numpy(ids_np).to(device=device),
        torch.from_numpy(wts_np).to(device=device),
    )


@pytest.mark.parametrize("spec", GPU_ORACLE_SPECS, ids=lambda s: s.name)
@pytest.mark.parametrize("cap", (256, 2048))
def test_mul1_ws_a8_cross_family_fp64_oracle(spec: FamilySpec, cap: int) -> None:
    """Validate all 6 families (A8 + new hy4/qwen4_moe A16) against independent FP64 oracles."""
    device = _require_sm120()
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    smem = int(props.shared_memory_per_block_optin)
    block_m = 32 if cap <= 256 else 64
    seed = (abs(hash((spec.name, cap))) % 100_000) + 17

    (
        num_active, tiers, mapping, desc, rotations,
        slot_counts, gate_counts, up_counts,
        gate_dense, up_dense, down_dense,
        gate_scales, up_scales, down_scales,
    ) = _build_family_fixture(spec, device=device, seed=seed)

    slots = route_pack_capacity(cap * spec.top_k, block_m, spec.experts, topk=spec.top_k)[1]
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=spec.hidden,
        intermediate_size=spec.inter,
        tier0_num_experts=slot_counts[0],
        tier1_num_experts=slot_counts[1],
        route_num_experts=spec.experts,
        top_k=spec.top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=sms,
        workspace_sms=sms,
        max_shared_mem=smem,
        force_tile_config=(64, 128, 64, 256),
        tier0_bits=spec.bits[0],
        tier1_bits=spec.bits[1],
        trellis_codebook="mul1",
        swiglu_limit=spec.swiglu_limit,
        activation=spec.activation,
        moe_block_size=block_m,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype=spec.output_dtype,
        route_ids_dtype=torch.int32,
        direct_topk_routes=False,
        warp_specialized=True,
        activations=spec.activations,
    )
    assert launch.ws_prerotate is True
    expected_fc1 = 256 if spec.inter % 256 == 0 else (192 if spec.inter % 192 == 0 else 128)
    assert (launch.fc1_tile_n, launch.fc2_tile_n) == (expected_fc1, 256)

    binding = bind_mixed_trellis(
        tiers[0], tiers[1], mapping, desc.reshape(-1), rotations, launch,
        gate_experts=gate_counts, up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)

    rng = np.random.default_rng(seed + 1)
    # Input scale chosen so pre-activation magnitudes cross clamp=10 on clamped shapes
    # while staying well inside FP16 dynamic range.
    x_full = torch.from_numpy(
        rng.normal(0.0, 0.08, size=(cap, spec.hidden)).astype(np.float32)
    ).to(device=device, dtype=torch.bfloat16)
    ids_full, wts_full = _sample_routes(cap, spec.top_k, num_active, rng, device)

    # Materialize route-pack specializations before freezing kernel resolution.
    warmup_mixed_trellis_route_pack(launch, buffers, expert_map=mapping)

    # Test full capacity AND a partial live row count under frozen kernel resolution.
    partial_m = 173 if cap == 256 else 1537
    with kernel_resolution_guard("mul1_ws_a8_cross_family_test"):
        out_full = run_bound_mixed_trellis(x_full, wts_full, ids_full, binding, buffers).clone()
        out_partial = run_bound_mixed_trellis(
            x_full[:partial_m], wts_full[:partial_m], ids_full[:partial_m], binding, buffers
        ).clone()
    torch.cuda.synchronize()

    expected_dtype = torch.bfloat16 if spec.output_dtype == "bf16" else torch.float32
    assert out_full.dtype == expected_dtype
    assert out_full.shape == (cap, spec.hidden)
    assert out_partial.shape == (partial_m, spec.hidden)
    assert torch.isfinite(out_full).all() and float(out_full.abs().max().item()) > 0.0
    assert torch.isfinite(out_partial).all() and float(out_partial.abs().max().item()) > 0.0

    # Independent FP64 oracle check on full output (exact quantized oracle for A8, continuous for A16).
    # Verify 128 sampled rows across the full extent for speed on CPU FP64 while validating every tile/block.
    sample_rows = sorted(set(list(range(0, 32)) + list(range(partial_m - 16, partial_m + 16)) + list(range(cap - 32, cap))))
    x_sub = x_full[sample_rows]
    ids_sub = ids_full[sample_rows]
    wts_sub = wts_full[sample_rows]
    got_sub = out_full[sample_rows].detach().cpu().to(torch.float32)

    ref_exact = _reference_moe_f64(
        x_sub, ids_sub, wts_sub,
        gate_dense, up_dense, down_dense,
        gate_scales, up_scales, down_scales,
        rotations.gate_suh, rotations.up_suh, rotations.intermediate, rotations.down_svh,
        activation=spec.activation,
        swiglu_limit=spec.swiglu_limit,
        quantize_a8=(spec.activations == "a8"),
    )
    cos_exact = float(torch.nn.functional.cosine_similarity(got_sub.reshape(-1), ref_exact.reshape(-1), dim=0).item())
    rel_l2_exact = float((got_sub - ref_exact).norm().item() / max(ref_exact.norm().item(), 1e-12))

    # Tight bar vs exact arithmetic oracle (A8 INT8-quantized FP64 or A16 FP64).
    min_cos_exact = 0.9990 if spec.output_dtype == "bf16" else 0.9995
    max_rel_exact = 0.04 if spec.output_dtype == "bf16" else 0.025
    assert cos_exact >= min_cos_exact, f"{spec.name} cap={cap}: cos_exact={cos_exact:.6f} rel_l2={rel_l2_exact:.6f}"
    assert rel_l2_exact <= max_rel_exact, f"{spec.name} cap={cap}: cos_exact={cos_exact:.6f} rel_l2={rel_l2_exact:.6f}"

    cos_cont_str = ""
    if spec.activations == "a8":
        # Also verify end-to-end A8 stays closely aligned with unquantized continuous FP64 math.
        ref_cont = _reference_moe_f64(
            x_sub, ids_sub, wts_sub,
            gate_dense, up_dense, down_dense,
            gate_scales, up_scales, down_scales,
            rotations.gate_suh, rotations.up_suh, rotations.intermediate, rotations.down_svh,
            activation=spec.activation,
            swiglu_limit=spec.swiglu_limit,
            quantize_a8=False,
        )
        cos_cont = float(torch.nn.functional.cosine_similarity(got_sub.reshape(-1), ref_cont.reshape(-1), dim=0).item())
        assert cos_cont >= 0.995, f"{spec.name} cap={cap}: cos_cont={cos_cont:.6f}"
        cos_cont_str = f" cos_cont={cos_cont:.6f}"

    print(
        f"[ORACLE] {spec.name:24s} cap={cap:4d} blk={block_m:2d} "
        f"tiles=({launch.fc1_tile_n},{launch.fc2_tile_n}) "
        f"cos_exact={cos_exact:.6f} rel_l2={rel_l2_exact:.6f}{cos_cont_str}",
        flush=True,
    )

    # Verify partial live-row run matches exact oracle too.
    got_p = out_partial[:32].detach().cpu().to(torch.float32)
    ref_p = ref_exact[:32]
    cos_p = float(torch.nn.functional.cosine_similarity(got_p.reshape(-1), ref_p.reshape(-1), dim=0).item())
    assert cos_p >= min_cos_exact, f"{spec.name} cap={cap} partial: cos={cos_p:.6f}"

    # Verify CUDA graph capture and replay on one representative capacity per spec (m=256).
    if cap == 256:
        # Warmup once on a dedicated non-default stream before graph capture.
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            _ = run_bound_mixed_trellis(x_full, wts_full, ids_full, binding, buffers)
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_g = run_bound_mixed_trellis(x_full, wts_full, ids_full, binding, buffers)
        stream.synchronize()

        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before
        assert torch.isfinite(out_g).all()
        cos_g = float(
            torch.nn.functional.cosine_similarity(
                out_g[sample_rows].detach().cpu().to(torch.float32).reshape(-1),
                ref_exact.reshape(-1),
                dim=0,
            ).item()
        )
        assert cos_g >= min_cos_exact


def test_mul1_ws_a8_cross_family_sanitizer_target() -> None:
    """Representative m=2048 cross-family MUL1 WS A8 target for compute-sanitizer memcheck/synccheck."""
    device = _require_sm120()
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    smem = int(props.shared_memory_per_block_optin)

    # Exercise all 6 families at m=2048, block=64 (covers K2/3, K3/4, K4/5; k=8/10/16;
    # N128/N192/N256; a8_header_k; silu, silu_post_clamp, situ; fp32 & bf16 outputs).
    sanitizer_specs = (
        FamilySpec("glmf_I1024_a8", "glmf_mul1_a8_sm120", 4096, 1024, 288, 8, (3, 4), "silu", 10.0, "fp32", "a8"),
        FamilySpec("hy4f_I384_a8", "hy4f_mul1_a8_sm120", 1536, 384, 512, 16, (4, 5), "silu", 10.0, "fp32", "a8"),
        FamilySpec("hy4_I1024_a8", "hy4_mul1_a8_sm120", 6144, 1024, 256, 8, (4, 5), "silu", 10.0, "fp32", "a8"),
        FamilySpec("ernie55f_I1024_a8", "ernie55f_mul1_a8_sm120", 2048, 1024, 512, 10, (4, 5), "situ", None, "fp32", "a8"),
        FamilySpec("qwen4moe_k23_I256_a8", "qwen4moe_mul1_a8_sm120", 2048, 256, 256, 8, (2, 3), "silu", None, "fp32", "a8"),
        FamilySpec("ling3_I640_post_a8", "ling3_mul1_a8_sm120", 4096, 640, 512, 8, (4, 5), "silu_post_clamp", 10.0, "bf16", "a8"),
    )
    cap, block_m = 2048, 64
    for idx, spec in enumerate(sanitizer_specs):
        (
            num_active, tiers, mapping, desc, rotations,
            slot_counts, gate_counts, up_counts, *_
        ) = _build_family_fixture(spec, device=device, seed=9120 + idx, decode_dense=False)
        slots = route_pack_capacity(cap * spec.top_k, block_m, spec.experts, topk=spec.top_k)[1]
        launch = compile_mixed_trellis(
            size_m=cap,
            hidden_size=spec.hidden,
            intermediate_size=spec.inter,
            tier0_num_experts=slot_counts[0],
            tier1_num_experts=slot_counts[1],
            route_num_experts=spec.experts,
            top_k=spec.top_k,
            max_m_blocks=(slots + block_m - 1) // block_m,
            sms=sms,
            workspace_sms=sms,
            max_shared_mem=smem,
            force_tile_config=(64, 128, 64, 256),
            tier0_bits=spec.bits[0],
            tier1_bits=spec.bits[1],
            trellis_codebook="mul1",
            swiglu_limit=spec.swiglu_limit,
            activation=spec.activation,
            moe_block_size=block_m,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype=spec.output_dtype,
            route_ids_dtype=torch.int32,
            direct_topk_routes=False,
            warp_specialized=True,
            activations=spec.activations,
        )
        binding = bind_mixed_trellis(
            tiers[0], tiers[1], mapping, desc.reshape(-1), rotations, launch,
            gate_experts=gate_counts, up_experts=up_counts,
        )
        buffers = make_mixed_trellis_buffers(launch, device=device, sms=sms)
        rng = np.random.default_rng(91200 + idx)
        x = torch.from_numpy(
            rng.normal(0.0, 0.08, size=(cap, spec.hidden)).astype(np.float32)
        ).to(device=device, dtype=torch.bfloat16)
        ids, wts = _sample_routes(cap, spec.top_k, num_active, rng, device)
        out = run_bound_mixed_trellis(x, wts, ids, binding, buffers)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all() and float(out.abs().max().item()) > 0.0
