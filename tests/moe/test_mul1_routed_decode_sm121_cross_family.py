"""CPU and SM121 GPU verification for cross-family routed MUL1 persistent decode (#1026).

Verifies generalization of ``W4A16MixedTrellisV41Mul1SM121Decode`` and
``compile_routed_topk_sum`` across:
- MUL1 bit widths K in {2, 2.5 (25), 3, 4, 5} across mixed and uniform tiers.
- Real Spark MUL1 routed geometries (V4.1, GLM-5.3-Flash, Qwen4 MoE including I=128,
  Hy4 / Hy4 Flash top_k=16, ERNIE 5.5 Flash situ fp32, Inkling2 situ bf16).
- Activations: unclamped ``silu``, clamped ``silu``/``silu_v41``, ``silu_post_clamp``, ``situ``.
- Output dtypes: ``bf16`` and ``fp32``; route ID dtypes: ``int32`` and ``int64``.
- Exact ``live_rows=False`` (1..=128) and bucketed ``live_rows=True`` (0..=128) captured
  CUDA graph strict bitwise ``spec == decode`` invariance + cross-capacity bitwise equality.
- >2 GiB ``Int64`` weight addressing across K=4 and K=5 tiers.
- Pure-CPU offline SM121 ``cuobjdump`` zero-spill audit (STACK=0, LOCAL=0, LDL=0, STL=0).
"""

from __future__ import annotations

from dataclasses import replace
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
from b12x.moe._shared.kernels.w4a16 import kernel as w4a16
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt_mod
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    build_projection_tiered_maps,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights
from b12x.moe._shared.kernels.w4a16.v41_mul1_decode import (
    SM121_MUL1_DECODE_SUPPORTED_ACTIVATIONS,
    SM121_MUL1_DECODE_SUPPORTED_BITS,
    W4A16MixedTrellisV41Mul1SM121Decode,
    _smem_layout_mul1,
    sm121_mul1_routed_decode_override,
)
from b12x.moe._shared.kernels.w4a16.v41_mul1_n128_k64 import (
    sm120_mul1_routed_decode_override,
)
from b12x.moe._shared.trellis_codebooks import (
    MUL1_K2P5_BITS,
    MUL1_MULTIPLIER,
    trellis_tile_u32,
)
from tests.moe.test_mul1_routed_decode_cross_family import (
    _build_mul1_fixture,
    _make_projection_bundle,
    _reference_cross_family_moe_f64,
)

ROOT = Path(__file__).resolve().parents[2]


def _require_sm121() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("SM121 CUDA device required")
    dev = torch.cuda.current_device()
    if torch.cuda.get_device_capability(dev) != (12, 1):
        pytest.skip("SM121 CUDA device required")
    return torch.device("cuda", dev)


# Real Spark SM121 MUL1 shapes for offline cuobjdump zero-spill audit:
# (label, hidden, inter, route_E, top_k, (b0, b1), act, limit, out_dt, live_rows, use_ovr)
SM121_AUDIT_SHAPES = (
    ("v41_k2p53_i384_live", 5120, 384, 384, 6, (25, 3), "silu", 10.0, "bf16", True, False),
    ("v41_k2p53_i768", 5120, 768, 384, 6, (25, 3), "silu", 10.0, "bf16", False, False),
    ("v41_k2p53_i1152", 5120, 1152, 384, 6, (25, 3), "silu", 10.0, "bf16", False, False),
    ("v41_k2p53_i512", 5120, 512, 384, 6, (25, 3), "silu", 10.0, "bf16", False, True),
    ("glmf_k34_i384", 4096, 384, 288, 8, (3, 4), "silu", 10.0, "bf16", False, True),
    ("glmf_k34_i512", 4096, 512, 288, 8, (3, 4), "silu", 10.0, "bf16", False, True),
    ("glmf_k34_i1024_live", 4096, 1024, 288, 8, (3, 4), "silu", 10.0, "bf16", True, True),
    ("qwen4moe_k45_i128", 2048, 128, 256, 8, (4, 5), "silu", None, "bf16", False, True),
    ("qwen4moe_k45_i256", 2048, 256, 256, 8, (4, 5), "silu", None, "bf16", False, True),
    ("qwen4moe_k45_i512", 2048, 512, 256, 8, (4, 5), "silu", None, "bf16", False, True),
    ("qwen4moe_k23_i256", 2048, 256, 256, 8, (2, 3), "silu", None, "bf16", False, True),
    ("hy4f_k45_i384", 1536, 384, 512, 16, (4, 5), "silu", 10.0, "bf16", False, True),
    ("hy4f_k45_i768_live", 1536, 768, 512, 16, (4, 5), "silu", 10.0, "bf16", True, True),
    ("hy4_k45_i384", 6144, 384, 256, 8, (4, 5), "silu", 10.0, "bf16", False, True),
    ("hy4_k45_i768", 6144, 768, 256, 8, (4, 5), "silu", 10.0, "bf16", False, True),
    ("ernie55f_k45_i384_situ", 2048, 384, 512, 10, (4, 5), "situ", None, "fp32", False, True),
    ("ernie55f_k45_i1024_situ", 2048, 1024, 512, 10, (4, 5), "situ", None, "fp32", False, True),
    ("inkling2_k45_i384_situ", 4608, 384, 384, 8, (4, 5), "situ", None, "bf16", False, True),
    ("inkling2_k45_i768_situ", 4608, 768, 384, 8, (4, 5), "situ", None, "bf16", False, True),
    ("k35_postclamp", 2048, 512, 256, 8, (3, 5), "silu_post_clamp", 10.0, "bf16", False, True),
)


# ---------------------------------------------------------------------------
# 1. Pure-CPU SM121 invariants, SMEM fit, uniform tiers, and fail-closed checks
# ---------------------------------------------------------------------------


def _make_sm121_kernel(
    *,
    hidden: int = 2048,
    inter: int = 512,
    size_m: int = 80,
    top_k: int = 8,
    b0: int = 4,
    b1: int = 5,
    num_e0: int = 8,
    num_e1: int = 8,
    route_e: int = 256,
    codebook: str = "mul1",
    activation: str = "silu",
    swiglu_limit: float | None = None,
    tile_k: int = 64,
    live_rows: bool = False,
    direct_topk_routes: bool = False,
    broadcast_suh: bool = False,
    fused_input_rotation: bool = False,
) -> W4A16MixedTrellisV41Mul1SM121Decode:
    tile_n = 256 if (inter % 256 == 0 and hidden % 256 == 0) else 128
    common = dict(
        size_m=size_m,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        activation=activation,
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=tile_n,
        fc1_tile_k=tile_k,
        fc2_tile_n=tile_n,
        fc2_tile_k=tile_k,
        moe_block_size=8,
        max_m_blocks=max_packed_route_slots(max(size_m, 1) * max(top_k, 1), 8, max(route_e, 1)) // 8,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="trellis_t256_proj",
        trellis_codebook=codebook,
        swiglu_limit=swiglu_limit,
        intermediate_rotation=True,
        full_rotation=True,
        workspace_sms=20,
        rotation_input_dtype="bf16",
        schedule_whole_tiles=True,
        direct_topk_routes=direct_topk_routes,
        broadcast_suh=broadcast_suh,
        fused_input_rotation=fused_input_rotation,
    )
    driver = w4a16.W4A16FusedMoeKernel(num_experts=num_e0 + num_e1, trellis_bits=b0, **common)
    tier0 = w4a16.W4A16FusedMoeKernel(num_experts=num_e0, trellis_bits=b0, **common)
    tier1 = w4a16.W4A16FusedMoeKernel(num_experts=num_e1, trellis_bits=b1, **common)
    return W4A16MixedTrellisV41Mul1SM121Decode(
        driver=driver, tier0=tier0, tier1=tier1, live_rows=live_rows
    )


def test_sm121_mul1_smem_fit_all_25_bit_pairs_and_class_invariants_cpu() -> None:
    """Verify SMEM fit across all 25 (b0, b1) pairs, uniform tiers, tag masks, and cache keys."""
    assert SM121_MUL1_DECODE_SUPPORTED_BITS == frozenset({2, MUL1_K2P5_BITS, 3, 4, 5})
    assert {"silu", "silu_v41", "silu_post_clamp", "situ"} <= SM121_MUL1_DECODE_SUPPORTED_ACTIVATIONS

    for b0 in sorted(SM121_MUL1_DECODE_SUPPORTED_BITS):
        for b1 in sorted(SM121_MUL1_DECODE_SUPPORTED_BITS):
            _, _, _, _, _, words = _smem_layout_mul1(
                64, 64, 6, 6, 6, 16, True, 4, b0, b1, 2048
            )
            smem_bytes = words * 4 + 1024
            assert smem_bytes * 2 <= 102400, (
                f"SM121 2-CTA/SM SMEM overflow for ({b0}, {b1}): {smem_bytes} B"
            )
            k = _make_sm121_kernel(b0=b0, b1=b1, size_m=80)
            assert k.b0 == b0 and k.b1 == b1
            assert k.persistent_ctas_per_sm >= 2
            assert (k.shared_words * 4 + 1024) * k.persistent_ctas_per_sm <= 102400

    # Static fc1_split_k and ctas_per_sm must match the measured SM121 policy and
    # must NOT vary with capacity size_m (required for spec==decode invariance).
    for hidden, inter, top_k, b0, b1, exp_sk, exp_ctas in (
        (5120, 384, 6, 25, 3, 4, 3),
        (5120, 768, 6, 25, 3, 4, 2),
        (5120, 1152, 6, 25, 3, 4, 2),
        (4096, 384, 8, 3, 4, 4, 3),
        (4096, 512, 8, 3, 4, 4, 2),
        (4096, 1024, 8, 3, 4, 4, 2),
        (2048, 128, 8, 4, 5, 4, 3),
        (2048, 256, 8, 4, 5, 4, 3),
        (2048, 512, 8, 4, 5, 4, 2),
        (1536, 384, 16, 4, 5, 4, 3),
        (1536, 512, 16, 4, 5, 2, 2),
        (1536, 768, 16, 4, 5, 2, 2),
        (6144, 384, 8, 4, 5, 4, 3),
        (6144, 768, 8, 4, 5, 4, 2),
        (2048, 384, 10, 4, 5, 4, 3),
        (2048, 1024, 10, 4, 5, 2, 2),
    ):
        ks = [_make_sm121_kernel(hidden=hidden, inter=inter, top_k=top_k, b0=b0, b1=b1, size_m=cap)
              for cap in (1, 16, 64, 80, 128)]
        assert {k.fc1_split_k for k in ks} == {exp_sk}, f"split_k mismatch for {(hidden, inter)}"
        assert {k.persistent_ctas_per_sm for k in ks} == {exp_ctas}, f"ctas mismatch for {(hidden, inter)}"

    # State cache tag mask widens cleanly at size_m * top_k == 2048 (hy4f k=16, m=128).
    k_small = _make_sm121_kernel(hidden=1536, inter=768, top_k=16, size_m=80)
    k_2048 = _make_sm121_kernel(hidden=1536, inter=768, top_k=16, size_m=128)
    assert k_small.sc_tag_mask == 0x7FF
    assert k_2048.sc_tag_mask == 0xFFFF

    # live_rows=False vs live_rows=True must produce distinct cache keys.
    k_exact = _make_sm121_kernel(live_rows=False)
    k_live = _make_sm121_kernel(live_rows=True)
    assert k_exact.__cache_key__ != k_live.__cache_key__

    # All four activation contracts construct cleanly.
    assert not _make_sm121_kernel(activation="silu", swiglu_limit=None).has_swiglu_limit
    assert _make_sm121_kernel(activation="silu", swiglu_limit=10.0).has_swiglu_limit
    assert _make_sm121_kernel(activation="silu_post_clamp", swiglu_limit=10.0).activation_is_post_clamp
    assert _make_sm121_kernel(activation="situ", swiglu_limit=None).activation_is_situ


def test_sm121_mul1_fail_closed_validation_cpu() -> None:
    """Unsupported codebooks, bitrates, alignments, sizes, and feature flags fail closed."""
    bad_cases = (
        dict(codebook="mcg"),
        dict(codebook="fitq"),
        dict(b1=6),
        dict(b0=6),
        dict(activation="relu2"),
        dict(hidden=192),
        dict(inter=192),
        dict(size_m=0),
        dict(size_m=129),
        dict(top_k=0),
        dict(top_k=33),
        dict(num_e0=1025, num_e1=1024, route_e=2049),
        dict(direct_topk_routes=True),
        dict(broadcast_suh=True),
        dict(fused_input_rotation=True),
    )
    for kw in bad_cases:
        with pytest.raises(ValueError):
            _make_sm121_kernel(**kw)


def test_sm121_mul1_override_conflict_and_cross_arch_false_isolation_cpu(monkeypatch) -> None:
    """Verify simultaneous SM120+SM121 context overrides fail closed and False does not leak cross-arch."""
    from b12x._lib.aot_target import TARGETS
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8 as _ws_mod
    from b12x.moe._shared.kernels.w4a16 import routed_topk_sum as _routed_sum_mod

    selected: list[str] = []
    target_cc = [(12, 1)]

    def fake_compile(kernel, *args, **kwargs):
        del args, kwargs
        selected.append(type(kernel).__name__)
        return SimpleNamespace(kernel_cls=type(kernel).__name__)

    monkeypatch.setattr(_mt_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_mt_mod.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_mt_mod.torch.cuda, "get_device_capability", lambda dev=0: target_cc[0])
    monkeypatch.setattr(
        _mt_mod.torch.cuda,
        "get_device_properties",
        lambda dev=0: TARGETS["sm121" if target_cc[0] == (12, 1) else "sm120"],
    )
    monkeypatch.setattr(_ws_mod, "_resolve_target_cc", lambda: target_cc[0])
    monkeypatch.setattr(_mt_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_mt_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(
        _mt_mod, "_trellis256_execution_lut", lambda device, cb: torch.zeros((16,), dtype=torch.uint8)
    )
    monkeypatch.setattr(
        _mt_mod,
        "compile_w4a16_topk_sum",
        lambda **kw: SimpleNamespace(
            full_rotation_output_dtype=kw.get("full_rotation_output_dtype", "bf16"),
            live_rows=bool(kw.get("live_rows", False)),
            compiled=object(),
        ),
    )
    monkeypatch.setattr(
        _routed_sum_mod,
        "compile_routed_topk_sum",
        lambda **kw: SimpleNamespace(
            full_rotation_output_dtype=kw.get("full_rotation_output_dtype", "bf16"),
            live_rows=bool(kw.get("live_rows", False)),
            compiled=object(),
        ),
    )
    monkeypatch.setattr(_mt_mod, "_CACHE", {})

    v41_sm121_kw = dict(
        size_m=80,
        hidden_size=5120,
        intermediate_size=384,
        tier0_num_experts=8,
        tier1_num_experts=8,
        route_num_experts=384,
        top_k=6,
        max_m_blocks=max_packed_route_slots(80 * 6, 8, 384) // 8,
        sms=20,
        max_shared_mem=101376,
        force_tile_config=(64, 128, 64, 128),
        tier0_bits=25,
        tier1_bits=3,
        trellis_codebook="mul1",
        activation="silu",
        swiglu_limit=10.0,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="bf16",
        warp_specialized=False,
    )

    # Setting both SM120 and SM121 context overrides simultaneously must fail closed.
    with sm120_mul1_routed_decode_override(True), sm121_mul1_routed_decode_override(True):
        with pytest.raises(ValueError, match="cannot both be set"):
            compile_mixed_trellis(**v41_sm121_kw)

    # sm120_mul1_routed_decode_override(False) must NOT disable V4.1 SM121 auto-dispatch.
    with sm120_mul1_routed_decode_override(False):
        monkeypatch.setattr(_mt_mod, "_CACHE", {})
        res = compile_mixed_trellis(**v41_sm121_kw)
        assert selected[-1] == "W4A16MixedTrellisV41Mul1SM121Decode"
        assert res.v41_mul1_inline_route_pack

    # sm121_mul1_routed_decode_override(False) DOES disable V4.1 SM121 auto-dispatch.
    with sm121_mul1_routed_decode_override(False):
        monkeypatch.setattr(_mt_mod, "_CACHE", {})
        res = compile_mixed_trellis(**v41_sm121_kw)
        assert selected[-1] == "W4A16MixedTrellisKernel"
        assert not res.v41_mul1_inline_route_pack


# ---------------------------------------------------------------------------
# 2. Pure-CPU offline SM121 cuobjdump zero-spill audit (STACK=0, LOCAL=0, LDL/STL=0)
# ---------------------------------------------------------------------------


def test_mul1_routed_decode_offline_sm121_cuobjdump_zero_spills_cpu(tmp_path: Path) -> None:
    """Offline pure-CPU SM121 AOT compilation + cuobjdump audit across all cross-family shapes + V4.1."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not found on PATH")

    shapes_repr = repr(SM121_AUDIT_SHAPES)
    code = f"""
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"

import torch
from b12x._lib.aot_target import describe_target
target = describe_target(121)

from b12x.integration.cuteafd._common import exportable_compilation
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as _mt_mod
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis

SHAPES = {shapes_repr}
cuobjdump = shutil.which("cuobjdump")
assert cuobjdump is not None

def extract_cubins(blob: bytes) -> list[bytes]:
    out_imgs = []
    off = 0
    while (off := blob.find(b"\\x7fELF", off)) != -1:
        start = off
        off += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != b"\\x7fELF\\x02\\x01" or struct.unpack_from("<H", view, 18)[0] != 190:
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
        out_imgs.append(bytes(view[:end]))
        off = start + end
    return out_imgs

rows = []
with exportable_compilation():
    for label, hidden, inter, route_e, top_k, (b0, b1), act, limit, out_dt, live_rows, use_ovr in SHAPES:
        _mt_mod._CACHE.clear()
        tile_n = 256 if (inter % 256 == 0 and hidden % 256 == 0) else 128
        slots = max_packed_route_slots(128 * top_k, 8, route_e)
        launch = compile_mixed_trellis(
            size_m=128,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=8,
            tier1_num_experts=8,
            route_num_experts=route_e,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=int(target.multi_processor_count),
            max_shared_mem=int(target.shared_memory_per_block_optin),
            force_tile_config=(64, tile_n, 64, tile_n),
            tier0_bits=b0,
            tier1_bits=b1,
            trellis_codebook="mul1",
            swiglu_limit=limit,
            activation=act,
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype=out_dt,
            warp_specialized=False,
            live_rows=live_rows,
            _mul1_routed_decode_override=(True if use_ovr else None),
        )
        assert launch.v41_mul1_inline_route_pack is True, f"{{label}} did not select SM121 MUL1 decode"
        assert launch.live_rows is live_rows, label
        assert launch.topk_sum.live_rows is live_rows, label
        with tempfile.TemporaryDirectory() as td:
            for tag, compiled in (("core", launch.compiled), ("sum", launch.topk_sum.compiled)):
                compiled.export_to_c(td, tag, f"cuteafd_{{tag}}")
                obj_path = Path(td) / f"{{tag}}.o"
                cubins = extract_cubins(obj_path.read_bytes())
                assert cubins, f"No cubins in {{label}}/{{tag}}"
                for ci, cubin in enumerate(cubins):
                    cp = Path(td) / f"{{tag}}_{{ci}}.cubin"
                    cp.write_bytes(cubin)
                    res = subprocess.check_output([cuobjdump, "-res-usage", str(cp)], text=True)
                    sass = subprocess.check_output([cuobjdump, "-sass", str(cp)], text=True)
                    ldl = sum(1 for ln in sass.splitlines() if " LDL" in ln)
                    stl = sum(1 for ln in sass.splitlines() if " STL" in ln)
                    assert ldl == 0 and stl == 0, f"{{label}} {{tag}}[{{ci}}]: LDL={{ldl}} STL={{stl}}"
                    found = False
                    for line in res.splitlines():
                        s = line.strip()
                        if s.startswith("REG:"):
                            found = True
                            vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                            stack = int(vals.get("STACK", "0"))
                            local = int(vals.get("LOCAL", "0"))
                            reg = int(vals.get("REG", "0"))
                            shared = int(vals.get("SHARED", "0"))
                            assert stack == 0 and local == 0, f"{{label}} {{tag}}[{{ci}}]: {{s}}"
                            rows.append(f"{{label}}|{{tag}}[{{ci}}]|REG={{reg}}|STACK={{stack}}|LOCAL={{local}}|SHARED={{shared}}|LDL={{ldl}}|STL={{stl}}")
                    assert found, f"Missing REG line for {{label}} {{tag}}[{{ci}}]"

print("AUDIT_OK", len(rows))
for r in rows:
    print(r)
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"Offline SM121 cuobjdump audit failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "AUDIT_OK" in proc.stdout
    print(proc.stdout)


# ---------------------------------------------------------------------------
# 3. SM121 GPU independent FP64 oracle across all Spark MUL1 families & edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,hidden,inter,route_e,top_k,bits,act,limit,out_dt,live_rows,use_ovr,route_dt,assign",
    [
        ("qwen4moe_k45_i128", 2048, 128, 256, 8, (4, 5), "silu", None, "bf16", False, True, torch.int32, "mixed"),
        ("qwen4moe_k45_i512", 2048, 512, 256, 8, (4, 5), "silu", None, "bf16", False, True, torch.int32, "mixed"),
        ("qwen4moe_k23_i256", 2048, 256, 256, 8, (2, 3), "silu", None, "bf16", False, True, torch.int64, "mixed"),
        ("qwen4moe_k2_only_i256", 2048, 256, 256, 8, (2, 3), "silu", None, "bf16", False, True, torch.int32, "tier0_only"),
        ("qwen4moe_k4_only_i256", 2048, 256, 256, 8, (4, 5), "silu", None, "bf16", False, True, torch.int32, "tier0_only"),
        ("qwen4moe_k5_only_i256", 2048, 256, 256, 8, (4, 5), "silu", None, "bf16", False, True, torch.int32, "tier1_only"),
        ("glmf_k34_i512", 4096, 512, 288, 8, (3, 4), "silu", 10.0, "bf16", False, True, torch.int32, "mixed"),
        ("glmf_k34_i1024_live", 4096, 1024, 288, 8, (3, 4), "silu", 10.0, "bf16", True, True, torch.int32, "mixed"),
        ("hy4f_k45_i768_exact", 1536, 768, 512, 16, (4, 5), "silu", 10.0, "bf16", False, True, torch.int32, "mixed"),
        ("hy4f_k45_i768_live", 1536, 768, 512, 16, (4, 5), "silu", 10.0, "bf16", True, True, torch.int32, "mixed"),
        ("hy4_k45_i768", 6144, 768, 256, 8, (4, 5), "silu", 10.0, "bf16", False, True, torch.int32, "mixed"),
        ("ernie55f_k45_i1024_situ", 2048, 1024, 512, 10, (4, 5), "situ", None, "fp32", False, True, torch.int32, "mixed"),
        ("inkling2_k45_i768_situ", 4608, 768, 384, 8, (4, 5), "situ", None, "bf16", False, True, torch.int32, "mixed"),
        ("k35_postclamp", 2048, 512, 256, 8, (3, 5), "silu_post_clamp", 10.0, "bf16", False, True, torch.int32, "mixed"),
        ("v41_k2p53_i384_live", 5120, 384, 384, 6, (25, 3), "silu", 10.0, "bf16", True, False, torch.int32, "mixed"),
        ("v41_k2p53_i512", 5120, 512, 384, 6, (25, 3), "silu", 10.0, "bf16", False, True, torch.int32, "mixed"),
    ],
)
def test_mul1_routed_decode_sm121_cross_family_fp64_oracle_gpu(
    label: str,
    hidden: int,
    inter: int,
    route_e: int,
    top_k: int,
    bits: tuple[int, int],
    act: str,
    limit: float | None,
    out_dt: str,
    live_rows: bool,
    use_ovr: bool,
    route_dt: torch.dtype,
    assign: str,
) -> None:
    """Verify independent FP64 oracle accuracy across SM121 Spark MUL1 families, activations, and live_rows."""
    device = _require_sm121()
    props = torch.cuda.get_device_properties(device)
    num_experts = max(top_k + 4, 12)
    (
        tiers,
        mapping,
        descriptor,
        rotations,
        slot_counts,
        gate_counts,
        up_counts,
        g_dense,
        u_dense,
        d_dense,
        tile_cfg,
    ) = _build_mul1_fixture(
        hidden=hidden,
        intermediate=inter,
        tier_bits=bits,
        activation=act,
        device=device,
        seed=1026_100 + abs(hash(label)) % 10000,
        num_experts=num_experts,
        route_num_experts=route_e,
        decode_dense=True,
        assign=assign,
    )
    cap = 128
    slots = max_packed_route_slots(cap * top_k, 8, route_e)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=slot_counts[0],
        tier1_num_experts=slot_counts[1],
        route_num_experts=route_e,
        top_k=top_k,
        max_m_blocks=(slots + 7) // 8,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=bits[0],
        tier1_bits=bits[1],
        trellis_codebook="mul1",
        swiglu_limit=limit,
        activation=act,
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype=out_dt,
        route_ids_dtype=route_dt,
        warp_specialized=False,
        live_rows=live_rows,
        _mul1_routed_decode_override=(True if use_ovr else None),
    )
    assert launch.v41_mul1_inline_route_pack is True, label
    assert launch.live_rows is live_rows, label
    binding = bind_mixed_trellis(
        tiers[0],
        tiers[1],
        mapping,
        descriptor,
        rotations,
        launch,
        gate_experts=gate_counts,
        up_experts=up_counts,
    )
    buffers = make_mixed_trellis_buffers(
        launch, device=device, sms=int(props.multi_processor_count)
    )

    rng = np.random.default_rng(1026_200 + abs(hash(label)) % 10000)
    for live_m in (1, 19, 83):
        x_live = torch.from_numpy(
            rng.normal(0.0, 0.05, size=(live_m, hidden)).astype(np.float32)
        ).to(device=device, dtype=torch.bfloat16)
        ids_np = np.array(
            [[(r * 3 + k) % num_experts for k in range(top_k)] for r in range(live_m)],
            dtype=np.int64 if route_dt == torch.int64 else np.int32,
        )
        if live_m >= 4:
            ids_np[-1, 0] = num_experts + 3
            ids_np[-1, 1] = -1
        ids_live = torch.from_numpy(ids_np).to(device=device)
        wts_live = torch.tensor(
            [[0.1 + 0.04 * ((r + k) % 5) for k in range(top_k)] for r in range(live_m)],
            dtype=torch.float32,
            device=device,
        )
        wts_live = wts_live / wts_live.sum(dim=1, keepdim=True)

        if live_rows:
            x_in = torch.full((cap, hidden), float("nan"), dtype=torch.bfloat16, device=device)
            ids_in = torch.full((cap, top_k), route_e + 99, dtype=route_dt, device=device)
            wts_in = torch.full((cap, top_k), float("nan"), dtype=torch.float32, device=device)
            x_in[:live_m].copy_(x_live)
            ids_in[:live_m].copy_(ids_live)
            wts_in[:live_m].copy_(wts_live)
            buffers.output.fill_(float("nan"))
            live_dev = torch.tensor([live_m], dtype=torch.int32, device=device)
            full_out = run_bound_mixed_trellis(
                x_in, wts_in, ids_in, binding, buffers, live_rows_ptr=live_dev
            ).clone()
            torch.cuda.synchronize()
            assert torch.all(torch.isnan(full_out[live_m:])), f"{label} m={live_m} wrote past live_m"
            out = full_out[:live_m]
        else:
            out = run_bound_mixed_trellis(x_live, wts_live, ids_live, binding, buffers).clone()
            torch.cuda.synchronize()

        expected_dt = torch.bfloat16 if out_dt == "bf16" else torch.float32
        assert out.dtype == expected_dt, label
        assert torch.isfinite(out).all() and float(out.abs().max().item()) > 0.0, label

        ref = _reference_cross_family_moe_f64(
            x_live,
            ids_live.to(torch.int32),
            wts_live,
            mapping,
            g_dense,
            u_dense,
            d_dense,
            rotations.gate_suh,
            rotations.up_suh,
            rotations.intermediate,
            rotations.down_svh,
            activation=act,
            swiglu_limit=limit,
        )
        got_cpu = out.float().cpu()
        rel = float(torch.linalg.vector_norm(got_cpu - ref) / torch.linalg.vector_norm(ref))
        cos = float(torch.nn.functional.cosine_similarity(got_cpu.flatten(), ref.flatten(), dim=0))
        cos_bar = 0.9997 if out_dt == "bf16" else 0.9999
        rel_bar = 8e-3 if out_dt == "bf16" else 4e-3
        assert cos > cos_bar and rel < rel_bar, (
            f"{label} m={live_m}: cos={cos:.6f} rel={rel:.6e}"
        )

    # All-OOB routes must produce exact zeros without NaN or hang.
    if not live_rows and label in ("qwen4moe_k45_i128", "hy4f_k45_i768_exact"):
        x_oob = torch.ones((4, hidden), dtype=torch.bfloat16, device=device)
        ids_oob = torch.full((4, top_k), -1, dtype=route_dt, device=device)
        wts_oob = torch.full((4, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        out_oob = run_bound_mixed_trellis(x_oob, wts_oob, ids_oob, binding, buffers).clone()
        torch.cuda.synchronize()
        assert torch.count_nonzero(out_oob).item() == 0, f"{label} all-OOB non-zero"


# ---------------------------------------------------------------------------
# 4. Strict bitwise invariance (exact 1..=128, live_rows=True 0..=128 graph, cross-cap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,hidden,inter,route_e,top_k,bits,act,limit,out_dt,use_ovr",
    [
        ("qwen4moe_k45_i128", 2048, 128, 256, 8, (4, 5), "silu", None, "bf16", True),
        ("glmf_k34_i512", 4096, 512, 288, 8, (3, 4), "silu", 10.0, "bf16", True),
        ("hy4f_k45_i768", 1536, 768, 512, 16, (4, 5), "silu", 10.0, "bf16", True),
        ("ernie55f_k45_i1024_situ", 2048, 1024, 512, 10, (4, 5), "situ", None, "fp32", True),
        ("v41_k2p53_i384", 5120, 384, 384, 6, (25, 3), "silu", 10.0, "bf16", False),
    ],
)
def test_mul1_routed_decode_sm121_bitwise_invariance_and_live_rows_graph_gpu(
    label: str,
    hidden: int,
    inter: int,
    route_e: int,
    top_k: int,
    bits: tuple[int, int],
    act: str,
    limit: float | None,
    out_dt: str,
    use_ovr: bool,
) -> None:
    """Prove exact bitwise invariance vs M=1 across 1..=128, live_rows=True 0..=128 graph, and capacities."""
    device = _require_sm121()
    props = torch.cuda.get_device_properties(device)
    cap = 128
    num_experts = max(top_k + 4, 16)
    (
        tiers,
        mapping,
        descriptor,
        rotations,
        slot_counts,
        gate_counts,
        up_counts,
        _,
        _,
        _,
        tile_cfg,
    ) = _build_mul1_fixture(
        hidden=hidden,
        intermediate=inter,
        tier_bits=bits,
        activation=act,
        device=device,
        seed=1026_300 + abs(hash(label)) % 10000,
        num_experts=num_experts,
        route_num_experts=route_e,
        decode_dense=False,
    )

    def _compile(c: int, live_rows: bool):
        slots = max_packed_route_slots(c * top_k, 8, route_e)
        launch = compile_mixed_trellis(
            size_m=c,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=slot_counts[0],
            tier1_num_experts=slot_counts[1],
            route_num_experts=route_e,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=int(props.multi_processor_count),
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile_cfg,
            tier0_bits=bits[0],
            tier1_bits=bits[1],
            trellis_codebook="mul1",
            swiglu_limit=limit,
            activation=act,
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype=out_dt,
            warp_specialized=False,
            live_rows=live_rows,
            _mul1_routed_decode_override=(True if use_ovr else None),
        )
        assert launch.v41_mul1_inline_route_pack is True, label
        binding = bind_mixed_trellis(
            tiers[0],
            tiers[1],
            mapping,
            descriptor,
            rotations,
            launch,
            gate_experts=gate_counts,
            up_experts=up_counts,
        )
        bufs = make_mixed_trellis_buffers(
            launch, device=device, sms=int(props.multi_processor_count)
        )
        return launch, binding, bufs

    _, bind_exact, bufs_exact = _compile(cap, False)
    _, bind_live, bufs_live = _compile(cap, True)

    rng = np.random.default_rng(1026_301 + abs(hash(label)) % 10000)
    x_all = torch.from_numpy(
        rng.normal(0.0, 0.05, size=(cap, hidden)).astype(np.float32)
    ).to(device=device, dtype=torch.bfloat16)
    ids_all = torch.tensor(
        [[(r * 5 + k) % num_experts for k in range(top_k)] for r in range(cap)],
        dtype=torch.int32,
        device=device,
    )
    wts_all = torch.tensor(
        [[0.1 + 0.03 * ((r + k) % 7) for k in range(top_k)] for r in range(cap)],
        dtype=torch.float32,
        device=device,
    )
    wts_all = wts_all / wts_all.sum(dim=1, keepdim=True)

    out_torch_dt = torch.bfloat16 if out_dt == "bf16" else torch.float32
    view_dt = torch.int16 if out_dt == "bf16" else torch.int32

    single_refs = torch.empty((cap, hidden), dtype=out_torch_dt, device=device)
    for r in range(cap):
        single_refs[r].copy_(
            run_bound_mixed_trellis(
                x_all[r : r + 1], wts_all[r : r + 1], ids_all[r : r + 1], bind_exact, bufs_exact
            )[0]
        )
    torch.cuda.synchronize()

    # Exact (live_rows=False) bitwise invariance across M=1..=128.
    for m in (1, 2, 7, 8, 9, 15, 16, 17, 32, 64, 65, 80, 96, 128):
        out_m = run_bound_mixed_trellis(
            x_all[:m], wts_all[:m], ids_all[:m], bind_exact, bufs_exact
        ).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_m.view(view_dt), single_refs[:m].view(view_dt)), (
            f"{label} exact bitwise mismatch at m={m}"
        )

    # Cross-capacity (cap=1, cap=80 vs cap=128) bitwise invariance.
    for c_alt, m_alt in ((1, 1), (80, 17)):
        _, b_alt, bufs_alt = _compile(c_alt, False)
        out_alt = run_bound_mixed_trellis(
            x_all[:m_alt], wts_all[:m_alt], ids_all[:m_alt], b_alt, bufs_alt
        ).clone()
        torch.cuda.synchronize()
        assert torch.equal(out_alt.view(view_dt), single_refs[:m_alt].view(view_dt)), (
            f"{label} cross-capacity bitwise mismatch at cap={c_alt} m={m_alt}"
        )

    # live_rows=True null pointer fallback matches exact cap=128 bit-for-bit.
    out_null = run_bound_mixed_trellis(
        x_all, wts_all, ids_all, bind_live, bufs_live, live_rows_ptr=None
    ).clone()
    torch.cuda.synchronize()
    assert torch.equal(out_null.view(view_dt), single_refs.view(view_dt)), (
        f"{label} live_rows=True null ptr diverged from exact"
    )

    # Captured CUDA graph at cap=128 serving live_m in 0..=128 with poisoned tails & scratches.
    x_cap = x_all.clone()
    ids_cap = ids_all.clone()
    wts_cap = wts_all.clone()
    live_dev = torch.tensor([16], dtype=torch.int32, device=device)
    run_bound_mixed_trellis(
        x_cap, wts_cap, ids_cap, bind_live, bufs_live, live_rows_ptr=live_dev
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = run_bound_mixed_trellis(
            x_cap, wts_cap, ids_cap, bind_live, bufs_live, live_rows_ptr=live_dev
        )
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(device)

    live_values = (
        tuple(range(0, 129))
        if label == "hy4f_k45_i768"
        else (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 63, 64, 65, 80, 96, 127, 128)
    )

    with kernel_resolution_guard(f"{label}_sm121_live_rows_graph_replay"):
        for live_m in live_values:
            x_cap.fill_(float("nan"))
            ids_cap.fill_(route_e + 77)
            wts_cap.fill_(float("nan"))
            if live_m > 0:
                x_cap[:live_m].copy_(x_all[:live_m])
                ids_cap[:live_m].copy_(ids_all[:live_m])
                wts_cap[:live_m].copy_(wts_all[:live_m])
            bufs_live.fc1.fill_(float("nan"))
            bufs_live.activated.fill_(float("nan"))
            bufs_live.fc2.fill_(float("nan"))
            bufs_live.fc2_scratch.view(torch.int32).fill_(0xDEADBEEF - (1 << 32))
            bufs_live.output.fill_(float("nan"))
            live_dev.fill_(live_m)

            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated(device) == mem_before, label
            if live_m > 0:
                assert torch.equal(
                    g_out[:live_m].view(view_dt), single_refs[:live_m].view(view_dt)
                ), f"{label} live_rows graph bitwise mismatch at live_m={live_m}"
            if live_m < cap:
                assert torch.all(torch.isnan(g_out[live_m:])), (
                    f"{label} live_rows graph wrote past live_m={live_m}"
                )


# ---------------------------------------------------------------------------
# 5. >2 GiB Int64 pool-offset addressing across K=4 (tier0) and K=5 (tier1)
# ---------------------------------------------------------------------------


def test_mul1_routed_decode_sm121_big_offset_int64_addressing_gpu() -> None:
    """Live K=4 and K=5 experts parked past 2^31 bytes match slot 0 bit-for-bit on SM121."""
    device = _require_sm121()
    props = torch.cuda.get_device_properties(device)
    hidden, inter, top_k = 4096, 1024, 8
    tile_cfg = (64, 256, 64, 256)
    route_num_experts = 1024
    desc_bits = 10
    cap = 16

    proj_u32_t0 = (hidden // 16) * (inter // 16) * trellis_tile_u32(4)
    proj_u32_t1 = (hidden // 16) * (inter // 16) * trellis_tile_u32(5)
    # 1 projection at (4096, 1024): K4 = 2 MiB, K5 = 2.5 MiB -> 520 slots w13 (>2.08 GiB), 1024 w2 (>2.05 GiB)
    n_t0_w13, n_t0_w2 = 540, 1024
    n_t1_w13, n_t1_w2 = 440, 880
    assert (n_t0_w13 + (n_t0_w13 - 1)) * proj_u32_t0 * 4 > (1 << 31)
    assert (n_t0_w2 - 1) * proj_u32_t0 * 4 >= (1 << 31) - proj_u32_t0 * 4
    assert (n_t1_w13 + (n_t1_w13 - 1)) * proj_u32_t1 * 4 > (1 << 31)
    assert (n_t1_w2 - 1) * proj_u32_t1 * 4 > (1 << 31)

    rng = np.random.default_rng(1026_600)
    gt0, gsuh0, gsvh0 = _make_projection_bundle(hidden, inter, 4, rng=rng, device=device)
    ut0, usuh0, usvh0 = _make_projection_bundle(hidden, inter, 4, rng=rng, device=device)
    dt0, dsuh0, dsvh0 = _make_projection_bundle(inter, hidden, 4, rng=rng, device=device)
    gt1, gsuh1, gsvh1 = _make_projection_bundle(hidden, inter, 5, rng=rng, device=device)
    ut1, usuh1, usvh1 = _make_projection_bundle(hidden, inter, 5, rng=rng, device=device)
    dt1, dsuh1, dsvh1 = _make_projection_bundle(inter, hidden, 5, rng=rng, device=device)

    w13_t0 = torch.empty((2 * n_t0_w13 * proj_u32_t0,), dtype=torch.int32, device=device)
    w13_t0[0:proj_u32_t0].copy_(gt0.view(torch.int32).reshape(-1))
    w13_t0[(n_t0_w13 - 1) * proj_u32_t0 : n_t0_w13 * proj_u32_t0].copy_(gt0.view(torch.int32).reshape(-1))
    w13_t0[n_t0_w13 * proj_u32_t0 : (n_t0_w13 + 1) * proj_u32_t0].copy_(ut0.view(torch.int32).reshape(-1))
    w13_t0[(2 * n_t0_w13 - 1) * proj_u32_t0 : 2 * n_t0_w13 * proj_u32_t0].copy_(ut0.view(torch.int32).reshape(-1))

    w2_t0 = torch.empty((n_t0_w2 * proj_u32_t0,), dtype=torch.int32, device=device)
    w2_t0[0:proj_u32_t0].copy_(dt0.view(torch.int32).reshape(-1))
    w2_t0[(n_t0_w2 - 1) * proj_u32_t0 : n_t0_w2 * proj_u32_t0].copy_(dt0.view(torch.int32).reshape(-1))

    w13_t1 = torch.empty((2 * n_t1_w13 * proj_u32_t1,), dtype=torch.int32, device=device)
    w13_t1[0:proj_u32_t1].copy_(gt1.view(torch.int32).reshape(-1))
    w13_t1[(n_t1_w13 - 1) * proj_u32_t1 : n_t1_w13 * proj_u32_t1].copy_(gt1.view(torch.int32).reshape(-1))
    w13_t1[n_t1_w13 * proj_u32_t1 : (n_t1_w13 + 1) * proj_u32_t1].copy_(ut1.view(torch.int32).reshape(-1))
    w13_t1[(2 * n_t1_w13 - 1) * proj_u32_t1 : 2 * n_t1_w13 * proj_u32_t1].copy_(ut1.view(torch.int32).reshape(-1))

    w2_t1 = torch.empty((n_t1_w2 * proj_u32_t1,), dtype=torch.int32, device=device)
    w2_t1[0:proj_u32_t1].copy_(dt1.view(torch.int32).reshape(-1))
    w2_t1[(n_t1_w2 - 1) * proj_u32_t1 : n_t1_w2 * proj_u32_t1].copy_(dt1.view(torch.int32).reshape(-1))

    dummy_scale = torch.zeros(4, dtype=torch.uint8, device=device)
    shell0 = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=1,
        activation="silu",
        fc1_tile_n=tile_cfg[1],
        fc2_tile_n=tile_cfg[3],
        device=device,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=4,
        mul1=MUL1_MULTIPLIER,
        tile_config=tile_cfg,
        dummy_scale=dummy_scale,
    )
    tier0 = replace(
        shell0,
        num_experts=n_t0_w13,
        w13=w13_t0,
        w2=w2_t0,
        w13_global_scale=torch.ones((n_t0_w13,), dtype=torch.float32, device=device),
        w2_global_scale=torch.ones((n_t0_w2,), dtype=torch.float32, device=device),
    )
    shell1 = prepare_trellis256_moe_weights(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=1,
        activation="silu",
        fc1_tile_n=tile_cfg[1],
        fc2_tile_n=tile_cfg[3],
        device=device,
        params_dtype=torch.float16,
        w13_layout="trellis_t256_proj",
        trellis_bits=5,
        mul1=MUL1_MULTIPLIER,
        tile_config=tile_cfg,
        dummy_scale=dummy_scale,
        workspace=shell0.workspace,
    )
    tier1 = replace(
        shell1,
        num_experts=n_t1_w13,
        w13=w13_t1,
        w2=w2_t1,
        w13_global_scale=torch.ones((n_t1_w13,), dtype=torch.float32, device=device),
        w2_global_scale=torch.ones((n_t1_w2,), dtype=torch.float32, device=device),
    )

    total = n_t0_w13 + n_t1_w13
    c_t1_low, c_t1_high = n_t0_w13, n_t0_w13 + 1
    g_suh_t = torch.ones((total, hidden), dtype=torch.float16, device=device)
    u_suh_t = torch.ones((total, hidden), dtype=torch.float16, device=device)
    d_svh_t = torch.ones((total, hidden), dtype=torch.float16, device=device)
    inter_t = torch.ones((total, 3 * inter), dtype=torch.float16, device=device)
    for idx in (0, 1):
        g_suh_t[idx] = gsuh0
        u_suh_t[idx] = usuh0
        d_svh_t[idx] = dsvh0
        inter_t[idx] = torch.cat((gsvh0, usvh0, dsuh0))
    for idx in (c_t1_low, c_t1_high):
        g_suh_t[idx] = gsuh1
        u_suh_t[idx] = usuh1
        d_svh_t[idx] = dsvh1
        inter_t[idx] = torch.cat((gsvh1, usvh1, dsuh1))
    rotations = MixedTrellisRotations(
        intermediate=inter_t, gate_suh=g_suh_t, up_suh=u_suh_t, down_svh=d_svh_t
    )

    t1_flag = 1 << desc_bits
    desc = torch.full((3, total), -1, dtype=torch.int32, device=device)
    t0_slots = torch.arange(n_t0_w13, dtype=torch.int32, device=device)
    t0_slots[1] = n_t0_w13 - 1
    t0_slots[n_t0_w13 - 1] = 1
    desc[0, :n_t0_w13] = t0_slots
    desc[1, :n_t0_w13] = t0_slots
    t1_slots = torch.arange(n_t1_w13, dtype=torch.int32, device=device)
    t1_slots[1] = n_t1_w13 - 1
    t1_slots[n_t1_w13 - 1] = 1
    desc[0, n_t0_w13:] = t1_flag | t1_slots
    desc[1, n_t0_w13:] = t1_flag | t1_slots
    desc[2, 0] = 0
    desc[2, 1] = n_t0_w2 - 1
    desc[2, c_t1_low] = t1_flag | 0
    desc[2, c_t1_high] = t1_flag | (n_t1_w2 - 1)

    mapping = torch.full((route_num_experts,), -1, dtype=torch.int32, device=device)
    mapping[0] = 0
    mapping[1] = 1
    mapping[2] = c_t1_low
    mapping[3] = c_t1_high

    slots = max_packed_route_slots(cap * top_k, 8, route_num_experts)
    launch = compile_mixed_trellis(
        size_m=cap,
        hidden_size=hidden,
        intermediate_size=inter,
        tier0_num_experts=n_t0_w13,
        tier1_num_experts=n_t1_w13,
        route_num_experts=route_num_experts,
        top_k=top_k,
        max_m_blocks=(slots + 7) // 8,
        sms=int(props.multi_processor_count),
        max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_cfg,
        tier0_bits=4,
        tier1_bits=5,
        trellis_codebook="mul1",
        swiglu_limit=None,
        activation="silu",
        moe_block_size=8,
        rotation_input_dtype="bf16",
        full_rotation_output_dtype="fp32",
        warp_specialized=False,
        _mul1_routed_decode_override=True,
    )
    assert launch.v41_mul1_inline_route_pack is True
    binding = bind_mixed_trellis(
        tier0,
        tier1,
        mapping,
        desc.reshape(-1),
        rotations,
        launch,
        gate_experts=(n_t0_w13, n_t1_w13),
        up_experts=(n_t0_w13, n_t1_w13),
    )
    buffers = make_mixed_trellis_buffers(
        launch, device=device, sms=int(props.multi_processor_count)
    )

    x = torch.from_numpy(
        rng.normal(0.0, 0.05, size=(6, hidden)).astype(np.float32)
    ).to(device=device, dtype=torch.bfloat16)
    wts = torch.full((6, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    ids_low = torch.tensor([[0, 2, 0, 2, 0, 2, 0, 2]] * 6, dtype=torch.int32, device=device)
    ids_high = torch.tensor([[1, 3, 1, 3, 1, 3, 1, 3]] * 6, dtype=torch.int32, device=device)

    out_low = run_bound_mixed_trellis(x, wts, ids_low, binding, buffers).clone()
    out_high = run_bound_mixed_trellis(x, wts, ids_high, binding, buffers).clone()
    torch.cuda.synchronize()
    assert torch.isfinite(out_high).all() and float(out_high.abs().max().item()) > 0.0
    assert torch.equal(out_low.view(torch.int32), out_high.view(torch.int32)), (
        "Big-offset (>2 GiB) Int64 addressing diverged on SM121 K=4/K=5"
    )


# ---------------------------------------------------------------------------
# 6. Sanitizer sweep target (compute-sanitizer --tool memcheck & --tool synccheck)
# ---------------------------------------------------------------------------


def test_mul1_routed_decode_sm121_sanitizer_sweep_gpu() -> None:
    """Compact multi-family exact + live_rows=True SM121 sweep for compute-sanitizer."""
    device = _require_sm121()
    props = torch.cuda.get_device_properties(device)

    cases = (
        ("qwen4_k45_i128_exact", 2048, 128, 256, 8, (4, 5), "silu", None, "bf16", False, True, (1, 17, 65)),
        ("qwen4_k23_i256_exact", 2048, 256, 256, 8, (2, 3), "silu", None, "bf16", False, True, (1, 17)),
        ("hy4f_k45_i768_live", 1536, 768, 512, 16, (4, 5), "silu", 10.0, "bf16", True, True, (0, 1, 19, 83, 128)),
        ("ernie55f_situ_exact", 2048, 1024, 512, 10, (4, 5), "situ", None, "fp32", False, True, (1, 17)),
        ("k35_postclamp_exact", 2048, 512, 256, 8, (3, 5), "silu_post_clamp", 10.0, "bf16", False, True, (1, 9)),
        ("v41_k2p53_i384_live", 5120, 384, 384, 6, (25, 3), "silu", 10.0, "bf16", True, False, (0, 7, 65)),
    )
    cap = 128
    for ci, (label, hidden, inter, route_e, top_k, bits, act, limit, out_dt, live_rows, use_ovr, ms) in enumerate(cases):
        num_experts = max(top_k + 2, 12)
        tiers, mapping, descriptor, rotations, slot_counts, gate_counts, up_counts, _, _, _, tile_cfg = (
            _build_mul1_fixture(
                hidden=hidden,
                intermediate=inter,
                tier_bits=bits,
                activation=act,
                device=device,
                seed=1026_900 + ci * 17,
                num_experts=num_experts,
                route_num_experts=route_e,
                decode_dense=False,
            )
        )
        slots = max_packed_route_slots(cap * top_k, 8, route_e)
        launch = compile_mixed_trellis(
            size_m=cap,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=slot_counts[0],
            tier1_num_experts=slot_counts[1],
            route_num_experts=route_e,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=int(props.multi_processor_count),
            max_shared_mem=int(props.shared_memory_per_block_optin),
            force_tile_config=tile_cfg,
            tier0_bits=bits[0],
            tier1_bits=bits[1],
            trellis_codebook="mul1",
            swiglu_limit=limit,
            activation=act,
            moe_block_size=8,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype=out_dt,
            warp_specialized=False,
            live_rows=live_rows,
            _mul1_routed_decode_override=(True if use_ovr else None),
        )
        assert launch.v41_mul1_inline_route_pack is True, label
        binding = bind_mixed_trellis(
            tiers[0],
            tiers[1],
            mapping,
            descriptor,
            rotations,
            launch,
            gate_experts=gate_counts,
            up_experts=up_counts,
        )
        bufs = make_mixed_trellis_buffers(
            launch, device=device, sms=int(props.multi_processor_count)
        )
        rng = np.random.default_rng(1026_950 + ci)
        x_all = torch.from_numpy(
            rng.normal(0.0, 0.05, size=(cap, hidden)).astype(np.float32)
        ).to(device=device, dtype=torch.bfloat16)
        ids_np = np.array(
            [[(r * 5 + k) % num_experts for k in range(top_k)] for r in range(cap)],
            dtype=np.int32,
        )
        ids_np[0, 0] = -1
        ids_all = torch.from_numpy(ids_np).to(device=device)
        wts_all = torch.full((cap, top_k), 1.0 / top_k, dtype=torch.float32, device=device)

        if live_rows:
            live_dev = torch.tensor([0], dtype=torch.int32, device=device)
            for m in ms:
                live_dev.fill_(m)
                out = run_bound_mixed_trellis(
                    x_all, wts_all, ids_all, binding, bufs, live_rows_ptr=live_dev
                )
                torch.cuda.synchronize()
                if m > 0:
                    assert torch.isfinite(out[:m]).all(), f"{label} live_m={m}"
        else:
            for m in ms:
                out = run_bound_mixed_trellis(
                    x_all[:m], wts_all[:m], ids_all[:m], binding, bufs
                )
                torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"{label} m={m}"
