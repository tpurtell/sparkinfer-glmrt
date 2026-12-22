"""Pure-CPU contract, oracle, checkpoint, and offline SM120/SM121 AOT tests for ``nvfp4_w4a16_linear``.

Runs completely without CUDA (``CUDA_VISIBLE_DEVICES=""``):
- ABI/operand/scalar/geometry validation and fail-closed checks
- Exhaustive 65,536-pair proof that finite ``E2M1 * E4M3FN`` is bit-exact in BF16
- Row-major vs ``F8_128x4`` scale-swizzle equivalence check
- Real ``meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`` header, scale-convention,
  and FP64/BF16 dequant oracle verification (skipped only if snapshot is absent)
- Offline SM120 and SM121 AOT export, C header verification, host dynamic-SMEM check,
  ``cuobjdump -res-usage`` asserting all 3 bitwise-identical kernels (``16x8``,
  ``32x128``, ``64x128``) have ``STACK:0 LOCAL:0`` (with ``16x8`` keeping
  ``REG <= 56``, 9 CTAs/SM), zero deprecation warnings
  from ``nvfp4_w4a16_linear``, and SASS instruction audit (native ``F2FP.BF16.E2M1``,
  ``F2FP.BF16.E4M3``, ``HMMA``, ``LDGSTS``, zero ``STL``/``LDL`` spills).
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
MUSE_GLIMMER_ASSISTANT_SNAPSHOT = Path(
    "/mnt/sparknest/hf-home/hub/"
    "models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/"
    "snapshots/29586efd3008f8df8f0c6fd573ec283e3cd85e43"
)

MUSE_GLIMMER_TP1_SHAPES = (
    ("fc", 33280, 6656),
    ("qkv", 6656, 6144),
    ("kv", 6656, 2048),
    ("q_proj", 6656, 4096),
    ("k_proj", 6656, 1024),
    ("v_proj", 6656, 1024),
    ("o_proj", 4096, 6656),
    ("gate_up", 6656, 39936),
    ("gate_proj", 6656, 19968),
    ("up_proj", 6656, 19968),
    ("down_proj", 19968, 6656),
)

MUSE_GLIMMER_TP2_SHAPES = (
    ("fc", 33280, 6656),
    ("qkv", 6656, 3072),
    ("kv", 6656, 1024),
    ("q_proj", 6656, 2048),
    ("k_proj", 6656, 512),
    ("v_proj", 6656, 512),
    ("o_proj", 2048, 6656),
    ("gate_up", 6656, 19968),
    ("gate_proj", 6656, 9984),
    ("up_proj", 6656, 9984),
    ("down_proj", 9984, 6656),
)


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
        timeout=600,
    )


def test_lazy_exports_and_contract_validation():
    import b12x.integration.cuteafd as cuteafd
    from b12x.integration.cuteafd.nvfp4_w4a16_linear import (
        NVFP4_W4A16_GROUP_SIZE,
        NVFP4_W4A16_K_ALIGNMENT,
        NVFP4_W4A16_LINEAR_ABI_VERSION,
        NVFP4_W4A16_MAX_N,
        _validate_runtime_scalars,
        nvfp4_w4a16_linear_operands,
        nvfp4_w4a16_linear_scalars,
    )

    assert cuteafd.compile_nvfp4_w4a16_linear_aot is not None
    assert cuteafd.dequantize_nvfp4_w4a16_reference is not None
    assert cuteafd.NVFP4_W4A16_LINEAR_ABI_VERSION == NVFP4_W4A16_LINEAR_ABI_VERSION == 1
    assert cuteafd.NVFP4_W4A16_MAX_N == NVFP4_W4A16_MAX_N == 65535 * 8
    assert NVFP4_W4A16_GROUP_SIZE == 16
    assert NVFP4_W4A16_K_ALIGNMENT == 128

    for output, expected_dtype in (("bf16", torch.bfloat16), ("f32", torch.float32)):
        base_ops = nvfp4_w4a16_linear_operands(output=output, live_rows=False)
        assert [o.name for o in base_ops] == [
            "x",
            "weight",
            "weight_scale",
            "weight_scale_2",
            "out",
        ]
        assert [o.dtype for o in base_ops] == [
            torch.bfloat16,
            torch.uint8,
            torch.uint8,
            torch.float32,
            expected_dtype,
        ]
        assert [o.role for o in base_ops] == ["in", "in", "in", "in", "out"]
        assert [o.align for o in base_ops] == [16, 16, 8, 4, 2 if output == "bf16" else 4]

        live_ops = nvfp4_w4a16_linear_operands(output=output, live_rows=True)
        assert [o.name for o in live_ops] == [o.name for o in base_ops] + ["live_rows_ptr"]
        assert live_ops[-1].dtype == torch.int32
        assert live_ops[-1].role == "in"
        assert live_ops[-1].align == 4

    scalars = nvfp4_w4a16_linear_scalars()
    assert [(s.name, s.ctype) for s in scalars] == [
        ("rows", "int32"),
        ("k", "int32"),
        ("n", "int32"),
        ("out_stride", "int32"),
    ]

    # Valid shapes (including every Muse-Glimmer TP1/TP2 shape and odd N / padded stride)
    for _, k, n in (*MUSE_GLIMMER_TP1_SHAPES, *MUSE_GLIMMER_TP2_SHAPES):
        _validate_runtime_scalars((0, k, n, n))
        _validate_runtime_scalars((16, k, n, n))
        _validate_runtime_scalars((64, k, n, n + 1024))
    _validate_runtime_scalars((1, 128, 1, 1))
    _validate_runtime_scalars((7, 9984, 135, 136))

    # Fail-closed validation
    with pytest.raises(ValueError, match="output must be"):
        nvfp4_w4a16_linear_operands(output="fp16")
    with pytest.raises(ValueError, match="live_rows must be a bool"):
        nvfp4_w4a16_linear_operands(live_rows=1)  # type: ignore[arg-type]
    for bad in (
        (-1, 128, 16, 16),
        (16, 0, 16, 16),
        (16, 64, 16, 16),
        (16, 144, 16, 16),
        (16, 128, 0, 16),
        (16, 128, NVFP4_W4A16_MAX_N + 1, NVFP4_W4A16_MAX_N + 1),
        (16, 128, 16, 8),
        (2**31, 128, 16, 16),
    ):
        with pytest.raises(ValueError):
            _validate_runtime_scalars(bad)


def test_exhaustive_e2m1_times_e4m3fn_is_exact_in_bf16():
    """Every finite E2M1 x E4M3FN product (all 256 x 256 pairs) is bit-exact in BF16."""
    from b12x.integration.cuteafd.nvfp4_w4a16_linear import dequantize_nvfp4_w4a16_reference

    # Build a 256-row x 16-col (1 group) matrix covering every E4M3 scale byte across rows,
    # and every packed byte 0..255 across 32 groups (K=512).
    n = 256
    k = 512
    weight = torch.arange(256, dtype=torch.uint8).unsqueeze(0).expand(n, 256).contiguous()
    # One unique scale byte per row, repeated across the 32 groups.
    weight_scale = torch.arange(256, dtype=torch.uint8).unsqueeze(1).expand(n, k // 16).contiguous()
    s2 = torch.tensor([1.0], dtype=torch.float32)

    w_f64 = dequantize_nvfp4_w4a16_reference(weight, weight_scale, s2, dtype=torch.float64)
    w_bf16_as_f64 = w_f64.to(torch.bfloat16).to(torch.float64)

    finite = torch.isfinite(w_f64)
    # E4M3FN has 2 NaN encodings (0x7F and 0xFF) -> 254 finite scale rows.
    assert int(finite.sum()) == 254 * k
    assert torch.equal(w_f64[finite], w_bf16_as_f64[finite])
    assert torch.isnan(w_bf16_as_f64[~finite]).all()

    # Check multiplier vs reciprocal scale conventions and float8_e4m3fn scale view parity.
    # Power-of-two scale (2^-12 vs 2^12) is bit-exact in both FP32 and FP64.
    s2_mul = torch.tensor([1.0 / 4096.0], dtype=torch.float32)
    s2_rec = torch.tensor([4096.0], dtype=torch.float32)
    w_mul = dequantize_nvfp4_w4a16_reference(
        weight[:64], weight_scale[:64], s2_mul, global_scale_kind="multiplier", dtype=torch.float64
    )
    w_rec = dequantize_nvfp4_w4a16_reference(
        weight[:64],
        weight_scale[:64].view(torch.float8_e4m3fn),
        s2_rec,
        global_scale_kind="reciprocal",
        dtype=torch.float64,
    )
    assert torch.equal(w_mul, w_rec)

    # Non-power-of-two FP32 scale matches within FP32 representation precision.
    s2_mul_np2 = torch.tensor([0.00025], dtype=torch.float32)
    s2_rec_np2 = torch.tensor([4000.0], dtype=torch.float32)
    w_mul_np2 = dequantize_nvfp4_w4a16_reference(
        weight[:64], weight_scale[:64], s2_mul_np2, global_scale_kind="multiplier", dtype=torch.float64
    )
    w_rec_np2 = dequantize_nvfp4_w4a16_reference(
        weight[:64], weight_scale[:64], s2_rec_np2, global_scale_kind="reciprocal", dtype=torch.float64
    )
    torch.testing.assert_close(w_mul_np2, w_rec_np2, atol=1e-9, rtol=1e-6)


def test_row_major_scale_matches_f8_128x4_swizzle_mapping():
    """Verify exact bijection between row-major [N, K/16] scales and b12x F8_128x4 swizzle."""
    from b12x._lib.intrinsics import swizzle_block_scale

    n, k = 136, 256
    groups = k // 16
    row_major = torch.arange(n * groups, dtype=torch.int64).reshape(n, groups)
    row_major_u8 = ((row_major * 37 + 13) % 120 + 8).to(torch.uint8)
    swizzled = swizzle_block_scale(row_major_u8.view(torch.float8_e4m3fn)).view(torch.uint8).reshape(-1)

    k_tiles = (groups + 3) // 4
    for r in range(n):
        for g in range(groups):
            off = (
                ((r // 128) * k_tiles + (g // 4)) * 512
                + (r % 32) * 16
                + ((r // 32) % 4) * 4
                + (g % 4)
            )
            assert int(swizzled[off]) == int(row_major_u8[r, g])


@pytest.mark.skipif(
    not (MUSE_GLIMMER_ASSISTANT_SNAPSHOT / "model.safetensors").is_file(),
    reason="local Muse-Glimmer-1.5-30B-NVFP4-assistant snapshot not mounted",
)
def test_real_muse_glimmer_assistant_checkpoint_headers_and_oracle():
    """Verify all 153 real checkpoint tensors, ModelOpt W4A16_NVFP4 scale convention, and FP64 oracle."""
    from b12x.integration.cuteafd.nvfp4_w4a16_linear import dequantize_nvfp4_w4a16_reference

    cfg = json.loads((MUSE_GLIMMER_ASSISTANT_SNAPSHOT / "config.json").read_text())
    assert cfg["architectures"] == ["DFlash2DraftModel"]
    assert cfg["hidden_size"] == 6656
    assert cfg["intermediate_size"] == 19968
    assert cfg["num_hidden_layers"] == 5
    assert cfg["num_attention_heads"] == 32
    assert cfg["num_key_value_heads"] == 8
    assert cfg["head_dim"] == 128
    assert cfg["sliding_window"] == 2048
    assert cfg["vocab_size"] == 202048
    assert cfg["rope_parameters"]["rope_theta"] == 500000.0
    dc = cfg["dflash_config"]
    assert dc["block_size"] == 16
    assert dc["mask_token_id"] == 201818
    assert dc["target_layer_ids"] == [1, 13, 25, 37, 49]
    assert dc["conv_kernel_size"] == 2
    assert dc["conv_group_size"] == 16
    assert dc["selector_rank"] == 256
    assert dc["selector_top_k"] == 16
    qc = cfg["quantization_config"]
    assert qc["quant_method"] == "modelopt"
    assert qc["quant_algo"] == "W4A16_NVFP4"
    assert qc["group_size"] == 16

    st_path = MUSE_GLIMMER_ASSISTANT_SNAPSHOT / "model.safetensors"
    with st_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
        header.pop("__metadata__", None)

        assert len(header) == 153
        assert not any(k.endswith(".input_scale") for k in header), "W4A16_NVFP4 must have no input_scale"

        nvfp4_stems = sorted(k[:-len(".weight_scale_2")] for k in header if k.endswith(".weight_scale_2"))
        assert len(nvfp4_stems) == 36  # fc + 5 layers * 7 projections

        def read_f32_scalar(name: str) -> float:
            s, e = header[name]["data_offsets"]
            assert e - s == 4
            f.seek(data_start + s)
            return struct.unpack("<f", f.read(4))[0]

        for stem in nvfp4_stems:
            w_info = header[f"{stem}.weight"]
            s_info = header[f"{stem}.weight_scale"]
            s2_info = header[f"{stem}.weight_scale_2"]
            assert w_info["dtype"] == "U8"
            assert s_info["dtype"] == "F8_E4M3"
            assert s2_info["dtype"] == "F32"
            assert s2_info["shape"] == []
            n, k_half = w_info["shape"]
            k = k_half * 2
            assert k % 128 == 0, f"{stem}: K={k} not divisible by 128"
            assert s_info["shape"] == [n, k // 16]
            s2 = read_f32_scalar(f"{stem}.weight_scale_2")
            assert 1e-5 < s2 < 1e-2, f"{stem}: unexpected weight_scale_2={s2}"

        # Confirm exact weight_scale_2 sharing across Q/K/V and gate/up per layer.
        for layer in range(5):
            q_s2 = read_f32_scalar(f"layers.{layer}.self_attn.q_proj.weight_scale_2")
            k_s2 = read_f32_scalar(f"layers.{layer}.self_attn.k_proj.weight_scale_2")
            v_s2 = read_f32_scalar(f"layers.{layer}.self_attn.v_proj.weight_scale_2")
            g_s2 = read_f32_scalar(f"layers.{layer}.mlp.gate_proj.weight_scale_2")
            u_s2 = read_f32_scalar(f"layers.{layer}.mlp.up_proj.weight_scale_2")
            assert q_s2 == k_s2 == v_s2
            assert g_s2 == u_s2

        # Dequantize sample rows from real tensors and verify multiplier semantics + BF16 exactness.
        gen = torch.Generator(device="cpu").manual_seed(1098)
        sample_stems = (
            "fc",
            "layers.0.self_attn.q_proj",
            "layers.0.self_attn.k_proj",
            "layers.0.self_attn.v_proj",
            "layers.0.self_attn.o_proj",
            "layers.0.mlp.gate_proj",
            "layers.0.mlp.up_proj",
            "layers.0.mlp.down_proj",
        )
        for stem in sample_stems:
            w_info = header[f"{stem}.weight"]
            s_info = header[f"{stem}.weight_scale"]
            n_full, k_half = w_info["shape"]
            k = k_half * 2
            n_slice = min(32, n_full)

            f.seek(data_start + w_info["data_offsets"][0])
            w_bytes = bytearray(f.read(n_slice * k_half))
            w_t = torch.frombuffer(w_bytes, dtype=torch.uint8).reshape(n_slice, k_half)

            f.seek(data_start + s_info["data_offsets"][0])
            s_bytes = bytearray(f.read(n_slice * (k // 16)))
            s_t = torch.frombuffer(s_bytes, dtype=torch.uint8).reshape(n_slice, k // 16)

            s2_val = read_f32_scalar(f"{stem}.weight_scale_2")
            s2_t = torch.tensor([s2_val], dtype=torch.float32)

            w_mul = dequantize_nvfp4_w4a16_reference(
                w_t, s_t, s2_t, global_scale_kind="multiplier", dtype=torch.float64
            )
            w_rec = dequantize_nvfp4_w4a16_reference(
                w_t, s_t, s2_t, global_scale_kind="reciprocal", dtype=torch.float64
            )
            assert torch.isfinite(w_mul).all()
            rms_mul = float(w_mul.pow(2).mean().sqrt())
            rms_rec = float(w_rec.pow(2).mean().sqrt())
            assert 0.01 < rms_mul < 0.10, f"{stem}: unexpected multiplier rms={rms_mul}"
            assert rms_rec > 1e5, f"{stem}: reciprocal should blow up, got {rms_rec}"

            # Unscaled inner product weights (E2M1 * E4M3FN) must be bit-exact in BF16.
            w_inner_f64 = dequantize_nvfp4_w4a16_reference(
                w_t, s_t, 1.0, global_scale_kind="multiplier", dtype=torch.float64
            )
            assert torch.equal(w_inner_f64, w_inner_f64.to(torch.bfloat16).to(torch.float64))

            # Verify FP32 matmul over BF16-widened inner weights + FP32 scale_2 epilogue vs FP64 oracle.
            x = torch.randn((4, k), generator=gen, dtype=torch.bfloat16)
            ref_f64 = (x.double() @ w_mul.T).float()
            emul_f32 = (x.float() @ w_inner_f64.to(torch.bfloat16).float().T) * s2_val
            rel_err = float((ref_f64 - emul_f32).abs().max() / ref_f64.abs().max().clamp_min(1e-6))
            assert rel_err < 1e-5, f"{stem}: FP32-via-BF16 vs FP64 rel_err={rel_err}"

        # Verify TP1 & TP2 context K/V suffix slicing shifts BOTH packed weight (q_rows * K/2)
        # and scale (q_rows * K/16) with shared weight_scale_2 unchanged.
        def read_u8_2d(name: str) -> torch.Tensor:
            info = header[name]
            s, e = info["data_offsets"]
            f.seek(data_start + s)
            raw = bytearray(f.read(e - s))
            return torch.frombuffer(raw, dtype=torch.uint8).reshape(info["shape"]).clone()

        q_w = read_u8_2d("layers.0.self_attn.q_proj.weight")
        k_w = read_u8_2d("layers.0.self_attn.k_proj.weight")
        v_w = read_u8_2d("layers.0.self_attn.v_proj.weight")
        q_s = read_u8_2d("layers.0.self_attn.q_proj.weight_scale")
        k_s = read_u8_2d("layers.0.self_attn.k_proj.weight_scale")
        v_s = read_u8_2d("layers.0.self_attn.v_proj.weight_scale")
        s2_qkv = read_f32_scalar("layers.0.self_attn.q_proj.weight_scale_2")
        k_width = int(q_w.shape[1]) * 2
        for ranks in (1, 2):
            for rank in range(ranks):
                qr = q_w.shape[0] // ranks
                kr = k_w.shape[0] // ranks
                vr = v_w.shape[0] // ranks
                wq_r = q_w[rank * qr : (rank + 1) * qr]
                wk_r = k_w[rank * kr : (rank + 1) * kr]
                wv_r = v_w[rank * vr : (rank + 1) * vr]
                sq_r = q_s[rank * qr : (rank + 1) * qr]
                sk_r = k_s[rank * kr : (rank + 1) * kr]
                sv_r = v_s[rank * vr : (rank + 1) * vr]

                qkv_w_flat = torch.cat((wq_r, wk_r, wv_r), dim=0).contiguous().reshape(-1)
                qkv_s_flat = torch.cat((sq_r, sk_r, sv_r), dim=0).contiguous().reshape(-1)
                kv_w_sliced = qkv_w_flat[qr * (k_width // 2) :].reshape(kr + vr, k_width // 2)
                kv_s_sliced = qkv_s_flat[qr * (k_width // 16) :].reshape(kr + vr, k_width // 16)

                deq_sliced = dequantize_nvfp4_w4a16_reference(kv_w_sliced, kv_s_sliced, s2_qkv)
                deq_indep = torch.cat(
                    (
                        dequantize_nvfp4_w4a16_reference(wk_r, sk_r, s2_qkv),
                        dequantize_nvfp4_w4a16_reference(wv_r, sv_r, s2_qkv),
                    ),
                    dim=0,
                )
                assert torch.equal(deq_sliced, deq_indep), f"TP{ranks} rank {rank} K/V suffix mismatch"


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_offline_aot_export_header_smem_zero_spill_and_sass(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export asserting exact ABI, STACK:0 LOCAL:0, SMEM, and SASS."""
    code = rf"""
import re
import struct
import subprocess
import warnings
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import NVFP4_W4A16_MAX_N, compile_nvfp4_w4a16_linear_aot

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

def extract_cubins(blob: bytes) -> list[bytes]:
    elf_magic = b"\x7fELF"
    elf64_le = b"\x7fELF\x02\x01"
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
        for i in range(shcount):
            entry = shoff + i * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for i in range(phcount):
            entry = phoff + i * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)

cases = [
    ("bf16", "multiplier", False),
    ("bf16", "multiplier", True),
    ("f32", "multiplier", False),
    ("f32", "multiplier", True),
    ("bf16", "reciprocal", False),
]

with exportable_compilation(), warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")
    for output, scale_kind, live_rows in cases:
        suffix = ""
        if scale_kind != "multiplier":
            suffix += f"_{{scale_kind}}"
        if live_rows:
            suffix += "_live"
        stem = f"nvfp4_w4a16_linear_{{output}}{{suffix}}"
        sym = f"cuteafd_{{stem}}"

        prog = compile_nvfp4_w4a16_linear_aot(
            output=output,
            global_scale_kind=scale_kind,
            live_rows=live_rows,
        )
        assert prog.scratch_bytes(16) == {{}}
        assert prog.scratch_bytes(2048) == {{}}
        assert prog.geometry["abi_version"] == 1
        assert prog.geometry["encoding"] == "nvfp4_w4a16"
        assert prog.geometry["group_size"] == 16
        assert prog.geometry["k_alignment"] == 128
        assert prog.geometry["global_scale_kind"] == scale_kind
        assert prog.geometry["output_dtype"] == output
        assert prog.geometry["tile_shape"] == (16, 8)
        assert prog.geometry["tiled_shapes"] == ((32, 128), (64, 128))
        assert prog.geometry["tiled_min_rows"] == 16
        assert prog.geometry["grid_order"] == "m_major_n_minor"
        assert prog.geometry["max_n"] == NVFP4_W4A16_MAX_N
        assert prog.geometry["exact_row_cap"] == 2**31 - 1
        assert prog.geometry.get("live_rows", False) is live_rows

        prog.export_to_c(str(out_dir), stem, sym)
        hdr = validate_exported_header(prog, out_dir / f"{{stem}}.h", sym)
        expected_args = 11 if live_rows else 10  # 5(+1) ptrs + 4 scalars + stream
        assert hdr["argument_count"] == expected_args, f"{{stem}}: {{hdr}}"

        obj_path = out_dir / f"{{stem}}.o"
        cubins = extract_cubins(obj_path.read_bytes())
        assert len(cubins) == 1, f"{{stem}}: expected 1 cubin, got {{len(cubins)}}"
        cubin_path = out_dir / f"{{stem}}.cubin"
        cubin_path.write_bytes(cubins[0])

        # Resource audit: 3 bitwise-identical kernels (16x8 low-M, 32x128 mid-M, 64x128 high-M),
        # ALL with STACK=0, LOCAL=0; low-M 16x8 keeps REG<=56 (9 CTAs/SM).
        res_out = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
        rows = []
        fn = None
        for line in res_out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((
                    fn,
                    int(vals["REG"]),
                    int(vals.get("STACK", "0")),
                    int(vals.get("SHARED", "0")),
                    int(vals.get("LOCAL", "0")),
                ))
                fn = None
        assert len(rows) == 3, f"{{stem}}: expected 3 kernels (16x8, 32x128, 64x128), got {{rows}}"
        for fn_name, reg, stack, shared, local in rows:
            assert stack == 0, f"{{arch}} {{stem}} {{fn_name}}: STACK={{stack}}"
            assert local == 0, f"{{arch}} {{stem}} {{fn_name}}: LOCAL={{local}}"
            assert reg <= 255, f"{{arch}} {{stem}} {{fn_name}}: REG={{reg}} exceeds 255"
        low_m_regs = [r for _, r, _, _, _ in rows if r <= 56]
        assert len(low_m_regs) == 1, f"{{arch}} {{stem}}: expected 1 low-M 16x8 kernel with REG<=56, got {{rows}}"
        mid_m_regs = [r for _, r, _, _, _ in rows if 56 < r <= 212]
        assert len(mid_m_regs) == 1, f"{{arch}} {{stem}}: expected 1 mid-M 32x128 kernel with REG<=212, got {{rows}}"

        # Verify dynamic SMEM sizes in host launch code: 1536 B (0x600), 32 KiB (0x8000), 64 KiB (0x10000).
        host_asm = subprocess.check_output(["objdump", "-d", str(obj_path)], text=True)
        for imm in ("0x600", "0x8000", "0x10000"):
            assert re.search(rf"\b{{re.escape(imm)}}\b", host_asm), (
                f"{{arch}} {{stem}}: missing dynamic SMEM immediate {{imm}}"
            )

        # SASS audit: native SM12x E2M1/E4M3/HMMA/LDGSTS instructions, zero STL/LDL spills,
        # and every staged K-loop LDS.128 strictly bracketed by BAR.SYNC before the stage refill LDGSTS.
        sass = subprocess.check_output(["cuobjdump", "-sass", str(cubin_path)], text=True)
        assert "HMMA.16816.F32.BF16" in sass, f"{{arch}} {{stem}}: missing BF16 HMMA"
        assert "F2FP.BF16.E2M1" in sass, f"{{arch}} {{stem}}: missing native SM12x E2M1 widen"
        assert "F2FP.BF16.E4M3" in sass, f"{{arch}} {{stem}}: missing native SM12x E4M3 widen"
        assert "LDGSTS" in sass, f"{{arch}} {{stem}}: missing cp.async LDGSTS in tiled kernels"
        assert not re.search(r"\b(STL|LDL)\b", sass), f"{{arch}} {{stem}}: found local spill in SASS"

        tiled_funcs = [f for f in sass.split("Function : ")[1:] if "Nvfp4W4A16Tiled" in f.splitlines()[0]]
        assert len(tiled_funcs) == 2, f"{{arch}} {{stem}}: expected 2 tiled kernels in SASS"
        for tf in tiled_funcs:
            tf_name = tf.splitlines()[0].strip()
            events = []
            for ln in tf.splitlines():
                for tok in ("BAR.SYNC", "LDGSTS", "LDS.128", "LDGDEPBAR", "DEPBAR"):
                    if tok in ln:
                        events.append(tok)
                        break
            comp = []
            for ev in events:
                if comp and comp[-1][0] == ev:
                    comp[-1] = (ev, comp[-1][1] + 1)
                else:
                    comp.append((ev, 1))
            lds_total = len(re.findall(r"\bLDS\.128\b", tf))
            expected_seq = (
                [
                    ("LDGSTS", 4), ("LDGDEPBAR", 1), ("LDGSTS", 4), ("LDGDEPBAR", 1),
                    ("DEPBAR", 1), ("BAR.SYNC", 1), ("LDS.128", 8), ("BAR.SYNC", 1), ("LDGSTS", 4), ("LDGDEPBAR", 1),
                    ("DEPBAR", 2), ("BAR.SYNC", 1), ("LDS.128", 8), ("BAR.SYNC", 1), ("LDGSTS", 4), ("LDGDEPBAR", 1),
                    ("BAR.SYNC", 2), ("LDS.128", 24), ("BAR.SYNC", 2), ("LDS.128", 24),
                ]
                if lds_total == 64
                else [
                    ("LDGSTS", 8), ("LDGDEPBAR", 1), ("LDGSTS", 8), ("LDGDEPBAR", 1),
                    ("DEPBAR", 1), ("BAR.SYNC", 1), ("LDS.128", 16), ("BAR.SYNC", 1), ("LDGSTS", 8), ("LDGDEPBAR", 1),
                    ("DEPBAR", 2), ("BAR.SYNC", 1), ("LDS.128", 16), ("BAR.SYNC", 1), ("LDGSTS", 8), ("LDGDEPBAR", 1),
                    ("BAR.SYNC", 2), ("LDS.128", 48), ("BAR.SYNC", 2), ("LDS.128", 48),
                ]
            )
            assert comp == expected_seq, (
                f"{{arch}} {{stem}} {{tf_name}}: unexpected SMEM barrier/load sequence: {{comp}}"
            )

        print(f"OK {{arch}} {{stem}}: " + ", ".join(f"k{{i}}(REG={{r}},STK={{st}},LOC={{lo}},SHM={{sh}})" for i, (_, r, st, sh, lo) in enumerate(rows)))

own_deprecations = [
    f"{{w.filename}}:{{w.lineno}}: {{w.message}}"
    for w in caught_warnings
    if issubclass(w.category, DeprecationWarning) and "nvfp4_w4a16_linear" in str(w.filename)
]
assert not own_deprecations, f"{{arch}}: unexpected DeprecationWarnings in nvfp4_w4a16_linear: {{own_deprecations}}"

assert not torch.cuda.is_initialized()
"""
    proc = _run_cpu_py(code, tmp_path)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    print("\n" + proc.stdout.strip())
    assert f"OK {arch} nvfp4_w4a16_linear_bf16:" in proc.stdout
    assert f"OK {arch} nvfp4_w4a16_linear_bf16_live:" in proc.stdout
    assert f"OK {arch} nvfp4_w4a16_linear_f32:" in proc.stdout
    assert f"OK {arch} nvfp4_w4a16_linear_f32_live:" in proc.stdout
    assert f"OK {arch} nvfp4_w4a16_linear_bf16_reciprocal:" in proc.stdout
