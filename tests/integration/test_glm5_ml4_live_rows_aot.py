"""CPU offline AOT + SM12x GPU verification for #343 GLM 5.3 + Mistral Large 4 ``*d_live_rows`` decode kernels."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]


def _run_cpu_py(code: str, tmp_path: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_glm5_ml4_live_rows_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header validation, zero-spill cubin audit, and fail-closed checks."""
    code = rf"""
import inspect
import re
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import GLM53, exportable_compilation, validate_exported_header
from b12x.integration.cuteafd._glm_kernels import GlmAddRmsNorm, GlmIndexPost, GlmQueryRope
from b12x.integration.cuteafd import glm_attention as attn
from b12x.integration.cuteafd import glm_ffn as ffn
from b12x.integration.cuteafd import glm_indexer as idx
from b12x.integration.cuteafd import glm_sparse_mla as smla
from b12x.integration.cuteafd import mistral_large4 as ml4

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Verify internal live_rows_ptr signatures and non-live __call__ signature preservation.
for cls, method in (
    (GlmAddRmsNorm, "_launch"),
    (GlmAddRmsNorm, "kernel"),
    (GlmQueryRope, "_launch"),
    (GlmQueryRope, "kernel"),
    (GlmIndexPost, "_launch"),
    (GlmIndexPost, "kernel"),
    (ml4.LayerNormBias, "_launch"),
    (ml4.LayerNormBias, "kernel"),
    (ml4._RankPack, "_launch"),
):
    sig = inspect.signature(getattr(cls, method))
    assert "live_rows_ptr" in sig.parameters, f"{{cls.__name__}}.{{method}} missing live_rows_ptr"
    assert sig.parameters["live_rows_ptr"].default is None, f"{{cls.__name__}}.{{method}} default not None"

for cls in (GlmAddRmsNorm, GlmQueryRope, GlmIndexPost, ml4.LayerNormBias, ml4._RankPack):
    call_sig = inspect.signature(cls.__call__)
    assert "live_rows_ptr" not in call_sig.parameters, (
        f"{{cls.__name__}}.__call__ must stay unchanged for byte-exact non-live .h preservation"
    )

g = GLM53
g_tp2 = replace(g, heads=g.heads // 2)
ml4_g = ml4.ML4
ml4_tp2 = replace(ml4_g, heads=ml4_g.heads // 2)

cases = [
    # GLM5 / ML4 norms, router, expert input quant, FFN
    ("glm_norm", lambda live: ffn.compile_glm_norm_aot(g, live_rows=live)),
    ("glm_norm_head_split", lambda live: ffn.compile_glm_norm_aot(g, head_split=True, live_rows=live)),
    ("ml4_norm", lambda live: ffn.compile_glm_norm_aot(ml4_g, live_rows=live)),
    ("glm_router_scores", lambda live: ffn.compile_glm_router_scores_aot(g, live_rows=live)),
    ("ml4_router_scores", lambda live: ffn.compile_glm_router_scores_aot(ml4_g, live_rows=live)),
    ("glm_expert_input_quant", lambda live: ffn.compile_glm_expert_input_quant_aot(g, live_rows=live)),
    ("glm_ffn_i2048_w8_m64", lambda live: ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=64, fp8_only="decode", live_rows=live)),
    ("glm_ffn_i2048_bf16_m64", lambda live: ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=64, live_rows=live)),
    ("glm_ffn_i2048_fp8_m64", lambda live: ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=64, fp8=True, live_rows=live)),
    ("glm_ffn_i12288_w8_m64", lambda live: ffn.compile_glm_ffn_aot(g, inter=12288, max_rows=64, fp8_only="decode", live_rows=live)),
    # GLM5 attention stages
    ("glm_stage_rank_pack_fp8_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, live_rows=live)),
    ("glm_stage_rank_pack_bf16_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="bf16", live_rows=live)),
    ("glm_stage_rank_pack_i8_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i8", live_rows=live)),
    ("glm_stage_rank_pack_i4_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i4", live_rows=live)),
    ("glm_stage_query_rope_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="query_rope", max_rows=64, live_rows=live)),
    ("glm_stage_query_rope_ctx_m64", lambda live: attn.compile_glm_attention_stage_aot(g_tp2, stage="query_rope", max_rows=64, query_row=g.heads * g.latent_dim, live_rows=live)),
    ("glm_stage_index_post_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="index_post", max_rows=64, live_rows=live)),
    ("glm_stage_absorb_w8_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="absorb", max_rows=64, fp8_only="decode", live_rows=live)),
    ("glm_stage_absorb_bf16_ctx_m64", lambda live: attn.compile_glm_attention_stage_aot(g_tp2, stage="absorb", max_rows=64, query_row=g.heads * g.latent_dim, live_rows=live)),
    ("glm_stage_values_w8_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="values", max_rows=64, fp8_only="decode", live_rows=live)),
    ("glm_stage_values_bf16_m64", lambda live: attn.compile_glm_attention_stage_aot(g, stage="values", max_rows=64, live_rows=live)),
    # GLM5 fused attention producers and output
    ("glm_producer_w8_m64", lambda live: attn.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=live)),
    ("glm_producer_w8_ctx_m64", lambda live: attn.compile_glm_producer_aot(g_tp2, max_rows=64, fp8_only="decode", query_row=g.heads * g.latent_dim, live_rows=live)),
    ("glm_producer_w8_i8_m64", lambda live: attn.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", kv_cache="i8", live_rows=live)),
    ("glm_producer_bf16_m64", lambda live: attn.compile_glm_producer_aot(g, max_rows=64, live_rows=live)),
    ("glm_producer_fp8_m64", lambda live: attn.compile_glm_producer_aot(g, max_rows=64, fp8=True, live_rows=live)),
    ("glm_index_producer_w8_m64", lambda live: attn.compile_glm_index_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=live)),
    ("glm_index_producer_bf16_m64", lambda live: attn.compile_glm_index_producer_aot(g, max_rows=64, live_rows=live)),
    ("glm_index_producer_fp8_m64", lambda live: attn.compile_glm_index_producer_aot(g, max_rows=64, fp8=True, live_rows=live)),
    ("glm_o_w8_m64", lambda live: attn.compile_glm_o_aot(g, max_rows=64, fp8_only="decode", live_rows=live)),
    ("glm_o_bf16_m64", lambda live: attn.compile_glm_o_aot(g, max_rows=64, live_rows=live)),
    ("glm_o_fp8_m64", lambda live: attn.compile_glm_o_aot(g, max_rows=64, fp8=True, live_rows=live)),
    # Mistral Large 4 decode kernels
    ("ml4_query_scale_rope_m64", lambda live: ml4.compile_query_scale_aot(ml4_g, rope=True, max_rows=64, live_rows=live)),
    ("ml4_query_scale_nope_m64", lambda live: ml4.compile_query_scale_aot(ml4_g, rope=False, max_rows=64, live_rows=live)),
    ("ml4_index_query_scale_m64", lambda live: ml4.compile_query_scale_aot(ml4_g, rope=False, max_rows=64, heads=ml4_g.index_heads, head_dim=ml4_g.index_head_dim, live_rows=live)),
    ("ml42_query_scale_ctx_m64", lambda live: ml4.compile_query_scale_aot(ml4_tp2, rope=True, max_rows=64, query_row=ml4_g.heads * (ml4_g.kv_lora_rank + ml4_g.qk_rope_dim), live_rows=live)),
    ("ml4_layer_norm_m64", lambda live: ml4.compile_layer_norm_aot(width=ml4_g.hidden, max_rows=64, eps=ml4_g.index_norm_eps, live_rows=live)),
    ("ml4_index_post_rope_m64", lambda live: ml4.compile_index_post_aot(ml4_g, rope=True, max_rows=64, live_rows=live)),
    ("ml4_index_post_nope_m64", lambda live: ml4.compile_index_post_aot(ml4_g, rope=False, max_rows=64, live_rows=live)),
    ("ml4_rank_pack_rope_m64", lambda live: ml4.compile_rank_pack_aot(ml4_g, rope=True, max_rows=64, live_rows=live)),
    ("ml4_rank_pack_nope_m64", lambda live: ml4.compile_rank_pack_aot(ml4_g, rope=False, max_rows=64, live_rows=live)),
    ("ml4_rank_pack_i4_m64", lambda live: ml4.compile_rank_pack_aot(ml4_g, rope=True, max_rows=64, kv_cache="i4", live_rows=live)),
    ("ml4_absorb_rope_m64", lambda live: ml4.compile_kv_b_aot(ml4_g, stage="absorb", rope=True, max_rows=64, live_rows=live)),
    ("ml4_absorb_nope_m64", lambda live: ml4.compile_kv_b_aot(ml4_g, stage="absorb", rope=False, max_rows=64, live_rows=live)),
    ("ml42_absorb_ctx_m64", lambda live: ml4.compile_kv_b_aot(ml4_tp2, stage="absorb", rope=True, max_rows=64, query_row=ml4_g.heads * (ml4_g.kv_lora_rank + ml4_g.qk_rope_dim), live_rows=live)),
    ("ml4_values_m64", lambda live: ml4.compile_kv_b_aot(ml4_g, stage="values", rope=True, max_rows=64, live_rows=live)),
    ("ml4_index_q_decode_m64", lambda live: ml4.compile_index_q_fp8_aot(ml4_g, mode="decode", max_rows=64, live_rows=live)),
    ("ml4_draft_producer_m64", lambda live: ml4.compile_draft_producer_aot(ml4.ML4_DRAFT, max_rows=64, live_rows=live)),
    ("ml4_draft2_producer_m64", lambda live: ml4.compile_draft_producer_aot(ml4.ML4_DRAFT_TP2, max_rows=64, live_rows=live)),
    ("ml4_draft_output_m64", lambda live: ml4.compile_draft_output_aot(ml4.ML4_DRAFT, max_rows=64, live_rows=live)),
    ("ml4_draft2_output_m64", lambda live: ml4.compile_draft_output_aot(ml4.ML4_DRAFT_TP2, max_rows=64, live_rows=live)),
    # Existing live-capable GLM5/ML4 indexer & sparse MLA decode programs (smoke audit)
    ("glm_index_topk_m64", lambda live: idx.compile_glm_index_topk_aot(g, max_rows=64, max_pages=1024, mode="decode", live_rows=live)),
    ("ml4_index_topk_m64", lambda live: idx.compile_glm_index_topk_aot(ml4.rope_attention(ml4_g), max_rows=64, max_pages=1024, mode="decode", live_rows=live)),
    ("glm_sparse_mla_m64", lambda live: smla.compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, live_rows=live)),
    ("ml4_sparse_mla_rope_m64", lambda live: ml4.compile_sparse_mla_aot(ml4_g, rope=True, route="decode", max_rows=64, live_rows=live)),
    ("ml4_sparse_mla_nope_m64", lambda live: ml4.compile_sparse_mla_aot(ml4_g, rope=False, route="decode", max_rows=64, live_rows=live)),
]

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

def audit_object_res_usage(obj_path: Path, scratch_dir: Path) -> list[tuple[str, int, int, int, int]]:
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no embedded CUDA cubins found in {{obj_path}}"
    rows = []
    for ci, cubin in enumerate(cubins):
        cubin_path = scratch_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        cubin_path.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
        cur_fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((
                    cur_fn,
                    int(vals["REG"]),
                    int(vals.get("STACK", "0")),
                    int(vals.get("SHARED", "0")),
                    int(vals.get("LOCAL", "0")),
                ))
                cur_fn = None
    assert rows, f"no GPU functions found in {{obj_path}}"
    return rows

def extract_wrapper_params(header_path: Path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{{re.escape(sym)}}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, f"wrapper declaration not found in {{header_path}}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

with exportable_compilation():
    for label, build in cases:
        base = build(False)
        live = build(True)

        assert "live_rows_ptr" not in [o.name for o in base.operands], label
        assert "live_rows" not in base.geometry, label

        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].role == "in", label
        assert live.operands[-1].align == 4, label
        assert live.operands[-1].dtype == torch.int32, label
        assert live.scalars == base.scalars, label
        assert live.geometry.get("live_rows") is True, label
        assert {{k: v for k, v in live.geometry.items() if k != "live_rows"}} == base.geometry, label

        sym_base = f"{{label}}_base"
        sym_live = f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_base, sym_base)
        live.export_to_c(str(out_dir), sym_live, sym_live)
        validate_exported_header(base, out_dir / f"{{sym_base}}.h", sym_base)
        validate_exported_header(live, out_dir / f"{{sym_live}}.h", sym_live)

        # Verify non-live symbols never gained a trailing _None mangling from optional parameters.
        if label in (
            "glm_norm", "glm_stage_query_rope_m64", "glm_stage_index_post_m64",
            "ml4_layer_norm_m64", "ml4_index_post_rope_m64", "ml4_rank_pack_rope_m64",
        ):
            assert "_None(" not in (out_dir / f"{{sym_base}}.h").read_text(), label

        base_params = extract_wrapper_params(out_dir / f"{{sym_base}}.h", sym_base)
        live_params = extract_wrapper_params(out_dir / f"{{sym_live}}.h", sym_live)
        n_base_ops = len(base.operands)
        assert len(live_params) == len(base_params) + 1, (label, base_params, live_params)
        assert base_params[1 : 1 + n_base_ops] == live_params[1 : 1 + n_base_ops], label
        assert base_params[1 + n_base_ops :] == live_params[2 + n_base_ops :], label
        assert "*" in live_params[1 + n_base_ops], (label, live_params[1 + n_base_ops])

        base_res = audit_object_res_usage(out_dir / f"{{sym_base}}.o", cubin_dir)
        live_res = audit_object_res_usage(out_dir / f"{{sym_live}}.o", cubin_dir)
        assert len(live_res) <= len(base_res), f"{{label}}: duplicate kernels ({{len(live_res)}} > {{len(base_res)}})"
        for fn, reg, stack, shared, local in live_res:
            assert stack == 0 and local == 0, (
                f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )
        print(
            f"AUDIT {{arch}} {{label}}: base_k={{len(base_res)}} live_k={{len(live_res)}} "
            f"base_reg={{max(r[1] for r in base_res)}} live_reg={{max(r[1] for r in live_res)}} "
            f"STACK=0 LOCAL=0",
            flush=True,
        )

# 2. Prefill / unsupported paths must fail closed when live_rows=True.
for desc, fn in (
    ("glm_producer_prefill", lambda: attn.compile_glm_producer_aot(g, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("glm_index_producer_prefill", lambda: attn.compile_glm_index_producer_aot(g, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("glm_o_prefill", lambda: attn.compile_glm_o_aot(g, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("glm_stage_absorb_prefill", lambda: attn.compile_glm_attention_stage_aot(g, stage="absorb", max_rows=512, fp8_only="prefill", live_rows=True)),
    ("glm_stage_values_prefill", lambda: attn.compile_glm_attention_stage_aot(g, stage="values", max_rows=512, fp8_only="prefill", live_rows=True)),
    ("glm_ffn_w8_prefill", lambda: ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("glm_ffn_tensor_prefill", lambda: ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=512, fp8_only="prefill", tensor_scales=True, live_rows=True)),
    ("ml4_index_q_prefill", lambda: ml4.compile_index_q_fp8_aot(ml4_g, mode="prefill", max_rows=512, live_rows=True)),
    ("glm_index_topk_prefill", lambda: idx.compile_glm_index_topk_aot(g, max_rows=64, max_pages=1024, mode="prefill", live_rows=True)),
    ("ml4_sparse_mla_prefill", lambda: ml4.compile_sparse_mla_aot(ml4_g, rope=True, route="prefill", max_rows=512, live_rows=True)),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError(f"{{desc}} did not reject live_rows=True")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


def test_glm5_ml4_warm_cache_and_non_live_determinism(tmp_path: Path):
    """Verify cold vs warm disk-cache AOT exports produce byte-identical .h and .cubin files."""
    cache_dir = tmp_path / "b12x_cache"
    cache_dir.mkdir()
    out_cold = tmp_path / "cold"
    out_warm = tmp_path / "warm"
    out_cold.mkdir()
    out_warm.mkdir()

    def _run_export(out_dir: Path) -> subprocess.CompletedProcess:
        code = rf"""
import hashlib, json, struct
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import GLM53, exportable_compilation
from b12x.integration.cuteafd import glm_attention as attn
from b12x.integration.cuteafd import glm_ffn as ffn
from b12x.integration.cuteafd import mistral_large4 as ml4

describe_target("sm121")
out = Path({str(out_dir)!r})

def extract_cubins(blob: bytes) -> list[bytes]:
    magic, hdr = b"\x7fELF", b"\x7fELF\x02\x01"
    imgs, off = [], 0
    while (off := blob.find(magic, off)) != -1:
        start = off
        off += 4
        if len(blob) - start < 64:
            continue
        v = memoryview(blob)[start:]
        if bytes(v[:6]) != hdr or struct.unpack_from("<H", v, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", v, 32)
        phsz, phn, shsz, shn = struct.unpack_from("<HHHH", v, 54)
        end = max(64, phoff + phsz * phn, shoff + shsz * shn)
        for i in range(shn):
            e = shoff + i * shsz
            if struct.unpack_from("<I", v, e + 4)[0] != 8:
                p, s = struct.unpack_from("<QQ", v, e + 24)
                end = max(end, p + s)
        for i in range(phn):
            e = phoff + i * phsz
            p = struct.unpack_from("<Q", v, e + 8)[0]
            s = struct.unpack_from("<Q", v, e + 32)[0]
            end = max(end, p + s)
        imgs.append(bytes(v[:end]))
        off = start + end
    return imgs

progs = [
    ("glm_norm", lambda live: ffn.compile_glm_norm_aot(GLM53, live_rows=live)),
    ("glm_stage_query_rope", lambda live: attn.compile_glm_attention_stage_aot(GLM53, stage="query_rope", max_rows=64, live_rows=live)),
    ("glm_stage_index_post", lambda live: attn.compile_glm_attention_stage_aot(GLM53, stage="index_post", max_rows=64, live_rows=live)),
    ("ml4_query_scale_rope", lambda live: ml4.compile_query_scale_aot(ml4.ML4, rope=True, max_rows=64, live_rows=live)),
    ("ml4_layer_norm", lambda live: ml4.compile_layer_norm_aot(width=ml4.ML4.hidden, max_rows=64, live_rows=live)),
    ("ml4_rank_pack_rope", lambda live: ml4.compile_rank_pack_aot(ml4.ML4, rope=True, max_rows=64, live_rows=live)),
]

digests = {{}}
for name, fn in progs:
    for live in (False, True):
        # Populate / hit the warm disk+memory caches first (mirrors #299 warm-cache scenario).
        _ = fn(live)
        _ = fn(live)

with exportable_compilation():
    for name, fn in progs:
        for live in (False, True):
            tag = f"{{name}}_{{'live' if live else 'base'}}"
            p = fn(live)
            p.export_to_c(str(out), tag, tag)
            h_sha = hashlib.sha256((out / f"{{tag}}.h").read_bytes()).hexdigest()
            c_shas = [hashlib.sha256(c).hexdigest() for c in extract_cubins((out / f"{{tag}}.o").read_bytes())]
            assert c_shas
            digests[tag] = {{"h": h_sha, "cubins": c_shas}}
(out / "digests.json").write_text(json.dumps(digests, sort_keys=True))
print("OK")
"""
        return _run_cpu_py(
            code,
            tmp_path,
            extra_env={"B12X_CACHE_DIR": str(cache_dir), "B12X_COMPILE_DISK_CACHE": "1"},
        )

    res_cold = _run_export(out_cold)
    assert res_cold.returncode == 0, f"cold failed:\n{res_cold.stdout}\n{res_cold.stderr}"
    res_warm = _run_export(out_warm)
    assert res_warm.returncode == 0, f"warm failed:\n{res_warm.stdout}\n{res_warm.stderr}"
    assert (out_cold / "digests.json").read_text() == (out_warm / "digests.json").read_text()


# ===========================================================================
# SM12x GPU Verification Suite
# ===========================================================================


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _launch_with_null_live(prog, *tensors, scalars):
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr

    stream = current_cuda_stream()
    ptrs = []
    for op, t in zip(prog.operands, tensors):
        if t is None:
            addr = 0 if op.name == "live_rows_ptr" else 16
        else:
            addr = int(t.data_ptr())
        ptrs.append(make_ptr(op.cute_dtype, addr, cute.AddressSpace.gmem, assumed_align=op.align))
    vals = [s.value(v) for s, v in zip(prog.scalars, scalars)]
    prog.compiled(*ptrs, *vals, stream)


def _gpu_alloc_count() -> int:
    import torch

    stats = torch.cuda.memory_stats()
    return int(stats.get("allocation.all.allocated", 0))


def _cos_sin_table(max_pos: int, device) -> "torch.Tensor":
    import torch

    pos = torch.arange(max_pos + 1, dtype=torch.float32, device=device)
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    angles = pos[:, None] * inv[None, :]
    return torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()


def _make_fp8_weight(n: int, k: int, *, gen, device):
    import torch

    w_bf16 = (torch.randn((n, k), generator=gen) * 0.25).bfloat16().to(device)
    nb, kb = (n + 127) // 128, k // 128
    # Pack block-128 E4M3 weights + FP32 scales.
    w_pad = torch.zeros((nb * 128, k), dtype=torch.float32, device=device)
    w_pad[:n] = w_bf16.float()
    blocks = w_pad.view(nb, 128, kb, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4)
    scale = (amax / 448.0).contiguous()
    w_fp8 = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).view(nb * 128, k)[:n].contiguous()
    return w_bf16, w_fp8, scale


def _make_batched_fp8_weight(batch: int, n: int, k: int, *, gen, device):
    import torch

    w_bf16 = (torch.randn((batch, n, k), generator=gen) * 0.25).bfloat16().to(device)
    nb, kb = n // 64, k // 64
    blocks = w_bf16.float().view(batch, n, kb, 64)
    amax = blocks.abs().amax(dim=3).clamp_min(1e-4)
    scale = (amax / 448.0).contiguous()
    w_fp8 = (blocks / scale[..., None]).to(torch.float8_e4m3fn).view(batch, n, k).contiguous()
    return w_bf16, w_fp8, scale


def _assert_bits_equal(a, b, msg: str = ""):
    import torch

    if a.dtype == torch.bfloat16:
        assert torch.equal(a.view(torch.uint16), b.view(torch.uint16)), msg
    elif a.dtype == torch.float32:
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), msg
    elif a.dtype == torch.float8_e4m3fn:
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), msg
    else:
        assert torch.equal(a, b), msg


def _assert_finite_nonzero(t, msg: str = ""):
    import torch

    f = t.float()
    assert torch.isfinite(f).all(), f"non-finite values in {msg}"
    assert float(f.abs().max().item()) > 0.0, f"all-zero output in {msg}"


BUCKETS = (4, 8, 16, 32, 64)
LIVE_TARGETS = (0, 1, 3, 4, 7, 16, 31, 64)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("head_split", [False, True])
def test_glm_norm_live_rows_gpu_bitwise(head_split: bool):
    """GPU oracle: glm_norm (and ml4_norm) bitwise parity, in-place residual isolation, clamping, NULL."""
    import torch
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.glm_ffn import compile_glm_norm_aot

    dev = torch.device("cuda")
    h = GLM53.hidden
    gen = torch.Generator(device="cpu").manual_seed(34301 + int(head_split))
    prog_exact = compile_glm_norm_aot(GLM53, head_split=head_split, live_rows=False)
    prog_live = compile_glm_norm_aot(GLM53, head_split=head_split, live_rows=True)

    res_clean = (torch.randn((64, h), generator=gen) * 1.5).bfloat16().to(dev)
    d0_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    d1_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    weight = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    for deltas in (0, 1, 2):
        for bucket in BUCKETS:
            lives = [lv for lv in LIVE_TARGETS if lv <= bucket]
            for live in lives:
                res_in = res_clean[:bucket].clone()
                d0_in = d0_clean[:bucket].clone()
                d1_in = d1_clean[:bucket].clone()
                if live < bucket:
                    res_in[live:].fill_(float("nan"))
                    d0_in[live:].fill_(float("nan"))
                    d1_in[live:].fill_(float("nan"))
                res_tail_before = res_in[live:].view(torch.uint16).clone()
                out_live = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                d_live.fill_(live)
                prog_live.launch(res_in, d0_in, d1_in, weight, out_live, d_live, scalars=(bucket, deltas))
                torch.cuda.synchronize()

                if live > 0:
                    res_ref = res_clean[:live].clone()
                    out_ref = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    prog_exact.launch(res_ref, d0_clean[:live], d1_clean[:live], weight, out_ref, scalars=(live, deltas))
                    torch.cuda.synchronize()
                    _assert_bits_equal(out_live[:live], out_ref, f"norm out d={deltas} b={bucket} l={live}")
                    _assert_bits_equal(res_in[:live], res_ref, f"norm res d={deltas} b={bucket} l={live}")
                    _assert_finite_nonzero(out_live[:live], f"norm d={deltas} l={live}")
                if live < bucket:
                    assert torch.isnan(out_live[live:].float()).all()
                    assert torch.equal(res_in[live:].view(torch.uint16), res_tail_before)

        # Clamping (>bucket, negative) and NULL fallback at bucket=64.
        for mode, live_val, expected in (("gt", 99, 64), ("neg", 0xFFFFFFFF, 0), ("null", None, 64)):
            res_in = res_clean.clone()
            out_live = torch.full((64, h), float("nan"), dtype=torch.bfloat16, device=dev)
            if live_val is None:
                _launch_with_null_live(
                    prog_live, res_in, d0_clean, d1_clean, weight, out_live, None, scalars=(64, deltas)
                )
            else:
                d_live.fill_(live_val)
                prog_live.launch(res_in, d0_clean, d1_clean, weight, out_live, d_live, scalars=(64, deltas))
            torch.cuda.synchronize()
            if expected == 0:
                assert torch.isnan(out_live.float()).all(), f"norm {mode}"
            else:
                res_ref = res_clean.clone()
                out_ref = torch.empty_like(out_live)
                prog_exact.launch(res_ref, d0_clean, d1_clean, weight, out_ref, scalars=(64, deltas))
                torch.cuda.synchronize()
                _assert_bits_equal(out_live, out_ref, f"norm {mode}")
                _assert_bits_equal(res_in, res_ref, f"norm {mode} res")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("family", ["glm5", "ml4"])
def test_glm_router_scores_and_expert_input_quant_live_rows_gpu(family: str):
    """GPU oracle: router_scores (GLM5 E=256 + ML4 E=128) and expert_input_quant bitwise parity."""
    import torch
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.glm_ffn import (
        compile_glm_expert_input_quant_aot,
        compile_glm_router_scores_aot,
    )
    from b12x.integration.cuteafd.mistral_large4 import ML4

    dev = torch.device("cuda")
    g = GLM53 if family == "glm5" else ML4
    h, e = g.hidden, g.routed_experts
    gen = torch.Generator(device="cpu").manual_seed(34310 + e)

    prog_r_exact = compile_glm_router_scores_aot(g, live_rows=False)
    prog_r_live = compile_glm_router_scores_aot(g, live_rows=True)
    x_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    w_router = (torch.randn((e, h), generator=gen) * 0.25).bfloat16().to(dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    for bucket in BUCKETS:
        for live in [lv for lv in LIVE_TARGETS if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            out_live = torch.full((bucket, e), float("nan"), dtype=torch.float32, device=dev)
            d_live.fill_(live)
            prog_r_live.launch(x_in, w_router, out_live, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                out_ref = torch.empty((live, e), dtype=torch.float32, device=dev)
                prog_r_exact.launch(x_clean[:live], w_router, out_ref, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(out_live[:live], out_ref, f"router {family} b={bucket} l={live}")
                _assert_finite_nonzero(out_live[:live], f"router {family}")
            if live < bucket:
                assert torch.isnan(out_live[live:]).all()

    # NULL fallback & clamping on router_scores
    out_null = torch.full((64, e), float("nan"), dtype=torch.float32, device=dev)
    out_ref = torch.empty_like(out_null)
    _launch_with_null_live(prog_r_live, x_clean, w_router, out_null, None, scalars=(64,))
    prog_r_exact.launch(x_clean, w_router, out_ref, scalars=(64,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_null, out_ref, f"router {family} null")

    if family == "glm5":
        prog_q_exact = compile_glm_expert_input_quant_aot(g, live_rows=False)
        prog_q_live = compile_glm_expert_input_quant_aot(g, live_rows=True)
        row_bytes = h + h // 32
        dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)
        for bucket in BUCKETS:
            for live in [lv for lv in LIVE_TARGETS if lv <= bucket]:
                x_in = x_clean[:bucket].clone()
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                wire_live = torch.full((bucket, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
                scale_live = wire_live[:, h:]
                d_live.fill_(live)
                prog_q_live.launch(x_in, wire_live, scale_live, dummy_mma, d_live, scalars=(bucket, bucket))
                torch.cuda.synchronize()
                if live > 0:
                    wire_ref = torch.zeros((live, row_bytes), dtype=torch.uint8, device=dev)
                    prog_q_exact.launch(x_clean[:live], wire_ref, wire_ref[:, h:], dummy_mma, scalars=(live, live))
                    torch.cuda.synchronize()
                    assert torch.equal(wire_live[:live], wire_ref), f"quant b={bucket} l={live}"
                    assert int(wire_live[:live].sum().item()) > 0
                if live < bucket:
                    assert (wire_live[live:] == 0xA5).all(), f"quant tail b={bucket} l={live}"


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("variant", ["w8", "bf16", "fp8"])
def test_glm_ffn_live_rows_gpu_bitwise(variant: str):
    """GPU oracle: glm_ffn (W8 decode, BF16, dual FP8) bitwise parity across buckets + poisoned tail."""
    import torch
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.glm_ffn import compile_glm_ffn_aot

    dev = torch.device("cuda")
    h, inter = GLM53.hidden, 2048
    gen = torch.Generator(device="cpu").manual_seed(34320 + hash(variant) % 97)
    kwargs = {"fp8_only": "decode"} if variant == "w8" else ({"fp8": True} if variant == "fp8" else {})
    prog_exact = compile_glm_ffn_aot(GLM53, inter=inter, max_rows=64, live_rows=False, **kwargs)
    prog_live = compile_glm_ffn_aot(GLM53, inter=inter, max_rows=64, live_rows=True, **kwargs)

    x_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    w_gu_bf16, w_gu_fp8, w_gu_s = _make_fp8_weight(2 * inter, h, gen=gen, device=dev)
    w_dn_bf16, w_dn_fp8, w_dn_s = _make_fp8_weight(h, inter, gen=gen, device=dev)
    scratch = torch.empty((prog_live.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    scratch_ref = torch.empty_like(scratch)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def ops(x_t, out_t, sc_t):
        if variant == "w8":
            return (x_t, w_gu_fp8, w_gu_s, w_dn_fp8, w_dn_s, out_t, sc_t)
        if variant == "fp8":
            return (x_t, w_gu_bf16, w_gu_fp8, w_gu_s, w_dn_bf16, w_dn_fp8, w_dn_s, out_t, sc_t)
        return (x_t, w_gu_bf16, w_dn_bf16, out_t, sc_t)

    for bucket in BUCKETS:
        for live in [lv for lv in LIVE_TARGETS if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            out_live = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            prog_live.launch(*ops(x_in, out_live, scratch), d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                out_ref = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                prog_exact.launch(*ops(x_clean[:live], out_ref, scratch_ref), scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(out_live[:live], out_ref, f"ffn {variant} b={bucket} l={live}")
                _assert_finite_nonzero(out_live[:live], f"ffn {variant}")
            if live < bucket:
                assert torch.isnan(out_live[live:].float()).all(), f"ffn {variant} tail b={bucket} l={live}"

    # NULL fallback + negative clamping
    out_null = torch.full((64, h), float("nan"), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(out_null)
    _launch_with_null_live(prog_live, *ops(x_clean, out_null, scratch), None, scalars=(64,))
    prog_exact.launch(*ops(x_clean, out_ref, scratch_ref), scalars=(64,))
    torch.cuda.synchronize()
    _assert_bits_equal(out_null, out_ref, f"ffn {variant} null")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("kv_cache", ["fp8", "bf16", "i8", "i4"])
def test_glm_attention_stages_live_rows_gpu_bitwise_and_pad_contract(kv_cache: str):
    """GPU oracle: all 5 glm_attention_stage *_live kernels + AUDIT A8c pad contract."""
    import torch
    from dataclasses import replace
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot

    dev = torch.device("cuda")
    g = GLM53
    gen = torch.Generator(device="cpu").manual_seed(34330 + hash(kv_cache) % 97)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    cos_sin = _cos_sin_table(2048, dev)

    # 1. rank_pack (all 4 KV cache formats + AUDIT A8c scratch/live/skip/OOB slot contract)
    p_exact = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache=kv_cache, live_rows=False)
    p_live = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache=kv_cache, live_rows=True)
    record_bytes = p_live.geometry["record_bytes"]
    page_bytes = g.page_rows * record_bytes
    num_pages = 8
    qkv_clean = (torch.randn((64, g.qkv_a_width), generator=gen) * 0.5).bfloat16().to(dev)
    q_norm = (0.5 + torch.rand((g.q_lora_rank,), generator=gen)).bfloat16().to(dev)
    kv_norm = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
    pos_clean = torch.randint(0, 2000, (64,), generator=gen, dtype=torch.int64).to(dev)
    # Active rows exercise real pages (pages 1..4), scratch page (page 0), AND slot=-1 skip (row 2).
    slots_clean = torch.arange(64, dtype=torch.int64, device=dev) + 64  # page 1
    slots_clean[0] = 3  # scratch page 0
    if 64 > 2:
        slots_clean[2] = -1  # explicit skip on an active row

    for bucket in BUCKETS:
        for live in [lv for lv in LIVE_TARGETS if lv <= bucket]:
            qkv_in = qkv_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            slots_in = slots_clean[:bucket].clone()
            if live < bucket:
                qkv_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)  # OOB cos_sin!
                # Half tail points at REAL live page 5 (must stay untouched!), half at OOB slot 999_999_999!
                for r in range(live, bucket):
                    slots_in[r] = (5 * g.page_rows + (r % g.page_rows)) if (r % 2 == 0) else 999_999_999
            q_resid_live = torch.full((bucket, g.q_lora_rank), float("nan"), dtype=torch.bfloat16, device=dev)
            cache_live = torch.full((num_pages, page_bytes), 0xA5, dtype=torch.uint8, device=dev)
            d_live.fill_(live)
            p_live.launch(
                qkv_in, q_norm, kv_norm, pos_in, slots_in, cos_sin, q_resid_live, cache_live, d_live,
                scalars=(bucket,),
            )
            torch.cuda.synchronize()
            if live > 0:
                q_resid_ref = torch.full((live, g.q_lora_rank), float("nan"), dtype=torch.bfloat16, device=dev)
                cache_ref = torch.full((num_pages, page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                p_exact.launch(
                    qkv_clean[:live], q_norm, kv_norm, pos_clean[:live], slots_clean[:live], cos_sin,
                    q_resid_ref, cache_ref, scalars=(live,),
                )
                torch.cuda.synchronize()
                _assert_bits_equal(q_resid_live[:live], q_resid_ref, f"rank_pack {kv_cache} q_resid b={bucket} l={live}")
                assert torch.equal(cache_live, cache_ref), f"rank_pack {kv_cache} cache b={bucket} l={live}"
                _assert_finite_nonzero(q_resid_live[:live], f"rank_pack {kv_cache}")
            else:
                assert (cache_live == 0xA5).all()
            if live < bucket:
                assert torch.isnan(q_resid_live[live:].float()).all()
                assert (cache_live[5] == 0xA5).all(), "padded row corrupted live KV page!"

    if kv_cache != "fp8":
        return

    # 2. query_rope (standard + context-split pitch)
    g_tp2 = replace(g, heads=g.heads // 2)
    for tag, gg, qrow in (("std", g, None), ("ctx", g_tp2, g.heads * g.latent_dim)):
        qr_exact = compile_glm_attention_stage_aot(gg, stage="query_rope", max_rows=64, query_row=qrow, live_rows=False)
        qr_live = compile_glm_attention_stage_aot(gg, stage="query_rope", max_rows=64, query_row=qrow, live_rows=True)
        pitch = gg.heads * gg.latent_dim if qrow is None else qrow
        q_clean = (torch.randn((64, gg.heads, gg.qk_head_dim), generator=gen) * 0.5).bfloat16().to(dev)
        for bucket in BUCKETS:
            for live in [lv for lv in LIVE_TARGETS if lv <= bucket]:
                q_in = q_clean[:bucket].clone()
                pos_in = pos_clean[:bucket].clone()
                if live < bucket:
                    q_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(999_999_999)
                out_live = torch.full((bucket, pitch), float("nan"), dtype=torch.bfloat16, device=dev)
                d_live.fill_(live)
                qr_live.launch(q_in, pos_in, cos_sin, out_live, d_live, scalars=(bucket,))
                torch.cuda.synchronize()
                if live > 0:
                    out_ref = torch.full((live, pitch), float("nan"), dtype=torch.bfloat16, device=dev)
                    qr_exact.launch(q_clean[:live], pos_clean[:live], cos_sin, out_ref, scalars=(live,))
                    torch.cuda.synchronize()
                    _assert_bits_equal(out_live[:live], out_ref, f"query_rope {tag} b={bucket} l={live}")
                    # Verify non-NaN values written in the 512:576 rope slice
                    v = out_live[:live, : gg.heads * gg.latent_dim].view(live, gg.heads, gg.latent_dim)[:, :, 512:]
                    _assert_finite_nonzero(v, f"query_rope {tag}")
                if live < bucket:
                    assert torch.isnan(out_live[live:].float()).all()

    # 3. index_post (AUDIT A8c pad contract: live page + scratch page + skip + OOB tail)
    ip_exact = compile_glm_attention_stage_aot(g, stage="index_post", max_rows=64, live_rows=False)
    ip_live = compile_glm_attention_stage_aot(g, stage="index_post", max_rows=64, live_rows=True)
    iq_clean = (torch.randn((64, g.index_heads, 128), generator=gen) * 0.5).bfloat16().to(dev)
    kw_clean = (torch.randn((64, 128 + g.index_heads), generator=gen) * 0.5).bfloat16().to(dev)
    k_w = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    k_b = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    for bucket in BUCKETS:
        for live in [lv for lv in LIVE_TARGETS if lv <= bucket]:
            iq_in = iq_clean[:bucket].clone()
            kw_in = kw_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            slots_in = slots_clean[:bucket].clone()
            if live < bucket:
                iq_in[live:].fill_(float("nan"))
                kw_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
                for r in range(live, bucket):
                    slots_in[r] = (5 * g.page_rows + (r % g.page_rows)) if (r % 2 == 0) else 999_999_999
            qfp8_live = torch.full((bucket, g.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
            hw_live = torch.full((bucket, g.index_heads), float("nan"), dtype=torch.float32, device=dev)
            ic_live = torch.full((num_pages, g.index_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
            d_live.fill_(live)
            ip_live.launch(
                iq_in, kw_in, pos_in, slots_in, cos_sin, k_w, k_b, qfp8_live, hw_live, ic_live, d_live,
                scalars=(bucket,),
            )
            torch.cuda.synchronize()
            if live > 0:
                qfp8_ref = torch.full((live, g.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
                hw_ref = torch.full((live, g.index_heads), float("nan"), dtype=torch.float32, device=dev)
                ic_ref = torch.full((num_pages, g.index_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                ip_exact.launch(
                    iq_clean[:live], kw_clean[:live], pos_clean[:live], slots_clean[:live], cos_sin, k_w, k_b,
                    qfp8_ref, hw_ref, ic_ref, scalars=(live,),
                )
                torch.cuda.synchronize()
                assert torch.equal(qfp8_live[:live], qfp8_ref), f"index_post qfp8 b={bucket} l={live}"
                _assert_bits_equal(hw_live[:live], hw_ref, f"index_post hw b={bucket} l={live}")
                assert torch.equal(ic_live, ic_ref), f"index_post cache b={bucket} l={live}"
                _assert_finite_nonzero(hw_live[:live], "index_post hw")
            else:
                assert (ic_live == 0xA5).all()
            if live < bucket:
                assert (qfp8_live[live:] == 0xA5).all()
                assert torch.isnan(hw_live[live:]).all()
                assert (ic_live[5] == 0xA5).all(), "padded row corrupted live index page!"

    # 4. absorb & values (both W8 and BF16)
    for stage in ("absorb", "values"):
        for fp8_only in ("decode", None):
            st_exact = compile_glm_attention_stage_aot(g, stage=stage, max_rows=64, fp8_only=fp8_only, live_rows=False)
            st_live = compile_glm_attention_stage_aot(g, stage=stage, max_rows=64, fp8_only=fp8_only, live_rows=True)
            a_dim = g.qk_head_dim if stage == "absorb" else g.kv_lora_rank
            out_dim = g.latent_dim if stage == "absorb" else g.v_head_dim
            wn = 512 if stage == "absorb" else g.v_head_dim
            wk = g.qk_nope_dim if stage == "absorb" else 512
            a_clean = (torch.randn((64, g.heads, a_dim), generator=gen) * 0.5).bfloat16().to(dev)
            w_bf16, w_fp8, w_s = _make_batched_fp8_weight(g.heads, wn, wk, gen=gen, device=dev)
            for bucket in (8, 32, 64):
                for live in [lv for lv in (0, 1, 7, 16, 31, 64) if lv <= bucket]:
                    a_in = a_clean[:bucket].clone()
                    if live < bucket:
                        a_in[live:].fill_(float("nan"))
                    out_live = torch.full((bucket, g.heads, out_dim), float("nan"), dtype=torch.bfloat16, device=dev)
                    d_live.fill_(live)
                    if fp8_only is not None:
                        st_live.launch(a_in, w_fp8, w_s, out_live, d_live, scalars=(bucket,))
                    else:
                        st_live.launch(a_in, w_bf16, out_live, d_live, scalars=(bucket,))
                    torch.cuda.synchronize()
                    if live > 0:
                        out_ref = torch.full((live, g.heads, out_dim), float("nan"), dtype=torch.bfloat16, device=dev)
                        if fp8_only is not None:
                            st_exact.launch(a_clean[:live], w_fp8, w_s, out_ref, scalars=(live,))
                        else:
                            st_exact.launch(a_clean[:live], w_bf16, out_ref, scalars=(live,))
                        torch.cuda.synchronize()
                        _assert_bits_equal(out_live[:live], out_ref, f"{stage} {fp8_only} b={bucket} l={live}")
                        _assert_finite_nonzero(out_live[:live, :, :wn], f"{stage} {fp8_only}")
                    if live < bucket:
                        assert torch.isnan(out_live[live:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("variant", ["w8", "bf16", "fp8"])
def test_glm_fused_attention_producers_and_o_live_rows_gpu(variant: str):
    """GPU oracle: fused glm_producer, glm_index_producer, and glm_o *_live across buckets + pad contract."""
    import torch
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.glm_attention import (
        compile_glm_index_producer_aot,
        compile_glm_o_aot,
        compile_glm_producer_aot,
    )

    dev = torch.device("cuda")
    g = GLM53
    gen = torch.Generator(device="cpu").manual_seed(34340 + hash(variant) % 97)
    kwargs = {"fp8_only": "decode"} if variant == "w8" else ({"fp8": True} if variant == "fp8" else {})
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    cos_sin = _cos_sin_table(2048, dev)
    num_pages = 8

    x_clean = (torch.randn((64, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.randint(0, 2000, (64,), generator=gen, dtype=torch.int64).to(dev)
    slots_clean = torch.arange(64, dtype=torch.int64, device=dev) + 64
    slots_clean[0] = 5  # scratch page 0
    slots_clean[2] = -1  # active skip

    # 1. glm_producer
    p_ex = compile_glm_producer_aot(g, max_rows=64, live_rows=False, **kwargs)
    p_lv = compile_glm_producer_aot(g, max_rows=64, live_rows=True, **kwargs)
    w_qkv_b, w_qkv_f, w_qkv_s = _make_fp8_weight(g.qkv_a_width, g.hidden, gen=gen, device=dev)
    q_an = (0.5 + torch.rand((g.q_lora_rank,), generator=gen)).bfloat16().to(dev)
    kv_an = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
    w_qb_b, w_qb_f, w_qb_s = _make_fp8_weight(g.heads * g.qk_head_dim, g.q_lora_rank, gen=gen, device=dev)
    w_uk_b, w_uk_f, w_uk_s = _make_batched_fp8_weight(g.heads, 512, g.qk_nope_dim, gen=gen, device=dev)
    sc = torch.empty((p_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    sc_r = torch.empty_like(sc)

    def prod_ops(x_t, p_t, s_t, kv_c, q_o, qr_o, sc_t):
        if variant == "w8":
            return (x_t, p_t, s_t, cos_sin, w_qkv_f, w_qkv_s, q_an, kv_an, w_qb_f, w_qb_s, w_uk_f, w_uk_s, kv_c, q_o, qr_o, sc_t)
        if variant == "fp8":
            return (x_t, p_t, s_t, cos_sin, w_qkv_b, w_qkv_f, w_qkv_s, q_an, kv_an, w_qb_b, w_qb_f, w_qb_s, w_uk_b, kv_c, q_o, qr_o, sc_t)
        return (x_t, p_t, s_t, cos_sin, w_qkv_b, q_an, kv_an, w_qb_b, w_uk_b, kv_c, q_o, qr_o, sc_t)

    for bucket in (4, 16, 64):
        for live in [lv for lv in (0, 1, 3, 7, 16, 31, 64) if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            slots_in = slots_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
                for r in range(live, bucket):
                    slots_in[r] = (5 * g.page_rows + (r % g.page_rows)) if (r % 2 == 0) else 999_999_999
            kv_lv = torch.full((num_pages, g.kv_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
            q_lv = torch.full((bucket, g.heads, g.latent_dim), float("nan"), dtype=torch.bfloat16, device=dev)
            qr_lv = torch.full((bucket, g.q_lora_rank), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            p_lv.launch(*prod_ops(x_in, pos_in, slots_in, kv_lv, q_lv, qr_lv, sc), d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                kv_rf = torch.full((num_pages, g.kv_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                q_rf = torch.full((live, g.heads, g.latent_dim), float("nan"), dtype=torch.bfloat16, device=dev)
                qr_rf = torch.full((live, g.q_lora_rank), float("nan"), dtype=torch.bfloat16, device=dev)
                p_ex.launch(*prod_ops(x_clean[:live], pos_clean[:live], slots_clean[:live], kv_rf, q_rf, qr_rf, sc_r), scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(q_lv[:live], q_rf, f"producer {variant} q b={bucket} l={live}")
                _assert_bits_equal(qr_lv[:live], qr_rf, f"producer {variant} qr b={bucket} l={live}")
                assert torch.equal(kv_lv, kv_rf), f"producer {variant} kv b={bucket} l={live}"
                _assert_finite_nonzero(q_lv[:live], f"producer {variant} q")
            if live < bucket:
                assert torch.isnan(q_lv[live:].float()).all()
                assert torch.isnan(qr_lv[live:].float()).all()
                assert (kv_lv[5] == 0xA5).all()

    # 2. glm_index_producer
    ip_ex = compile_glm_index_producer_aot(g, max_rows=64, live_rows=False, **kwargs)
    ip_lv = compile_glm_index_producer_aot(g, max_rows=64, live_rows=True, **kwargs)
    qr_clean = (torch.randn((64, g.q_lora_rank), generator=gen) * 0.5).bfloat16().to(dev)
    w_iq_b, w_iq_f, w_iq_s = _make_fp8_weight(g.index_heads * 128, g.q_lora_rank, gen=gen, device=dev)
    w_ik = (torch.randn((128 + g.index_heads, g.hidden), generator=gen) * 0.25).bfloat16().to(dev)
    kn_w = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    kn_b = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    isc = torch.empty((ip_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    isc_r = torch.empty_like(isc)

    def iprod_ops(x_t, qr_t, p_t, s_t, ic_t, qf_t, hw_t, sc_t):
        if variant == "w8":
            return (x_t, qr_t, p_t, s_t, cos_sin, w_iq_f, w_iq_s, w_ik, kn_w, kn_b, ic_t, qf_t, hw_t, sc_t)
        if variant == "fp8":
            return (x_t, qr_t, p_t, s_t, cos_sin, w_iq_b, w_iq_f, w_iq_s, w_ik, kn_w, kn_b, ic_t, qf_t, hw_t, sc_t)
        return (x_t, qr_t, p_t, s_t, cos_sin, w_iq_b, w_ik, kn_w, kn_b, ic_t, qf_t, hw_t, sc_t)

    for bucket in (8, 64):
        for live in [lv for lv in (0, 1, 7, 31, 64) if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            qr_in = qr_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            slots_in = slots_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
                qr_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
                for r in range(live, bucket):
                    slots_in[r] = (5 * g.page_rows + (r % g.page_rows)) if (r % 2 == 0) else 999_999_999
            ic_lv = torch.full((num_pages, g.index_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
            qf_lv = torch.full((bucket, g.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
            hw_lv = torch.full((bucket, g.index_heads), float("nan"), dtype=torch.float32, device=dev)
            d_live.fill_(live)
            ip_lv.launch(*iprod_ops(x_in, qr_in, pos_in, slots_in, ic_lv, qf_lv, hw_lv, isc), d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                ic_rf = torch.full((num_pages, g.index_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                qf_rf = torch.full((live, g.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
                hw_rf = torch.full((live, g.index_heads), float("nan"), dtype=torch.float32, device=dev)
                ip_ex.launch(
                    *iprod_ops(x_clean[:live], qr_clean[:live], pos_clean[:live], slots_clean[:live], ic_rf, qf_rf, hw_rf, isc_r),
                    scalars=(live,),
                )
                torch.cuda.synchronize()
                assert torch.equal(qf_lv[:live], qf_rf)
                _assert_bits_equal(hw_lv[:live], hw_rf, f"index_producer {variant} hw")
                assert torch.equal(ic_lv, ic_rf)
                _assert_finite_nonzero(hw_lv[:live], f"index_producer {variant}")
            if live < bucket:
                assert (qf_lv[live:] == 0xA5).all()
                assert torch.isnan(hw_lv[live:]).all()
                assert (ic_lv[5] == 0xA5).all()

    # 3. glm_o
    o_ex = compile_glm_o_aot(g, max_rows=64, live_rows=False, **kwargs)
    o_lv = compile_glm_o_aot(g, max_rows=64, live_rows=True, **kwargs)
    attn_clean = (torch.randn((64, g.heads, 512), generator=gen) * 0.5).bfloat16().to(dev)
    w_uv_b, w_uv_f, w_uv_s = _make_batched_fp8_weight(g.heads, g.v_head_dim, 512, gen=gen, device=dev)
    w_o_b, w_o_f, w_o_s = _make_fp8_weight(g.hidden, g.heads * g.v_head_dim, gen=gen, device=dev)
    osc = torch.empty((o_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    osc_r = torch.empty_like(osc)

    def o_ops(a_t, out_t, sc_t):
        if variant == "w8":
            return (a_t, w_uv_f, w_uv_s, w_o_f, w_o_s, out_t, sc_t)
        if variant == "fp8":
            return (a_t, w_uv_b, w_o_b, w_o_f, w_o_s, out_t, sc_t)
        return (a_t, w_uv_b, w_o_b, out_t, sc_t)

    for bucket in (4, 16, 64):
        for live in [lv for lv in (0, 1, 3, 16, 31, 64) if lv <= bucket]:
            a_in = attn_clean[:bucket].clone()
            if live < bucket:
                a_in[live:].fill_(float("nan"))
            out_lv = torch.full((bucket, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            o_lv.launch(*o_ops(a_in, out_lv, osc), d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                out_rf = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=dev)
                o_ex.launch(*o_ops(attn_clean[:live], out_rf, osc_r), scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(out_lv[:live], out_rf, f"glm_o {variant} b={bucket} l={live}")
                _assert_finite_nonzero(out_lv[:live], f"glm_o {variant}")
            if live < bucket:
                assert torch.isnan(out_lv[live:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ml4_all_decode_kernels_live_rows_gpu_bitwise():
    """GPU oracle: every ML4-specific *_live decode kernel (query_scale, layer_norm, index_post, rank_pack, kv_b, index_q, draft)."""
    import torch
    from dataclasses import replace
    from b12x.integration.cuteafd import mistral_large4 as ml4

    dev = torch.device("cuda")
    g = ml4.ML4
    g_tp2 = replace(g, heads=g.heads // 2)
    gen = torch.Generator(device="cpu").manual_seed(34350)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    cos_sin = _cos_sin_table(4096, dev)
    pos_clean = torch.tensor([0, 1, 7, 511, 1024, 4095], dtype=torch.int64, device=dev).repeat(12)[:64]
    slots_clean = torch.arange(64, dtype=torch.int64, device=dev) + 64
    slots_clean[0] = 2  # scratch page 0
    slots_clean[2] = -1  # active skip
    num_pages = 8

    # 1. ml4_query_scale (RoPE, NoPE, index_query_scale, context-split)
    qs_cases = [
        ("rope", g, True, g.heads, g.qk_head_dim, None),
        ("nope", g, False, g.heads, g.qk_head_dim, None),
        ("idx", g, False, g.index_heads, g.index_head_dim, None),
        ("ctx", g_tp2, True, g_tp2.heads, g.qk_head_dim, g.heads * (g.kv_lora_rank + g.qk_rope_dim)),
    ]
    for tag, gg, rope, heads, hdim, qrow in qs_cases:
        p_ex = ml4.compile_query_scale_aot(gg, rope=rope, max_rows=64, heads=heads, head_dim=hdim, query_row=qrow, live_rows=False)
        p_lv = ml4.compile_query_scale_aot(gg, rope=rope, max_rows=64, heads=heads, head_dim=hdim, query_row=qrow, live_rows=True)
        q_clean = (torch.randn((64, heads, hdim), generator=gen) * 1.5).bfloat16().to(dev)
        s_t = (torch.rand((heads,), generator=gen) * 0.3).bfloat16().to(dev)
        b_t = (0.8 + torch.rand((heads,), generator=gen) * 0.4).bfloat16().to(dev)
        latent = gg.kv_lora_rank + gg.qk_rope_dim
        pitch = heads * latent if qrow is None else qrow
        for bucket in (4, 16, 64):
            for live in [lv for lv in (0, 1, 3, 7, 16, 31, 64) if lv <= bucket]:
                q_in = q_clean[:bucket].clone()
                pos_in = pos_clean[:bucket].clone()
                if live < bucket:
                    q_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(999_999_999)
                q_tail_before = q_in[live:].view(torch.uint16).clone()
                qry_lv = torch.full((bucket, pitch), float("nan"), dtype=torch.bfloat16, device=dev) if rope else torch.empty(16, dtype=torch.bfloat16, device=dev)
                d_live.fill_(live)
                p_lv.launch(q_in, pos_in, cos_sin, s_t, b_t, qry_lv, d_live, scalars=(bucket,))
                torch.cuda.synchronize()
                if live > 0:
                    q_rf = q_clean[:live].clone()
                    qry_rf = torch.full((live, pitch), float("nan"), dtype=torch.bfloat16, device=dev) if rope else torch.empty(16, dtype=torch.bfloat16, device=dev)
                    p_ex.launch(q_rf, pos_clean[:live], cos_sin, s_t, b_t, qry_rf, scalars=(live,))
                    torch.cuda.synchronize()
                    _assert_bits_equal(q_in[:live], q_rf, f"ml4_qs {tag} q b={bucket} l={live}")
                    _assert_finite_nonzero(q_in[:live], f"ml4_qs {tag}")
                    if rope:
                        _assert_bits_equal(qry_lv[:live], qry_rf, f"ml4_qs {tag} qry b={bucket} l={live}")
                if live < bucket:
                    assert torch.equal(q_in[live:].view(torch.uint16), q_tail_before)
                    if rope:
                        assert torch.isnan(qry_lv[live:].float()).all()

    # 2. ml4_layer_norm
    ln_ex = ml4.compile_layer_norm_aot(width=g.hidden, max_rows=64, eps=g.index_norm_eps, live_rows=False)
    ln_lv = ml4.compile_layer_norm_aot(width=g.hidden, max_rows=64, eps=g.index_norm_eps, live_rows=True)
    x_clean = (torch.randn((64, g.hidden), generator=gen) * 1.5).bfloat16().to(dev)
    ln_w = (0.5 + torch.rand((g.hidden,), generator=gen)).bfloat16().to(dev)
    ln_b = (torch.randn((g.hidden,), generator=gen) * 0.2).bfloat16().to(dev)
    for bucket in BUCKETS:
        for live in [lv for lv in LIVE_TARGETS if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            out_lv = torch.full((bucket, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            ln_lv.launch(x_in, ln_w, ln_b, out_lv, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                out_rf = torch.empty((live, g.hidden), dtype=torch.bfloat16, device=dev)
                ln_ex.launch(x_clean[:live], ln_w, ln_b, out_rf, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(out_lv[:live], out_rf, f"ml4_ln b={bucket} l={live}")
                _assert_finite_nonzero(out_lv[:live], "ml4_ln")
            if live < bucket:
                assert torch.isnan(out_lv[live:].float()).all()

    # 3. ml4_index_post (RoPE & NoPE + pad contract)
    iq_clean = (torch.randn((64, g.index_heads, 128), generator=gen) * 0.5).bfloat16().to(dev)
    kw_clean = (torch.randn((64, 128 + g.index_heads), generator=gen) * 0.5).bfloat16().to(dev)
    kw_w = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    kw_b = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    for rope in (True, False):
        ip_ex = ml4.compile_index_post_aot(g, rope=rope, max_rows=64, live_rows=False)
        ip_lv = ml4.compile_index_post_aot(g, rope=rope, max_rows=64, live_rows=True)
        for bucket in (8, 64):
            for live in [lv for lv in (0, 1, 7, 31, 64) if lv <= bucket]:
                iq_in = iq_clean[:bucket].clone()
                kw_in = kw_clean[:bucket].clone()
                pos_in = pos_clean[:bucket].clone()
                slots_in = slots_clean[:bucket].clone()
                if live < bucket:
                    iq_in[live:].fill_(float("nan"))
                    kw_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(999_999_999)
                    for r in range(live, bucket):
                        slots_in[r] = (5 * g.page_rows + (r % g.page_rows)) if (r % 2 == 0) else 999_999_999
                qf_lv = torch.full((bucket, g.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
                hw_lv = torch.full((bucket, g.index_heads), float("nan"), dtype=torch.float32, device=dev)
                ic_lv = torch.full((num_pages, g.page_rows * 132), 0xA5, dtype=torch.uint8, device=dev)
                d_live.fill_(live)
                ip_lv.launch(iq_in, kw_in, pos_in, slots_in, cos_sin, kw_w, kw_b, qf_lv, hw_lv, ic_lv, d_live, scalars=(bucket,))
                torch.cuda.synchronize()
                if live > 0:
                    qf_rf = torch.full((live, g.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
                    hw_rf = torch.full((live, g.index_heads), float("nan"), dtype=torch.float32, device=dev)
                    ic_rf = torch.full((num_pages, g.page_rows * 132), 0xA5, dtype=torch.uint8, device=dev)
                    ip_ex.launch(iq_clean[:live], kw_clean[:live], pos_clean[:live], slots_clean[:live], cos_sin, kw_w, kw_b, qf_rf, hw_rf, ic_rf, scalars=(live,))
                    torch.cuda.synchronize()
                    assert torch.equal(qf_lv[:live], qf_rf)
                    _assert_bits_equal(hw_lv[:live], hw_rf, f"ml4_ip rope={rope}")
                    assert torch.equal(ic_lv, ic_rf)
                if live < bucket:
                    assert (qf_lv[live:] == 0xA5).all()
                    assert torch.isnan(hw_lv[live:]).all()
                    assert (ic_lv[5] == 0xA5).all()

    # 4. ml4_rank_pack (RoPE fp8, NoPE fp8, RoPE i4 + pad contract)
    kv_an = (0.5 + torch.rand((g.kv_lora_rank,), generator=gen)).bfloat16().to(dev)
    for rope, kv_cache in ((True, "fp8"), (False, "fp8"), (True, "i4")):
        rp_ex = ml4.compile_rank_pack_aot(g, rope=rope, max_rows=64, kv_cache=kv_cache, live_rows=False)
        rp_lv = ml4.compile_rank_pack_aot(g, rope=rope, max_rows=64, kv_cache=kv_cache, live_rows=True)
        width = g.kv_lora_rank + (g.qk_rope_dim if rope else 0)
        page_bytes = g.page_rows * rp_lv.geometry["record_bytes"]
        kv_clean = (torch.randn((64, width), generator=gen) * 0.5).bfloat16().to(dev)
        for bucket in (8, 64):
            for live in [lv for lv in (0, 1, 7, 31, 64) if lv <= bucket]:
                kv_in = kv_clean[:bucket].clone()
                pos_in = pos_clean[:bucket].clone()
                slots_in = slots_clean[:bucket].clone()
                if live < bucket:
                    kv_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(999_999_999)
                    for r in range(live, bucket):
                        slots_in[r] = (5 * g.page_rows + (r % g.page_rows)) if (r % 2 == 0) else 999_999_999
                c_lv = torch.full((num_pages, page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                d_live.fill_(live)
                rp_lv.launch(kv_in, kv_an, pos_in, slots_in, cos_sin, c_lv, d_live, scalars=(bucket,))
                torch.cuda.synchronize()
                if live > 0:
                    c_rf = torch.full((num_pages, page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                    rp_ex.launch(kv_clean[:live], kv_an, pos_clean[:live], slots_clean[:live], cos_sin, c_rf, scalars=(live,))
                    torch.cuda.synchronize()
                    assert torch.equal(c_lv, c_rf), f"ml4_rp rope={rope} {kv_cache}"
                else:
                    assert (c_lv == 0xA5).all()
                assert (c_lv[5] == 0xA5).all()

    # 5. ml4_kv_b (absorb RoPE/NoPE/ctx + values)
    for tag, gg, stage, rope, qrow in (
        ("absorb_rope", g, "absorb", True, None),
        ("absorb_nope", g, "absorb", False, None),
        ("absorb_ctx", g_tp2, "absorb", True, g.heads * (g.kv_lora_rank + g.qk_rope_dim)),
        ("values", g, "values", True, None),
    ):
        kb_ex = ml4.compile_kv_b_aot(gg, stage=stage, rope=rope, max_rows=64, query_row=qrow, live_rows=False)
        kb_lv = ml4.compile_kv_b_aot(gg, stage=stage, rope=rope, max_rows=64, query_row=qrow, live_rows=True)
        if stage == "absorb":
            nope = gg.nope_dim(rope)
            latent = gg.kv_lora_rank + (gg.qk_rope_dim if rope else 0)
            a_clean = (torch.randn((64, gg.heads, gg.qk_head_dim), generator=gen) * 0.5).bfloat16().to(dev)
            w_t = (torch.randn((gg.heads, gg.kv_lora_rank, nope), generator=gen) * 0.25).bfloat16().to(dev)
            pitch = gg.heads * latent if qrow is None else qrow
            out_shape = (64, pitch)
        else:
            a_clean = (torch.randn((64, gg.heads, gg.kv_lora_rank), generator=gen) * 0.5).bfloat16().to(dev)
            w_t = (torch.randn((gg.heads, gg.v_head_dim, gg.kv_lora_rank), generator=gen) * 0.25).bfloat16().to(dev)
            out_shape = (64, gg.heads * gg.v_head_dim)
        for bucket in (8, 64):
            for live in [lv for lv in (0, 1, 7, 31, 64) if lv <= bucket]:
                a_in = a_clean[:bucket].clone()
                if live < bucket:
                    a_in[live:].fill_(float("nan"))
                o_lv = torch.full((bucket, out_shape[1]), float("nan"), dtype=torch.bfloat16, device=dev)
                d_live.fill_(live)
                kb_lv.launch(a_in, w_t, o_lv, d_live, scalars=(bucket,))
                torch.cuda.synchronize()
                if live > 0:
                    o_rf = torch.full((live, out_shape[1]), float("nan"), dtype=torch.bfloat16, device=dev)
                    kb_ex.launch(a_clean[:live], w_t, o_rf, scalars=(live,))
                    torch.cuda.synchronize()
                    _assert_bits_equal(o_lv[:live], o_rf, f"ml4_kvb {tag} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(o_lv[live:].float()).all()

    # 6. ml4_index_q (FP8 decode)
    iqp_ex = ml4.compile_index_q_fp8_aot(g, mode="decode", max_rows=64, live_rows=False)
    iqp_lv = ml4.compile_index_q_fp8_aot(g, mode="decode", max_rows=64, live_rows=True)
    n_iq = g.index_heads * g.index_head_dim
    _, w_iq_f, w_iq_s = _make_fp8_weight(n_iq, g.hidden, gen=gen, device=dev)
    sc = torch.empty((max(256, iqp_lv.scratch_bytes(64)["scratch"]),), dtype=torch.uint8, device=dev)
    for bucket in (4, 16, 64):
        for live in [lv for lv in (0, 1, 3, 16, 31, 64) if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            o_lv = torch.full((bucket, n_iq), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            iqp_lv.launch(x_in, w_iq_f, w_iq_s, o_lv, sc, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                o_rf = torch.empty((live, n_iq), dtype=torch.bfloat16, device=dev)
                iqp_ex.launch(x_clean[:live], w_iq_f, w_iq_s, o_rf, sc, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(o_lv[:live], o_rf, f"ml4_index_q b={bucket} l={live}")
                _assert_finite_nonzero(o_lv[:live], "ml4_index_q")
            if live < bucket:
                assert torch.isnan(o_lv[live:].float()).all()

    # 7. ml4_draft_producer & ml4_draft_output
    dg = ml4.ML4_DRAFT
    dp_ex = ml4.compile_draft_producer_aot(dg, max_rows=64, live_rows=False)
    dp_lv = ml4.compile_draft_producer_aot(dg, max_rows=64, live_rows=True)
    unit_s = torch.zeros((dg.heads,), dtype=torch.bfloat16, device=dev)
    unit_b = torch.ones((dg.heads,), dtype=torch.bfloat16, device=dev)
    w_q = (torch.randn((dg.heads * 128, dg.hidden), generator=gen) * 0.25).bfloat16().to(dev)
    w_kva = (torch.randn((576, dg.hidden), generator=gen) * 0.25).bfloat16().to(dev)
    w_uk = (torch.randn((dg.heads, 512, 64), generator=gen) * 0.25).bfloat16().to(dev)
    dsc = torch.empty((dp_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    dsc_r = torch.empty_like(dsc)
    for bucket in (8, 64):
        for live in [lv for lv in (0, 1, 7, 31, 64) if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            pos_in = pos_clean[:bucket].clone()
            slots_in = slots_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
                for r in range(live, bucket):
                    slots_in[r] = (5 * dg.page_rows + (r % dg.page_rows)) if (r % 2 == 0) else 999_999_999
            kv_lv = torch.full((num_pages, dg.page_rows * dg.record_bytes), 0xA5, dtype=torch.uint8, device=dev)
            q_lv = torch.full((bucket, dg.heads, 576), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            dp_lv.launch(x_in, slots_in, pos_in, cos_sin, unit_s, unit_b, w_q, w_kva, kv_an, w_uk, kv_lv, q_lv, dsc, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                kv_rf = torch.full((num_pages, dg.page_rows * dg.record_bytes), 0xA5, dtype=torch.uint8, device=dev)
                q_rf = torch.full((live, dg.heads, 576), float("nan"), dtype=torch.bfloat16, device=dev)
                dp_ex.launch(x_clean[:live], slots_clean[:live], pos_clean[:live], cos_sin, unit_s, unit_b, w_q, w_kva, kv_an, w_uk, kv_rf, q_rf, dsc_r, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(q_lv[:live], q_rf, f"ml4_draft_producer q b={bucket} l={live}")
                assert torch.equal(kv_lv, kv_rf)
                _assert_finite_nonzero(q_lv[:live], "ml4_draft_producer")
            if live < bucket:
                assert torch.isnan(q_lv[live:].float()).all()
                assert (kv_lv[5] == 0xA5).all()

    do_ex = ml4.compile_draft_output_aot(dg, max_rows=64, live_rows=False)
    do_lv = ml4.compile_draft_output_aot(dg, max_rows=64, live_rows=True)
    da_clean = (torch.randn((64, dg.heads, 512), generator=gen) * 0.5).bfloat16().to(dev)
    w_duv = (torch.randn((dg.heads, 128, 512), generator=gen) * 0.25).bfloat16().to(dev)
    w_do = (torch.randn((dg.hidden, dg.heads * 128), generator=gen) * 0.25).bfloat16().to(dev)
    dosc = torch.empty((do_lv.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    dosc_r = torch.empty_like(dosc)
    for bucket in (8, 64):
        for live in [lv for lv in (0, 1, 7, 31, 64) if lv <= bucket]:
            a_in = da_clean[:bucket].clone()
            if live < bucket:
                a_in[live:].fill_(float("nan"))
            o_lv = torch.full((bucket, dg.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            do_lv.launch(a_in, w_duv, w_do, o_lv, dosc, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                o_rf = torch.empty((live, dg.hidden), dtype=torch.bfloat16, device=dev)
                do_ex.launch(da_clean[:live], w_duv, w_do, o_rf, dosc_r, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(o_lv[:live], o_rf, f"ml4_draft_output b={bucket} l={live}")
                _assert_finite_nonzero(o_lv[:live], "ml4_draft_output")
            if live < bucket:
                assert torch.isnan(o_lv[live:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_glm5_ml4_live_rows_gpu_big_pid_64bit_addressing():
    """Verify 64-bit Int64 pool-scaled page addressing past 2^31 bytes on rank_pack and index_post *_live."""
    import torch
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
    from b12x.integration.cuteafd import mistral_large4 as ml4

    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 3 * 1024**3:
        pytest.skip(f"Need >=3 GiB free GPU memory for >2 GiB big-pid test, have {free_bytes}")

    dev = torch.device("cuda")
    g = GLM53
    gen = torch.Generator(device="cpu").manual_seed(34360)
    cos_sin = _cos_sin_table(256, dev)
    d_live = torch.tensor([5], dtype=torch.uint32, device=dev)
    bucket, live = 16, 5

    # 1. GLM rank_pack past 2^31 bytes
    rp_ex = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, live_rows=False)
    rp_lv = compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, live_rows=True)
    page_bytes = g.kv_page_bytes
    high_page = (2**31) // page_bytes + 4
    pool_pages = high_page + 4
    pool = torch.empty((pool_pages, page_bytes), dtype=torch.uint8, device=dev)
    pool[high_page : high_page + 4].fill_(0xA5)

    qkv = (torch.randn((bucket, g.qkv_a_width), generator=gen) * 0.5).bfloat16().to(dev)
    q_norm = (0.5 + torch.rand((g.q_lora_rank,), generator=gen)).bfloat16().to(dev)
    kv_norm = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
    pos = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots = torch.tensor([high_page * g.page_rows + r for r in range(bucket)], dtype=torch.int64, device=dev)
    qkv[live:].fill_(float("nan"))
    pos[live:].fill_(999_999_999)
    slots[live:] = (high_page + 2) * g.page_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
    q_resid = torch.full((bucket, g.q_lora_rank), float("nan"), dtype=torch.bfloat16, device=dev)
    rp_lv.launch(qkv, q_norm, kv_norm, pos, slots, cos_sin, q_resid, pool, d_live, scalars=(bucket,))
    torch.cuda.synchronize()

    # Exact oracle on a tiny 2-page buffer at page 0 -> compare bytes directly against pool[high_page]!
    small_cache = torch.full((2, page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    small_slots = torch.arange(live, dtype=torch.int64, device=dev)
    q_resid_ref = torch.empty((live, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
    rp_ex.launch(qkv[:live], q_norm, kv_norm, pos[:live], small_slots, cos_sin, q_resid_ref, small_cache, scalars=(live,))
    torch.cuda.synchronize()
    _assert_bits_equal(q_resid[:live], q_resid_ref, "big-pid rank_pack q_resid")
    assert torch.equal(pool[high_page], small_cache[0]), "big-pid rank_pack page bytes mismatch"
    assert (pool[high_page + 2] == 0xA5).all(), "big-pid rank_pack padded row touched high sentinel page"
    del pool
    torch.cuda.empty_cache()

    # 2. GLM / ML4 index_post past 2^31 bytes
    ip_ex = ml4.compile_index_post_aot(ml4.ML4, rope=True, max_rows=64, live_rows=False)
    ip_lv = ml4.compile_index_post_aot(ml4.ML4, rope=True, max_rows=64, live_rows=True)
    ip_pb = ml4.ML4.page_rows * 132
    ip_high = (2**31) // ip_pb + 4
    ip_pool = torch.empty((ip_high + 4, ip_pb), dtype=torch.uint8, device=dev)
    ip_pool[ip_high : ip_high + 4].fill_(0xA5)
    iq = (torch.randn((bucket, ml4.ML4.index_heads, 128), generator=gen) * 0.5).bfloat16().to(dev)
    kw = (torch.randn((bucket, 128 + ml4.ML4.index_heads), generator=gen) * 0.5).bfloat16().to(dev)
    kw_w = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    kw_b = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    ip_slots = torch.tensor([ip_high * ml4.ML4.page_rows + r for r in range(bucket)], dtype=torch.int64, device=dev)
    iq[live:].fill_(float("nan"))
    kw[live:].fill_(float("nan"))
    ip_slots[live:] = (ip_high + 2) * ml4.ML4.page_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
    qf = torch.full((bucket, ml4.ML4.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
    hw = torch.full((bucket, ml4.ML4.index_heads), float("nan"), dtype=torch.float32, device=dev)
    ip_lv.launch(iq, kw, pos, ip_slots, cos_sin, kw_w, kw_b, qf, hw, ip_pool, d_live, scalars=(bucket,))
    torch.cuda.synchronize()

    small_ic = torch.full((2, ip_pb), 0xA5, dtype=torch.uint8, device=dev)
    qf_rf = torch.full((live, ml4.ML4.index_heads, 128), 0xA5, dtype=torch.uint8, device=dev)
    hw_rf = torch.full((live, ml4.ML4.index_heads), float("nan"), dtype=torch.float32, device=dev)
    ip_ex.launch(iq[:live], kw[:live], pos[:live], small_slots, cos_sin, kw_w, kw_b, qf_rf, hw_rf, small_ic, scalars=(live,))
    torch.cuda.synchronize()
    assert torch.equal(qf[:live], qf_rf)
    _assert_bits_equal(hw[:live], hw_rf, "big-pid index_post hw")
    assert torch.equal(ip_pool[ip_high], small_ic[0]), "big-pid index_post page bytes mismatch"
    assert (ip_pool[ip_high + 2] == 0xA5).all(), "big-pid index_post padded row touched high sentinel page"
    del ip_pool
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_glm5_ml4_live_rows_gpu_frozen_cuda_graph_replay():
    """Capture ONE CUDA graph at bucket=64 for GLM5 + ML4 live kernels and replay across live counts with 0 allocs."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd import glm_attention as attn
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import mistral_large4 as ml4

    dev = torch.device("cuda")
    g = GLM53
    mg = ml4.ML4
    bucket = 64
    gen = torch.Generator(device="cpu").manual_seed(34370)
    cos_sin = _cos_sin_table(2048, dev)
    d_live = torch.tensor([16], dtype=torch.uint32, device=dev)

    # Precompile all exact & live programs before graph capture.
    norm_ex = ffn.compile_glm_norm_aot(g, live_rows=False)
    norm_lv = ffn.compile_glm_norm_aot(g, live_rows=True)
    rtr_ex = ffn.compile_glm_router_scores_aot(g, live_rows=False)
    rtr_lv = ffn.compile_glm_router_scores_aot(g, live_rows=True)
    ffn_ex = ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=64, fp8_only="decode", live_rows=False)
    ffn_lv = ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=64, fp8_only="decode", live_rows=True)
    prod_ex = attn.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=False)
    prod_lv = attn.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    ip_ex = attn.compile_glm_index_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=False)
    ip_lv = attn.compile_glm_index_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    o_ex = attn.compile_glm_o_aot(g, max_rows=64, fp8_only="decode", live_rows=False)
    o_lv = attn.compile_glm_o_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    qs_ex = ml4.compile_query_scale_aot(mg, rope=True, max_rows=64, live_rows=False)
    qs_lv = ml4.compile_query_scale_aot(mg, rope=True, max_rows=64, live_rows=True)
    ln_ex = ml4.compile_layer_norm_aot(width=mg.hidden, max_rows=64, eps=mg.index_norm_eps, live_rows=False)
    ln_lv = ml4.compile_layer_norm_aot(width=mg.hidden, max_rows=64, eps=mg.index_norm_eps, live_rows=True)
    iq_ex = ml4.compile_index_q_fp8_aot(mg, mode="decode", max_rows=64, live_rows=False)
    iq_lv = ml4.compile_index_q_fp8_aot(mg, mode="decode", max_rows=64, live_rows=True)

    # Allocate fixed graph buffers.
    x_clean = (torch.randn((bucket, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    d0 = (torch.randn((bucket, g.hidden), generator=gen) * 0.25).bfloat16().to(dev)
    w_norm = (0.5 + torch.rand((g.hidden,), generator=gen)).bfloat16().to(dev)
    ln_b = (torch.randn((g.hidden,), generator=gen) * 0.1).bfloat16().to(dev)
    w_rtr = (torch.randn((g.routed_experts, g.hidden), generator=gen) * 0.25).bfloat16().to(dev)
    _, w_gu_f, w_gu_s = _make_fp8_weight(4096, g.hidden, gen=gen, device=dev)
    _, w_dn_f, w_dn_s = _make_fp8_weight(g.hidden, 2048, gen=gen, device=dev)
    _, w_qkva_f, w_qkva_s = _make_fp8_weight(g.qkv_a_width, g.hidden, gen=gen, device=dev)
    q_an = (0.5 + torch.rand((g.q_lora_rank,), generator=gen)).bfloat16().to(dev)
    kv_an = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
    _, w_qb_f, w_qb_s = _make_fp8_weight(g.heads * g.qk_head_dim, g.q_lora_rank, gen=gen, device=dev)
    _, w_uk_f, w_uk_s = _make_batched_fp8_weight(g.heads, 512, g.qk_nope_dim, gen=gen, device=dev)
    _, w_iq_f, w_iq_s = _make_fp8_weight(g.index_heads * 128, g.q_lora_rank, gen=gen, device=dev)
    w_ik = (torch.randn((128 + g.index_heads, g.hidden), generator=gen) * 0.25).bfloat16().to(dev)
    kn_w = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    kn_b = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    _, w_uv_f, w_uv_s = _make_batched_fp8_weight(g.heads, g.v_head_dim, 512, gen=gen, device=dev)
    _, w_o_f, w_o_s = _make_fp8_weight(g.hidden, g.heads * g.v_head_dim, gen=gen, device=dev)
    _, ml4_wiq_f, ml4_wiq_s = _make_fp8_weight(mg.index_heads * mg.index_head_dim, mg.hidden, gen=gen, device=dev)
    qs_s = (torch.rand((mg.heads,), generator=gen) * 0.3).bfloat16().to(dev)
    qs_b = (0.8 + torch.rand((mg.heads,), generator=gen) * 0.4).bfloat16().to(dev)
    q_ml4_clean = (torch.randn((bucket, mg.heads, mg.qk_head_dim), generator=gen) * 0.5).bfloat16().to(dev)
    attn_clean = (torch.randn((bucket, g.heads, 512), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.randint(0, 2000, (bucket,), generator=gen, dtype=torch.int64).to(dev)
    slots_clean = torch.arange(bucket, dtype=torch.int64, device=dev) + 64

    res_buf = x_clean.clone()
    norm_out = torch.empty_like(x_clean)
    rtr_out = torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev)
    ffn_out = torch.empty_like(x_clean)
    ffn_sc = torch.empty((ffn_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    kv_cache = torch.full((4, g.kv_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    q_out = torch.empty((bucket, g.heads, g.latent_dim), dtype=torch.bfloat16, device=dev)
    qr_out = torch.empty((bucket, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
    prod_sc = torch.empty((prod_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    ic_cache = torch.full((4, g.index_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    qf_out = torch.empty((bucket, g.index_heads, 128), dtype=torch.uint8, device=dev)
    hw_out = torch.empty((bucket, g.index_heads), dtype=torch.float32, device=dev)
    ip_sc = torch.empty((ip_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    o_out = torch.empty_like(x_clean)
    o_sc = torch.empty((o_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    q_ml4_buf = q_ml4_clean.clone()
    ml4_qry = torch.empty((bucket, mg.heads, mg.kv_lora_rank + mg.qk_rope_dim), dtype=torch.bfloat16, device=dev)
    ml4_ln_out = torch.empty_like(x_clean)
    ml4_iq_out = torch.empty((bucket, mg.index_heads * mg.index_head_dim), dtype=torch.bfloat16, device=dev)
    ml4_iq_sc = torch.empty((max(256, iq_lv.scratch_bytes(bucket)["scratch"]),), dtype=torch.uint8, device=dev)
    pos_buf = pos_clean.clone()
    slots_buf = slots_clean.clone()
    attn_buf = attn_clean.clone()

    def launch_graph_body():
        norm_lv.launch(res_buf, d0, d0, w_norm, norm_out, d_live, scalars=(bucket, 1))
        rtr_lv.launch(norm_out, w_rtr, rtr_out, d_live, scalars=(bucket,))
        ffn_lv.launch(norm_out, w_gu_f, w_gu_s, w_dn_f, w_dn_s, ffn_out, ffn_sc, d_live, scalars=(bucket,))
        prod_lv.launch(norm_out, pos_buf, slots_buf, cos_sin, w_qkva_f, w_qkva_s, q_an, kv_an, w_qb_f, w_qb_s, w_uk_f, w_uk_s, kv_cache, q_out, qr_out, prod_sc, d_live, scalars=(bucket,))
        ip_lv.launch(norm_out, qr_out, pos_buf, slots_buf, cos_sin, w_iq_f, w_iq_s, w_ik, kn_w, kn_b, ic_cache, qf_out, hw_out, ip_sc, d_live, scalars=(bucket,))
        o_lv.launch(attn_buf, w_uv_f, w_uv_s, w_o_f, w_o_s, o_out, o_sc, d_live, scalars=(bucket,))
        qs_lv.launch(q_ml4_buf, pos_buf, cos_sin, qs_s, qs_b, ml4_qry, d_live, scalars=(bucket,))
        ln_lv.launch(norm_out, w_norm, ln_b, ml4_ln_out, d_live, scalars=(bucket,))
        iq_lv.launch(ml4_ln_out, ml4_wiq_f, ml4_wiq_s, ml4_iq_out, ml4_iq_sc, d_live, scalars=(bucket,))

    # Warmup on capture stream
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        launch_graph_body()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard():
        with torch.cuda.graph(graph, stream=cap_stream):
            launch_graph_body()
        torch.cuda.synchronize()

        for live in (0, 1, 3, 7, 16, 31, 64, 4):
            res_buf.copy_(x_clean)
            pos_buf.copy_(pos_clean)
            slots_buf.copy_(slots_clean)
            attn_buf.copy_(attn_clean)
            q_ml4_buf.copy_(q_ml4_clean)
            if live < bucket:
                res_buf[live:].fill_(float("nan"))
                pos_buf[live:].fill_(999_999_999)
                slots_buf[live:].fill_(3 * g.page_rows)
                attn_buf[live:].fill_(float("nan"))
                q_ml4_buf[live:].fill_(float("nan"))
            norm_out.fill_(float("nan"))
            rtr_out.fill_(float("nan"))
            ffn_out.fill_(float("nan"))
            q_out.fill_(float("nan"))
            o_out.fill_(float("nan"))
            ml4_qry.fill_(float("nan"))
            ml4_ln_out.fill_(float("nan"))
            ml4_iq_out.fill_(float("nan"))
            kv_cache.fill_(0xA5)
            ic_cache.fill_(0xA5)
            d_live.fill_(live)

            alloc_before = _gpu_alloc_count()
            graph.replay()
            torch.cuda.synchronize()
            assert _gpu_alloc_count() == alloc_before, f"replay allocated GPU memory at live={live}"

            if live > 0:
                res_rf = x_clean[:live].clone()
                norm_rf = torch.empty_like(res_rf)
                rtr_rf = torch.empty((live, g.routed_experts), dtype=torch.float32, device=dev)
                ffn_rf = torch.empty_like(res_rf)
                kv_rf = torch.full((4, g.kv_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                q_rf = torch.empty((live, g.heads, g.latent_dim), dtype=torch.bfloat16, device=dev)
                qr_rf = torch.empty((live, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
                ic_rf = torch.full((4, g.index_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
                qf_rf = torch.empty((live, g.index_heads, 128), dtype=torch.uint8, device=dev)
                hw_rf = torch.empty((live, g.index_heads), dtype=torch.float32, device=dev)
                o_rf = torch.empty_like(res_rf)
                qml4_rf = q_ml4_clean[:live].clone()
                ml4_qry_rf = torch.full((live, mg.heads, mg.kv_lora_rank + mg.qk_rope_dim), float("nan"), dtype=torch.bfloat16, device=dev)
                ml4_ln_rf = torch.empty_like(res_rf)
                ml4_iq_rf = torch.empty((live, mg.index_heads * mg.index_head_dim), dtype=torch.bfloat16, device=dev)

                norm_ex.launch(res_rf, d0[:live], d0[:live], w_norm, norm_rf, scalars=(live, 1))
                rtr_ex.launch(norm_rf, w_rtr, rtr_rf, scalars=(live,))
                ffn_ex.launch(norm_rf, w_gu_f, w_gu_s, w_dn_f, w_dn_s, ffn_rf, ffn_sc, scalars=(live,))
                prod_ex.launch(norm_rf, pos_clean[:live], slots_clean[:live], cos_sin, w_qkva_f, w_qkva_s, q_an, kv_an, w_qb_f, w_qb_s, w_uk_f, w_uk_s, kv_rf, q_rf, qr_rf, prod_sc, scalars=(live,))
                ip_ex.launch(norm_rf, qr_rf, pos_clean[:live], slots_clean[:live], cos_sin, w_iq_f, w_iq_s, w_ik, kn_w, kn_b, ic_rf, qf_rf, hw_rf, ip_sc, scalars=(live,))
                o_ex.launch(attn_clean[:live], w_uv_f, w_uv_s, w_o_f, w_o_s, o_rf, o_sc, scalars=(live,))
                qs_ex.launch(qml4_rf, pos_clean[:live], cos_sin, qs_s, qs_b, ml4_qry_rf, scalars=(live,))
                ln_ex.launch(norm_rf, w_norm, ln_b, ml4_ln_rf, scalars=(live,))
                iq_ex.launch(ml4_ln_rf, ml4_wiq_f, ml4_wiq_s, ml4_iq_rf, ml4_iq_sc, scalars=(live,))
                torch.cuda.synchronize()

                _assert_bits_equal(norm_out[:live], norm_rf, f"graph norm live={live}")
                _assert_bits_equal(rtr_out[:live], rtr_rf, f"graph router live={live}")
                _assert_bits_equal(ffn_out[:live], ffn_rf, f"graph ffn live={live}")
                _assert_bits_equal(q_out[:live], q_rf, f"graph prod q live={live}")
                assert torch.equal(kv_cache, kv_rf), f"graph kv live={live}"
                assert torch.equal(ic_cache, ic_rf), f"graph ic live={live}"
                _assert_bits_equal(hw_out[:live], hw_rf, f"graph hw live={live}")
                _assert_bits_equal(o_out[:live], o_rf, f"graph o live={live}")
                _assert_bits_equal(q_ml4_buf[:live], qml4_rf, f"graph ml4_qs q live={live}")
                _assert_bits_equal(ml4_qry[:live], ml4_qry_rf, f"graph ml4_qs qry live={live}")
                _assert_bits_equal(ml4_ln_out[:live], ml4_ln_rf, f"graph ml4_ln live={live}")
                _assert_bits_equal(ml4_iq_out[:live], ml4_iq_rf, f"graph ml4_iq live={live}")
            if live < bucket:
                assert torch.isnan(norm_out[live:].float()).all()
                assert torch.isnan(rtr_out[live:]).all()
                assert torch.isnan(ffn_out[live:].float()).all()
                assert torch.isnan(q_out[live:].float()).all()
                assert torch.isnan(o_out[live:].float()).all()
                assert torch.isnan(ml4_qry[live:].float()).all()
                assert torch.isnan(ml4_ln_out[live:].float()).all()
                assert torch.isnan(ml4_iq_out[live:].float()).all()
                assert (kv_cache[3] == 0xA5).all()
                assert (ic_cache[3] == 0xA5).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_glm5_ml4_live_rows_gpu_sanitizer_sweep():
    """Focused sweep launching every new GLM5 + ML4 *_live kernel for memcheck/synccheck."""
    import torch
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd import glm_attention as attn
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import mistral_large4 as ml4

    dev = torch.device("cuda")
    g = GLM53
    mg = ml4.ML4
    dg = ml4.ML4_DRAFT
    bucket = 64
    gen = torch.Generator(device="cpu").manual_seed(34399)
    cos_sin = _cos_sin_table(256, dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    x_clean = (torch.randn((bucket, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    pos_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots_clean = torch.arange(bucket, dtype=torch.int64, device=dev) + 64
    slots_clean[0] = -1

    # Compile all distinct live kernel families.
    p_norm = ffn.compile_glm_norm_aot(g, live_rows=True)
    p_norm_hs = ffn.compile_glm_norm_aot(g, head_split=True, live_rows=True)
    p_rtr = ffn.compile_glm_router_scores_aot(g, live_rows=True)
    p_quant = ffn.compile_glm_expert_input_quant_aot(g, live_rows=True)
    p_ffn_w8 = ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=64, fp8_only="decode", live_rows=True)
    p_ffn_bf16 = ffn.compile_glm_ffn_aot(g, inter=2048, max_rows=64, live_rows=True)
    p_rp_fp8 = attn.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="fp8", live_rows=True)
    p_rp_i4 = attn.compile_glm_attention_stage_aot(g, stage="rank_pack", max_rows=64, kv_cache="i4", live_rows=True)
    p_qr = attn.compile_glm_attention_stage_aot(g, stage="query_rope", max_rows=64, live_rows=True)
    p_ip = attn.compile_glm_attention_stage_aot(g, stage="index_post", max_rows=64, live_rows=True)
    p_prod_w8 = attn.compile_glm_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    p_iprod_w8 = attn.compile_glm_index_producer_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    p_o_w8 = attn.compile_glm_o_aot(g, max_rows=64, fp8_only="decode", live_rows=True)
    p_ml4_qs_r = ml4.compile_query_scale_aot(mg, rope=True, max_rows=64, live_rows=True)
    p_ml4_qs_n = ml4.compile_query_scale_aot(mg, rope=False, max_rows=64, live_rows=True)
    p_ml4_ln = ml4.compile_layer_norm_aot(width=mg.hidden, max_rows=64, eps=mg.index_norm_eps, live_rows=True)
    p_ml4_ip_n = ml4.compile_index_post_aot(mg, rope=False, max_rows=64, live_rows=True)
    p_ml4_rp_n = ml4.compile_rank_pack_aot(mg, rope=False, max_rows=64, live_rows=True)
    p_ml4_abs = ml4.compile_kv_b_aot(mg, stage="absorb", rope=True, max_rows=64, live_rows=True)
    p_ml4_val = ml4.compile_kv_b_aot(mg, stage="values", rope=True, max_rows=64, live_rows=True)
    p_ml4_iq = ml4.compile_index_q_fp8_aot(mg, mode="decode", max_rows=64, live_rows=True)
    p_ml4_dp = ml4.compile_draft_producer_aot(dg, max_rows=64, live_rows=True)
    p_ml4_do = ml4.compile_draft_output_aot(dg, max_rows=64, live_rows=True)

    # Shared weights and buffers.
    w_h = (0.5 + torch.rand((g.hidden,), generator=gen)).bfloat16().to(dev)
    b_h = (torch.randn((g.hidden,), generator=gen) * 0.1).bfloat16().to(dev)
    w_rtr = (torch.randn((g.routed_experts, g.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    w_gu_b, w_gu_f, w_gu_s = _make_fp8_weight(4096, g.hidden, gen=gen, device=dev)
    w_dn_b, w_dn_f, w_dn_s = _make_fp8_weight(g.hidden, 2048, gen=gen, device=dev)
    _, w_qkva_f, w_qkva_s = _make_fp8_weight(g.qkv_a_width, g.hidden, gen=gen, device=dev)
    q_an = (0.5 + torch.rand((g.q_lora_rank,), generator=gen)).bfloat16().to(dev)
    kv_an = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
    _, w_qb_f, w_qb_s = _make_fp8_weight(g.heads * g.qk_head_dim, g.q_lora_rank, gen=gen, device=dev)
    _, w_uk_f, w_uk_s = _make_batched_fp8_weight(g.heads, 512, g.qk_nope_dim, gen=gen, device=dev)
    _, w_iq_f, w_iq_s = _make_fp8_weight(g.index_heads * 128, g.q_lora_rank, gen=gen, device=dev)
    w_ik = (torch.randn((128 + g.index_heads, g.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    kn_w = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    kn_b = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    _, w_uv_f, w_uv_s = _make_batched_fp8_weight(g.heads, g.v_head_dim, 512, gen=gen, device=dev)
    _, w_o_f, w_o_s = _make_fp8_weight(g.hidden, g.heads * g.v_head_dim, gen=gen, device=dev)
    _, ml4_wiq_f, ml4_wiq_s = _make_fp8_weight(mg.index_heads * mg.index_head_dim, mg.hidden, gen=gen, device=dev)
    qs_s = (torch.rand((mg.heads,), generator=gen) * 0.3).bfloat16().to(dev)
    qs_b = (0.8 + torch.rand((mg.heads,), generator=gen) * 0.4).bfloat16().to(dev)
    w_ml4_uk = (torch.randn((mg.heads, mg.kv_lora_rank, mg.nope_dim(True)), generator=gen) * 0.2).bfloat16().to(dev)
    w_ml4_uv = (torch.randn((mg.heads, mg.v_head_dim, mg.kv_lora_rank), generator=gen) * 0.2).bfloat16().to(dev)
    w_dq = (torch.randn((dg.heads * 128, dg.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    w_dkva = (torch.randn((576, dg.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    w_duk = (torch.randn((dg.heads, 512, 64), generator=gen) * 0.2).bfloat16().to(dev)
    w_duv = (torch.randn((dg.heads, 128, 512), generator=gen) * 0.2).bfloat16().to(dev)
    w_do = (torch.randn((dg.hidden, dg.heads * 128), generator=gen) * 0.2).bfloat16().to(dev)
    unit_s = torch.zeros((dg.heads,), dtype=torch.bfloat16, device=dev)
    unit_b = torch.ones((dg.heads,), dtype=torch.bfloat16, device=dev)

    big_sc = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)
    row_bytes = g.hidden + g.hidden // 32

    for live in (0, 1, 7, 64):
        d_live.fill_(live)
        x_in = x_clean.clone()
        pos_in = pos_clean.clone()
        slots_in = slots_clean.clone()
        if live < bucket:
            x_in[live:].fill_(float("nan"))
            pos_in[live:].fill_(999_999_999)
            slots_in[live:].fill_(999_999_999)

        out_h = torch.empty_like(x_in)
        p_norm.launch(x_in.clone(), x_in, x_in, w_h, out_h, d_live, scalars=(bucket, 2))
        p_norm_hs.launch(x_in.clone(), x_in, x_in, w_h, out_h, d_live, scalars=(bucket, 2))
        p_rtr.launch(x_in, w_rtr, torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev), d_live, scalars=(bucket,))
        wire = torch.empty((bucket, row_bytes), dtype=torch.uint8, device=dev)
        p_quant.launch(x_in, wire, wire[:, g.hidden :], dummy_mma, d_live, scalars=(bucket, bucket))
        p_ffn_w8.launch(x_in, w_gu_f, w_gu_s, w_dn_f, w_dn_s, out_h, big_sc, d_live, scalars=(bucket,))
        p_ffn_bf16.launch(x_in, w_gu_b, w_dn_b, out_h, big_sc, d_live, scalars=(bucket,))

        qkv = torch.zeros((bucket, g.qkv_a_width), dtype=torch.bfloat16, device=dev)
        qr_buf = torch.empty((bucket, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
        p_rp_fp8.launch(qkv, q_an, kv_an, pos_in, slots_in, cos_sin, qr_buf, torch.empty((4, g.kv_page_bytes), dtype=torch.uint8, device=dev), d_live, scalars=(bucket,))
        p_rp_i4.launch(qkv, q_an, kv_an, pos_in, slots_in, cos_sin, qr_buf, torch.empty((4, g.page_rows * p_rp_i4.geometry["record_bytes"]), dtype=torch.uint8, device=dev), d_live, scalars=(bucket,))
        q_buf = torch.zeros((bucket, g.heads, g.qk_head_dim), dtype=torch.bfloat16, device=dev)
        qry_buf = torch.empty((bucket, g.heads, g.latent_dim), dtype=torch.bfloat16, device=dev)
        p_qr.launch(q_buf, pos_in, cos_sin, qry_buf, d_live, scalars=(bucket,))
        iq_buf = torch.zeros((bucket, g.index_heads, 128), dtype=torch.bfloat16, device=dev)
        kw_buf = torch.zeros((bucket, 128 + g.index_heads), dtype=torch.bfloat16, device=dev)
        qf_buf = torch.empty((bucket, g.index_heads, 128), dtype=torch.uint8, device=dev)
        hw_buf = torch.empty((bucket, g.index_heads), dtype=torch.float32, device=dev)
        ic_buf = torch.empty((4, g.index_page_bytes), dtype=torch.uint8, device=dev)
        p_ip.launch(iq_buf, kw_buf, pos_in, slots_in, cos_sin, kn_w, kn_b, qf_buf, hw_buf, ic_buf, d_live, scalars=(bucket,))

        p_prod_w8.launch(x_in, pos_in, slots_in, cos_sin, w_qkva_f, w_qkva_s, q_an, kv_an, w_qb_f, w_qb_s, w_uk_f, w_uk_s, torch.empty((4, g.kv_page_bytes), dtype=torch.uint8, device=dev), qry_buf, qr_buf, big_sc, d_live, scalars=(bucket,))
        p_iprod_w8.launch(x_in, qr_buf, pos_in, slots_in, cos_sin, w_iq_f, w_iq_s, w_ik, kn_w, kn_b, ic_buf, qf_buf, hw_buf, big_sc, d_live, scalars=(bucket,))
        p_o_w8.launch(torch.zeros((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev), w_uv_f, w_uv_s, w_o_f, w_o_s, out_h, big_sc, d_live, scalars=(bucket,))

        qml4 = torch.zeros((bucket, mg.heads, mg.qk_head_dim), dtype=torch.bfloat16, device=dev)
        ml4_qry = torch.empty((bucket, mg.heads, mg.kv_lora_rank + mg.qk_rope_dim), dtype=torch.bfloat16, device=dev)
        p_ml4_qs_r.launch(qml4.clone(), pos_in, cos_sin, qs_s, qs_b, ml4_qry, d_live, scalars=(bucket,))
        p_ml4_qs_n.launch(qml4.clone(), pos_in, cos_sin, qs_s, qs_b, dummy_mma, d_live, scalars=(bucket,))
        p_ml4_ln.launch(x_in, w_h, b_h, out_h, d_live, scalars=(bucket,))
        p_ml4_ip_n.launch(torch.zeros((bucket, mg.index_heads, 128), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 128 + mg.index_heads), dtype=torch.bfloat16, device=dev), pos_in, slots_in, cos_sin, kn_w, kn_b, torch.empty((bucket, mg.index_heads, 128), dtype=torch.uint8, device=dev), torch.empty((bucket, mg.index_heads), dtype=torch.float32, device=dev), ic_buf, d_live, scalars=(bucket,))
        p_ml4_rp_n.launch(torch.zeros((bucket, mg.kv_lora_rank), dtype=torch.bfloat16, device=dev), kv_an, pos_in, slots_in, cos_sin, torch.empty((4, mg.page_rows * p_ml4_rp_n.geometry["record_bytes"]), dtype=torch.uint8, device=dev), d_live, scalars=(bucket,))
        p_ml4_abs.launch(qml4, w_ml4_uk, ml4_qry, d_live, scalars=(bucket,))
        p_ml4_val.launch(torch.zeros((bucket, mg.heads, mg.kv_lora_rank), dtype=torch.bfloat16, device=dev), w_ml4_uv, torch.empty((bucket, mg.heads, mg.v_head_dim), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))
        p_ml4_iq.launch(x_in, ml4_wiq_f, ml4_wiq_s, torch.empty((bucket, mg.index_heads * mg.index_head_dim), dtype=torch.bfloat16, device=dev), big_sc, d_live, scalars=(bucket,))
        p_ml4_dp.launch(x_in, slots_in, pos_in, cos_sin, unit_s, unit_b, w_dq, w_dkva, kv_an, w_duk, torch.empty((4, dg.page_rows * dg.record_bytes), dtype=torch.uint8, device=dev), torch.empty((bucket, dg.heads, 576), dtype=torch.bfloat16, device=dev), big_sc, d_live, scalars=(bucket,))
        p_ml4_do.launch(torch.zeros((bucket, dg.heads, 512), dtype=torch.bfloat16, device=dev), w_duv, w_do, out_h, big_sc, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
