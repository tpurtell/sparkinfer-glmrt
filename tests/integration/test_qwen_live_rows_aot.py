"""CPU offline AOT + SM12x GPU verification for #350 Qwen 3.8 Flash Next & Qwen4-MoE ``*d_live_rows`` decode kernels.

Covers every decode-graph-captured AOT compiler across:
- ``b12x.integration.cuteafd.qwen4`` (11 compilers: hc_pre, hc_post_pre, hc_post, head, head_fp8,
  mtp_feedback, router_scores, shared, expert_input_quant, add, ple)
- ``b12x.integration.cuteafd.qwen4_gdn`` (BF16 m64/m128, dual FP8, W8 decode m64/m128)
- ``b12x.integration.cuteafd.qwen4_attention`` (7 compilers: attn_projection, attn_post,
  attn_producer, index_topk, index_expand, sparse_gqa, attn_o)
- ``b12x.integration.cuteafd.qwen4moe_core`` (all Qwen4-35B-A3B decode programs + router_scores)
- ``b12x.integration.cuteafd.qwen4moe_w8a8`` (Qwen4-35B-A3B W8A8 routed experts)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]
# Last CuteAFD pin before #1632. Includes page-table-bounded top-k scoring
# (d1b4337e) and the larger HC prefill tiles above 128 rows (c1f3fa58).
BASELINE_COMMIT = "559b3f24194c93b2488162b3e815d9ac8630c1d4"
# Intentional kernel changes since the pin still require cold/warm determinism.
# The GDN recurrence was spread over row groups in CuteAFD #1632 (same output
# bits, test_cuteafd_qwen4_gdn_groups.py); all other subset programs remain
# strictly byte-exact checked against BASELINE_COMMIT.
BASELINE_CHANGED: tuple[str, ...] = ("qwen4_gdn_w8_m64",)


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
        cwd=tmp_path,  # python -c imports from the working directory first: ROOT would shadow the baseline tree
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


_CPU_AOT_CASES_SNIPPET = r"""
from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
from b12x.integration.cuteafd import (
    qwen4,
    qwen4_attention as attn,
    qwen4_gdn as gdn,
    qwen4moe_core as moe_core,
    qwen4moe_w8a8 as moe_w8,
)


def build_cases(include_live: bool):
    def kw(live):
        return {"live_rows": live} if include_live else {}

    g = QWEN38_FLASH_NEXT
    return [
        # Qwen 3.8 Flash Next (qwen4.py)
        ("qwen4_hc_pre", lambda live: qwen4.compile_qwen4_hc_pre_aot(g, **kw(live))),
        ("qwen4_hc_post_pre", lambda live: qwen4.compile_qwen4_hc_post_pre_aot(g, **kw(live))),
        ("qwen4_hc_post", lambda live: qwen4.compile_qwen4_hc_post_aot(g, **kw(live))),
        ("qwen4_head", lambda live: qwen4.compile_qwen4_head_aot(g, **kw(live))),
        ("qwen4_head_fp8", lambda live: qwen4.compile_qwen4_head_fp8_aot(g, **kw(live))),
        ("qwen4_mtp_feedback", lambda live: qwen4.compile_qwen4_mtp_feedback_aot(g, **kw(live))),
        ("qwen4_router_scores", lambda live: qwen4.compile_qwen4_router_scores_aot(g, **kw(live))),
        ("qwen4_shared", lambda live: qwen4.compile_qwen4_shared_aot(g, **kw(live))),
        ("qwen4_expert_input_quant", lambda live: qwen4.compile_qwen4_expert_input_quant_aot(g, **kw(live))),
        ("qwen4_add", lambda live: qwen4.compile_qwen4_add_aot(g, **kw(live))),
        ("qwen4_ple_bf16", lambda live: qwen4.compile_qwen4_ple_aot(g, fp8=False, **kw(live))),
        ("qwen4_ple_fp8", lambda live: qwen4.compile_qwen4_ple_aot(g, fp8=True, **kw(live))),
        # Qwen 3.8 Flash Next GDN (qwen4_gdn.py)
        ("qwen4_gdn_m64", lambda live: gdn.compile_qwen4_gdn_aot(g, max_rows=64, **kw(live))),
        ("qwen4_gdn_m128", lambda live: gdn.compile_qwen4_gdn_aot(g, max_rows=128, decode=True, **kw(live))),
        ("qwen4_gdn_fp8_m64", lambda live: gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8=True, **kw(live))),
        ("qwen4_gdn_w8_m64", lambda live: gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8_only="decode", **kw(live))),
        ("qwen4_gdn_w8_m128", lambda live: gdn.compile_qwen4_gdn_aot(g, max_rows=128, fp8_only="decode", **kw(live))),
        # Qwen 3.8 Flash Next Attention (qwen4_attention.py)
        ("qwen4_attn_projection_m64", lambda live: attn.compile_qwen4_attn_projection_aot(g, max_rows=64, **kw(live))),
        ("qwen4_attn_projection_fp8_m64", lambda live: attn.compile_qwen4_attn_projection_aot(
            g, max_rows=64, fp8=True, **kw(live))),
        ("qwen4_attn_projection_w8_m64", lambda live: attn.compile_qwen4_attn_projection_aot(
            g, max_rows=64, fp8_only="decode", **kw(live))),
        ("qwen4_attn_post_bf16", lambda live: attn.compile_qwen4_attn_post_aot(
            g, max_rows=4096, kv_format="bf16", **kw(live))),
        ("qwen4_attn_post_fp8", lambda live: attn.compile_qwen4_attn_post_aot(
            g, max_rows=4096, kv_format="fp8", **kw(live))),
        ("qwen4_attn_post_i8", lambda live: attn.compile_qwen4_attn_post_aot(
            g, max_rows=4096, kv_format="i8", **kw(live))),
        ("qwen4_attn_post_i8_i4", lambda live: attn.compile_qwen4_attn_post_aot(
            g, max_rows=4096, kv_format="i8:i4", **kw(live))),
        ("qwen4_attn_post_i4", lambda live: attn.compile_qwen4_attn_post_aot(
            g, max_rows=4096, kv_format="i4", **kw(live))),
        ("qwen4_attn_producer_m64", lambda live: attn.compile_qwen4_attn_producer_aot(g, max_rows=64, **kw(live))),
        ("qwen4_attn_producer_fp8_m64", lambda live: attn.compile_qwen4_attn_producer_aot(
            g, max_rows=64, fp8=True, **kw(live))),
        ("qwen4_attn_producer_w8_m64", lambda live: attn.compile_qwen4_attn_producer_aot(
            g, max_rows=64, fp8_only="decode", **kw(live))),
        ("qwen4_index_topk_m64", lambda live: attn.compile_qwen4_index_topk_aot(
            g, max_rows=64, max_context=65536, **kw(live))),
        ("qwen4_index_expand", lambda live: attn.compile_qwen4_index_expand_aot(g, **kw(live))),
        ("qwen4_sparse_gqa_bf16_m64", lambda live: attn.compile_qwen4_sparse_gqa_aot(
            g, max_rows=64, kv_format="bf16", route="decode", **kw(live))),
        ("qwen4_sparse_gqa_fp8_m64", lambda live: attn.compile_qwen4_sparse_gqa_aot(
            g, max_rows=64, kv_format="fp8", route="decode", **kw(live))),
        ("qwen4_sparse_gqa_i8_m64", lambda live: attn.compile_qwen4_sparse_gqa_aot(
            g, max_rows=64, kv_format="i8", route="decode", **kw(live))),
        ("qwen4_sparse_gqa_i8_i4_m64", lambda live: attn.compile_qwen4_sparse_gqa_aot(
            g, max_rows=64, kv_format="i8:i4", route="decode", **kw(live))),
        ("qwen4_sparse_gqa_i4_m64", lambda live: attn.compile_qwen4_sparse_gqa_aot(
            g, max_rows=64, kv_format="i4", route="decode", **kw(live))),
        ("qwen4_attn_o_m64", lambda live: attn.compile_qwen4_attn_o_aot(g, max_rows=64, **kw(live))),
        ("qwen4_attn_o_fp8_m64", lambda live: attn.compile_qwen4_attn_o_aot(
            g, max_rows=64, fp8=True, **kw(live))),
        ("qwen4_attn_o_w8_m64", lambda live: attn.compile_qwen4_attn_o_aot(
            g, max_rows=64, fp8_only="decode", **kw(live))),
        # Qwen4-MoE 35B A3B (qwen4moe_core.py + qwen4moe_w8a8.py)
        ("qwen4moe_hc_pre", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_hc_pre", **kw(live))),
        ("qwen4moe_hc_post_pre", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_hc_post_pre", **kw(live))),
        ("qwen4moe_hc_post", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_hc_post", **kw(live))),
        ("qwen4moe_head", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_head", **kw(live))),
        ("qwen4moe_mtp_feedback", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_mtp_feedback", **kw(live))),
        ("qwen4moe_shared", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_shared", **kw(live))),
        ("qwen4moe_add", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_add", **kw(live))),
        ("qwen4moe_router_scores", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_router_scores", **kw(live))),
        ("qwen4moe_router_partials", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_router_partials", **kw(live))),
        ("qwen4moe_add_post_norm", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_add_post_norm", **kw(live))),
        ("qwen4moe_hc_normed", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_hc_normed", **kw(live))),
        ("qwen4moe_ple_fp8", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_ple_fp8", **kw(live))),
        ("qwen4moe_index_expand", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_index_expand", **kw(live))),
        ("qwen4moe_gdn_m64", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_gdn_m64", **kw(live))),
        ("qwen4moe_gdn_m128", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_gdn_m128", **kw(live))),
        ("qwen4moe_attn_projection_m64", lambda live: moe_core.compile_qwen4moe_core(
            "qwen4moe_attn_projection_m64", **kw(live))),
        ("qwen4moe_attn_o_m64", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_attn_o_m64", **kw(live))),
        ("qwen4moe_index_topk_m64", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_index_topk_m64", **kw(live))),
        ("qwen4moe_attn_post_bf16", lambda live: moe_core.compile_qwen4moe_core("qwen4moe_attn_post", **kw(live))),
        ("qwen4moe_attn_post_fp8", lambda live: moe_core.compile_qwen4moe_core(
            "qwen4moe_attn_post_kv_fp8", **kw(live))),
        ("qwen4moe_attn_post_i8_i4", lambda live: moe_core.compile_qwen4moe_core(
            "qwen4moe_attn_post_kv_i8_i4", **kw(live))),
        ("qwen4moe_sparse_gqa_bf16_m64", lambda live: moe_core.compile_qwen4moe_core(
            "qwen4moe_sparse_gqa_m64", **kw(live))),
        ("qwen4moe_sparse_gqa_fp8_m64", lambda live: moe_core.compile_qwen4moe_core(
            "qwen4moe_sparse_gqa_kv_fp8_m64", **kw(live))),
        ("qwen4moe_sparse_gqa_i8_i4_m64", lambda live: moe_core.compile_qwen4moe_core(
            "qwen4moe_sparse_gqa_kv_i8_i4_m64", **kw(live))),
        ("qwen4moe_w8a8_r64_u4_n1024", lambda live: moe_w8.compile_qwen4moe_w8a8_aot(
            max_rows=64, units_per_expert=4, owned_units=1024, **kw(live))),
        ("qwen4moe_w8a8_r64_u1_n128", lambda live: moe_w8.compile_qwen4moe_w8a8_aot(
            max_rows=64, units_per_expert=1, owned_units=128, **kw(live))),
    ]
"""

_CUBIN_HELPERS_SNIPPET = r"""
import re
import shutil
import struct
import subprocess
from pathlib import Path

CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump" if Path("/usr/local/cuda/bin/cuobjdump").is_file() else shutil.which("cuobjdump")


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


def audit_object_res_usage(obj_path: Path, scratch_dir: Path):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no embedded CUDA cubins found in {obj_path}"
    rows = []
    for idx, cubin in enumerate(cubins):
        cubin_path = scratch_dir / f"{obj_path.stem}_{idx}.cubin"
        cubin_path.write_bytes(cubin)
        out = subprocess.check_output([CUOBJDUMP, "-res-usage", str(cubin_path)], text=True)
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
    assert rows, f"no GPU functions found in {obj_path}"
    return rows, cubins


def extract_wrapper_params(header_path: Path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{re.escape(sym)}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, f"wrapper declaration not found in {header_path}: {text}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]
"""


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_qwen_live_rows_aot_export_abi_zero_spill_and_fail_closed(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export for every Qwen 3.8 / Qwen4-MoE live kernel: signatures, ABI, STACK=0/LOCAL=0, fail-closed."""
    code = (
        "import inspect\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from b12x._lib.aot_target import describe_target\n"
        "from b12x.attention.paged._selected_forward import _SelectedPositionPagedForwardKernel\n"
        "from b12x.attention.qsa._score_cute import _RepresentativeScoreKernel\n"
        "from b12x.moe._shared.v41_router import _V41RouterScores\n"
        "from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header\n"
        "from b12x.integration.cuteafd._fp8_moe_kernels import MoePrep\n"
        "from b12x.integration.cuteafd._qwen4_kernels import (\n"
        "    Qwen4Add, Qwen4HcGate, Qwen4HcMix, Qwen4HcNorm, Qwen4HcPost, Qwen4MtpNorm,\n"
        "    Qwen4PleConv, Qwen4PleConvState, Qwen4PleGate, Qwen4PleGather, Qwen4SharedGate, Qwen4SwiGLU,\n"
        ")\n"
        "from b12x.integration.cuteafd._qwen4_gdn_kernels import (\n"
        "    Qwen4GdnConv, Qwen4GdnGatedNorm, Qwen4GdnRecurrent,\n"
        ")\n"
        "from b12x.integration.cuteafd._qwen4_attention_kernels import (\n"
        "    Qwen4AttnPost, Qwen4BlockTopK, Qwen4GateMul, Qwen4IndexExpand, Qwen4PoolKeys, Qwen4RowTables,\n"
        ")\n"
        + _CPU_AOT_CASES_SNIPPET
        + _CUBIN_HELPERS_SNIPPET
        + f"""
arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Verify __call__ signatures stay untouched while _launch carries live_rows_ptr=None.
kernel_classes = (
    Qwen4Add, Qwen4HcGate, Qwen4HcMix, Qwen4HcNorm, Qwen4HcPost, Qwen4MtpNorm,
    Qwen4PleConv, Qwen4PleConvState, Qwen4PleGate, Qwen4PleGather, Qwen4SharedGate, Qwen4SwiGLU,
    Qwen4GdnConv, Qwen4GdnGatedNorm, Qwen4GdnRecurrent,
    Qwen4AttnPost, Qwen4BlockTopK, Qwen4GateMul, Qwen4IndexExpand, Qwen4PoolKeys, Qwen4RowTables,
    _RepresentativeScoreKernel, _SelectedPositionPagedForwardKernel, _V41RouterScores, MoePrep,
)
for cls in kernel_classes:
    launch_sig = inspect.signature(cls._launch)
    assert "live_rows_ptr" in launch_sig.parameters, f"{{cls.__name__}}._launch missing live_rows_ptr"
    assert launch_sig.parameters["live_rows_ptr"].default is None, f"{{cls.__name__}}._launch default != None"
    call_sig = inspect.signature(cls.__call__)
    assert "live_rows_ptr" not in call_sig.parameters, f"{{cls.__name__}}.__call__ must remain unchanged"

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

with exportable_compilation():
    for label, build in build_cases(include_live=True):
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
        if "mtp_feedback" in label:
            assert live.scratch_bytes(64)["scratch"] == base.scratch_bytes(64)["scratch"] + 1024, label

        sym_base = f"{{label}}_base"
        sym_live = f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_base, sym_base)
        live.export_to_c(str(out_dir), sym_live, sym_live)
        validate_exported_header(base, out_dir / f"{{sym_base}}.h", sym_base)
        validate_exported_header(live, out_dir / f"{{sym_live}}.h", sym_live)

        base_params = extract_wrapper_params(out_dir / f"{{sym_base}}.h", sym_base)
        live_params = extract_wrapper_params(out_dir / f"{{sym_live}}.h", sym_live)
        n_base_ops = len(base.operands)
        assert len(live_params) == len(base_params) + 1, (label, base_params, live_params)
        assert base_params[1 : 1 + n_base_ops] == live_params[1 : 1 + n_base_ops], label
        assert base_params[1 + n_base_ops :] == live_params[2 + n_base_ops :], label
        assert "*" in live_params[1 + n_base_ops], (label, live_params[1 + n_base_ops])

        base_res, _ = audit_object_res_usage(out_dir / f"{{sym_base}}.o", cubin_dir)
        live_res, _ = audit_object_res_usage(out_dir / f"{{sym_live}}.o", cubin_dir)
        max_k = len(base_res) + (1 if "mtp_feedback" in label else 0)
        assert len(live_res) <= max_k, f"{{label}}: unexpected kernel count {{len(live_res)}} > {{max_k}}"
        for fn, reg, stack, shared, local in base_res + live_res:
            assert "Qwen4GdnRecurrent" not in fn or reg <= 48, (
                f"{{arch}} {{label}} {{fn}}: REG={{reg}}, one CTA per SM fewer"
            )
        for fn, reg, stack, shared, local in live_res:
            assert stack == 0 and local == 0, (
                f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )

# 2. Fail-closed checks on prefill-only & eager commit paths.
g = QWEN38_FLASH_NEXT
for desc, fn in (
    ("gdn_prefill_bf16", lambda: gdn.compile_qwen4_gdn_aot(g, max_rows=512, live_rows=True)),
    ("gdn_prefill_w8", lambda: gdn.compile_qwen4_gdn_aot(g, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("attn_proj_prefill_w8", lambda: attn.compile_qwen4_attn_projection_aot(g, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("attn_prod_prefill_w8", lambda: attn.compile_qwen4_attn_producer_aot(g, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("attn_o_prefill_w8", lambda: attn.compile_qwen4_attn_o_aot(g, max_rows=512, fp8_only="prefill", live_rows=True)),
    ("sparse_gqa_prefill", lambda: attn.compile_qwen4_sparse_gqa_aot(g, max_rows=512, route="prefill", live_rows=True)),
    ("moe_ple_commit", lambda: moe_core.compile_qwen4moe_core("qwen4moe_ple_commit", live_rows=True)),
    ("moe_gdn_commit", lambda: moe_core.compile_qwen4moe_core("qwen4moe_gdn_commit", live_rows=True)),
    ("moe_ple_commit_m128", lambda: moe_core.compile_qwen4moe_core("qwen4moe_ple_commit_m128", live_rows=True)),
    ("moe_gdn_commit_m128", lambda: moe_core.compile_qwen4moe_core("qwen4moe_gdn_commit_m128", live_rows=True)),
    ("moe_gdn_m4096", lambda: moe_core.compile_qwen4moe_core("qwen4moe_gdn_m4096", live_rows=True)),
    ("moe_sparse_gqa_m4096", lambda: moe_core.compile_qwen4moe_core("qwen4moe_sparse_gqa_m4096", live_rows=True)),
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
    )
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")


def _export_differences(base: Path, cold: Path, warm: Path) -> list[str]:
    errors = []
    # The .o includes launch code. A grid change (e.g. d1b4337e) can leave
    # the embedded cubins and the public header byte-identical.
    for suffix in (".h", ".o", ".cubin"):
        baseline, first, second = (
            {p.name for p in folder.glob(f"*{suffix}") if p.is_file()}
            for folder in (base, cold, warm)
        )
        nonlive = {name for name in first if "_nonlive" in name}
        if not any(not name.startswith(BASELINE_CHANGED) for name in baseline):
            errors.append(f"no baseline {suffix} files to compare")
        for name in sorted(baseline | nonlive):
            if name not in nonlive:
                errors.append(f"missing non-live {name}")
            elif name.startswith(BASELINE_CHANGED):
                continue
            elif name not in baseline:
                errors.append(f"unexpected non-live {name}")
            elif (base / name).read_bytes() != (cold / name).read_bytes():
                errors.append(f"baseline drift {name}")
        for name in sorted(first | second):
            if name not in first:
                errors.append(f"unexpected warm {name}")
            elif name not in second:
                errors.append(f"missing warm {name}")
            elif (cold / name).read_bytes() != (warm / name).read_bytes():
                errors.append(f"cache drift {name}")
    return errors


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_qwen_nonlive_byte_exact_and_warm_cache_determinism(tmp_path: Path, arch: str):
    """Verify non-live .h/.o/.cubin byte-exactness against the baseline and warm disk-cache determinism."""
    check_commit = subprocess.run(
        ["git", "-c", "safe.directory=*", "cat-file", "-e", f"{BASELINE_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
    )
    if check_commit.returncode != 0:
        pytest.skip(f"Baseline commit {BASELINE_COMMIT} not present in git object store")

    base_repo = tmp_path / "baseline_repo"
    base_repo.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-c", "safe.directory=*", "archive", BASELINE_COMMIT, "b12x"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    subprocess.run(["tar", "-x", "-C", str(base_repo)], input=archive.stdout, check=True)

    subset_snippet = r"""
from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT
from b12x.integration.cuteafd import qwen4, qwen4_attention as attn, qwen4_gdn as gdn, qwen4moe_core as mc, qwen4moe_w8a8 as mw

def subset_cases(include_live: bool):
    kw = (lambda live: {"live_rows": live}) if include_live else (lambda live: {})
    g = QWEN38_FLASH_NEXT
    return [
        ("qwen4_hc_pre", lambda live: qwen4.compile_qwen4_hc_pre_aot(g, **kw(live))),
        ("qwen4_mtp_feedback", lambda live: qwen4.compile_qwen4_mtp_feedback_aot(g, **kw(live))),
        ("qwen4_ple_fp8", lambda live: qwen4.compile_qwen4_ple_aot(g, fp8=True, **kw(live))),
        ("qwen4_gdn_w8_m64", lambda live: gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8_only="decode", **kw(live))),
        ("qwen4_attn_post_fp8", lambda live: attn.compile_qwen4_attn_post_aot(g, max_rows=4096, kv_format="fp8", **kw(live))),
        ("qwen4_index_topk_m64", lambda live: attn.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=65536, **kw(live))),
        ("qwen4_sparse_gqa_fp8_m64", lambda live: attn.compile_qwen4_sparse_gqa_aot(g, max_rows=64, kv_format="fp8", route="decode", **kw(live))),
        ("qwen4moe_router_scores", lambda live: mc.compile_qwen4moe_core("qwen4moe_router_scores", **kw(live))),
        ("qwen4moe_sparse_gqa_fp8_m64", lambda live: mc.compile_qwen4moe_core("qwen4moe_sparse_gqa_kv_fp8_m64", **kw(live))),
        ("qwen4moe_w8a8_r64_u4", lambda live: mw.compile_qwen4moe_w8a8_aot(max_rows=64, units_per_expert=4, owned_units=1024, **kw(live))),
    ]
"""

    def make_export_code(out_dir: Path, include_live: bool, export_live: bool, tree: Path = ROOT) -> str:
        return (
            "from pathlib import Path\n"
            "import b12x\n"
            f"assert Path(b12x.__file__).is_relative_to({str(tree)!r}), b12x.__file__\n"
            "import torch\n"
            "from b12x._lib.aot_target import describe_target\n"
            "from b12x.integration.cuteafd._common import exportable_compilation\n"
            + subset_snippet
            + _CUBIN_HELPERS_SNIPPET
            + f"""
describe_target({arch!r})
assert not torch.cuda.is_initialized()
out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
flags = (False, True) if {export_live!r} else (False,)
with exportable_compilation():
    for label, build in subset_cases(include_live={include_live!r}):
        for live in flags:
            prog = build(live)
            sym = f"{{label}}_{{'live' if live else 'nonlive'}}"
            prog.export_to_c(str(out_dir), sym, sym)
            cubins = extract_cuda_cubins((out_dir / f"{{sym}}.o").read_bytes())
            assert cubins, sym
            for idx, cubin in enumerate(cubins):
                (out_dir / f"{{sym}}_{{idx}}.cubin").write_bytes(cubin)
assert not torch.cuda.is_initialized()
print("OK")
"""
        )

    base_out = tmp_path / f"base_{arch}"
    cold_out = tmp_path / f"cold_{arch}"
    warm_out = tmp_path / f"warm_{arch}"
    shared_cache = tmp_path / f"disk_cache_{arch}"
    shared_cache.mkdir(parents=True, exist_ok=True)

    res_base = _run_cpu_py(
        make_export_code(base_out, include_live=False, export_live=False, tree=base_repo),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(base_repo),
            "B12X_CACHE_DIR": str(tmp_path / f"base_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"base_cute_{arch}"),
        },
    )
    assert res_base.returncode == 0, f"BASELINE failed:\n{res_base.stdout}\n{res_base.stderr}"

    res_cold = _run_cpu_py(
        make_export_code(cold_out, include_live=True, export_live=True),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(ROOT),
            "B12X_CACHE_DIR": str(shared_cache),
            "B12X_COMPILE_DISK_CACHE": "1",
        },
    )
    assert res_cold.returncode == 0, f"COLD failed:\n{res_cold.stdout}\n{res_cold.stderr}"

    res_warm = _run_cpu_py(
        make_export_code(warm_out, include_live=True, export_live=True),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(ROOT),
            "B12X_CACHE_DIR": str(shared_cache),
            "B12X_COMPILE_DISK_CACHE": "1",
        },
    )
    assert res_warm.returncode == 0, f"WARM failed:\n{res_warm.stdout}\n{res_warm.stderr}"

    errors = _export_differences(base_out, cold_out, warm_out)
    if errors:
        pytest.fail(f"{arch} export differences:\n" + "\n".join(errors))


# ---------------------------------------------------------------------------
# SM12x GPU Bitwise Oracle, Poisoned Tail, Big-PID 64-bit & CUDA Graph Tests
# ---------------------------------------------------------------------------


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
        addr = 0 if (t is None and op.name == "live_rows_ptr") else (16 if t is None else int(t.data_ptr()))
        ptrs.append(make_ptr(op.cute_dtype, addr, cute.AddressSpace.gmem, assumed_align=op.align))
    vals = [s.value(v) for s, v in zip(prog.scalars, scalars)]
    prog.compiled(*ptrs, *vals, stream)


def _gpu_alloc_count() -> int:
    import torch

    return int(torch.cuda.memory_stats().get("allocation.all.allocated", 0))


def _assert_bits_eq(a, b, msg: str = ""):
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
    assert torch.isfinite(f).all(), f"non-finite in {msg}"
    assert float(f.abs().max().item()) > 0.0, f"all-zero in {msg}"


def _make_block_fp8_weight(n: int, k: int, *, gen, device, scale_factor: float = 0.25):
    import torch

    w_bf16 = (torch.randn((n, k), generator=gen) * scale_factor).bfloat16().to(device)
    nb, kb = (n + 127) // 128, k // 128
    w_pad = torch.zeros((nb * 128, k), dtype=torch.float32, device=device)
    w_pad[:n] = w_bf16.float()
    blocks = w_pad.view(nb, 128, kb, 128)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4)
    scale = (amax / 448.0).contiguous()
    w_fp8 = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).view(nb * 128, k)[:n].contiguous()
    return w_bf16, w_fp8, scale


def _make_row_fp8_weight(n: int, k: int, *, gen, device):
    import torch

    w_bf16 = (torch.randn((n, k), generator=gen) * 0.25).bfloat16().to(device)
    blocks = w_bf16.float().view(n, k // 128, 128)
    amax = blocks.abs().amax(dim=2).clamp_min(1e-4)
    scale = (amax / 448.0).contiguous()
    w_fp8 = (blocks / scale[:, :, None]).to(torch.float8_e4m3fn).view(n, k).contiguous()
    return w_fp8, scale


def _make_seq_plan(counts: list[int], slot_ids: list[int], device):
    import torch

    slots, seq_first = [], []
    for cnt, slot in zip(counts, slot_ids):
        first = len(slots)
        slots.extend([slot] * cnt)
        seq_first.extend([first] * cnt)
    return (
        torch.tensor(slots, dtype=torch.int32, device=device),
        torch.tensor(seq_first, dtype=torch.int32, device=device),
    )


def _split_counts(live: int) -> tuple[list[int], list[int]]:
    if live == 0:
        return [], []
    if live == 1:
        return [1], [0]
    if live <= 3:
        return [live - 1, 1], [0, 1]
    a = live // 3
    b = 1
    c = live - a - b
    return [a, b, c], [0, -1, 1]  # exercises multi-sequence + active -1 slot skip


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_qwen4moe_add_post_norm_then_hc_normed_match_add_then_hc_post_pre_gpu():
    """#552 stage 3 (c1): add_post_norm + hc_normed reproduce add + hc_post_pre bit for bit (delta,
    residual_out, inject, y) at decode (64/128) and prefill extents; live twins write live rows only."""
    import torch
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd import qwen4moe_core as mc

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(55204)
    h, n, c = g.hidden, g.hc_count, g.hc_width
    prog = {name: mc.compile_qwen4moe_core(f"qwen4moe_{name}") for name in ("add", "hc_post_pre", "add_post_norm", "hc_normed")}
    live_prog = {name: mc.compile_qwen4moe_core(f"qwen4moe_{name}", live_rows=True) for name in ("add_post_norm", "hc_normed")}
    di_rows = int(prog["hc_post_pre"].operands[4].shape.strip("[]").split(",")[0])
    norm = (torch.randn((c,), generator=gen) * 0.1).bfloat16().to(dev)
    w_di = (torch.randn((di_rows, c), generator=gen) * 0.02).bfloat16().to(dev)
    w_up = (torch.randn((c, g.hc_lowrank), generator=gen) * 0.05).bfloat16().to(dev)
    big = 300
    a_all = (torch.randn((big, h), generator=gen) * 0.5).bfloat16().to(dev)
    b_all = (torch.randn((big, h), generator=gen) * 0.5).bfloat16().to(dev)
    s_all = (torch.randn((big, n, h), generator=gen)).bfloat16().to(dev)
    inj_all = (torch.rand((big, n), generator=gen) * 2).bfloat16().to(dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def scratch(program, rows):
        return torch.empty((program.scratch_bytes(rows)["scratch"],), dtype=torch.uint8, device=dev)

    def reference(rows):
        delta = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
        prog["add"].launch(a_all[:rows], b_all[:rows], delta, scalars=(rows,))
        inject, s_out = inj_all[:rows].clone(), torch.empty((rows, n, h), dtype=torch.bfloat16, device=dev)
        y = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
        prog["hc_post_pre"].launch(delta, s_all[:rows], inject, norm, w_di, w_up, s_out, y,
                                   scratch(prog["hc_post_pre"], rows), scalars=(rows,))
        torch.cuda.synchronize()
        return delta, s_out, inject, y

    def fused(rows, bucket=None, live=None):
        m = rows if bucket is None else bucket
        nan = float("nan")
        delta = torch.full((m, h), nan, dtype=torch.bfloat16, device=dev)
        s_out = torch.full((m, n, h), nan, dtype=torch.bfloat16, device=dev)
        normed = torch.full((m, n, h), nan, dtype=torch.bfloat16, device=dev)
        y = torch.full((m, h), nan, dtype=torch.bfloat16, device=dev)
        inject = inj_all[:m].clone()
        if bucket is None:
            prog["add_post_norm"].launch(a_all[:m], b_all[:m], s_all[:m], inject, norm, delta, s_out, normed, scalars=(m,))
            prog["hc_normed"].launch(normed, inject, w_di, w_up, y, scratch(prog["hc_normed"], m), scalars=(m,))
        else:
            d_live.fill_(live)
            live_prog["add_post_norm"].launch(a_all[:m], b_all[:m], s_all[:m], inject, norm, delta, s_out, normed,
                                              d_live, scalars=(m,))
            live_prog["hc_normed"].launch(normed, inject, w_di, w_up, y, scratch(live_prog["hc_normed"], m), d_live,
                                          scalars=(m,))
        torch.cuda.synchronize()
        return delta, s_out, inject, y

    labels = ("delta", "residual_out", "inject", "y")
    for rows in (1, 7, 64, 128, big):
        for label, got, want in zip(labels, fused(rows), reference(rows), strict=True):
            _assert_bits_eq(got, want, f"qwen4moe c1 {label} rows={rows}")
    for bucket in (64, 128):
        for live in (0, 1, 13, bucket):
            got = fused(None, bucket, live)
            if live:
                for label, g_t, want in zip(labels, got, reference(live), strict=True):
                    _assert_bits_eq(g_t[:live], want, f"qwen4moe c1 live {label} b={bucket} l={live}")
            for label, g_t in zip(("delta", "residual_out", "y"), (got[0], got[1], got[3]), strict=True):
                assert torch.isnan(g_t[live:].float()).all(), f"c1 {label} past live rows b={bucket} l={live}"


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_qwen4moe_router_partials_fold_to_router_scores_gpu():
    """#552 stage 3: router_partials is router_scores before FoldScores. Folding its FP32 parts in
    increasing order and rounding once to BF16 gives router_scores' logits bit for bit, at decode
    (64/128) and prefill extents; its live twin writes the same parts for live rows and none past them."""
    import torch
    from b12x.integration.cuteafd._common import QWEN4_MOE as g
    from b12x.integration.cuteafd import qwen4moe_core as mc

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(55203)
    p_sc = mc.compile_qwen4moe_core("qwen4moe_router_scores")
    p_pa = mc.compile_qwen4moe_core("qwen4moe_router_partials")
    p_pl = mc.compile_qwen4moe_core("qwen4moe_router_partials", live_rows=True)
    splits, e, h = p_pa.geometry["splits"], g.routed_experts, g.hidden
    assert splits == p_sc.geometry["splits"] == 4
    w = (torch.randn((e, h), generator=gen) * 0.2).bfloat16().to(dev)
    x_all = (torch.randn((300, h), generator=gen) * 0.5).bfloat16().to(dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def scratch(rows, program=p_pa):
        return torch.full((program.scratch_bytes(rows)["scratch"] // 4,), float("nan"), dtype=torch.float32, device=dev)

    def fold(parts, rows):
        view = parts[: splits * rows * e].view(splits, rows, e)
        acc = view[0].clone()
        for part in range(1, splits):
            acc = acc + view[part]
        return acc.bfloat16().float()

    for rows in (1, 7, 64, 128, 300):
        x = x_all[:rows].contiguous()
        parts = scratch(rows)
        p_pa.launch(x, w, parts.view(torch.uint8), scalars=(rows,))
        logits = torch.empty((rows, e), dtype=torch.float32, device=dev)
        p_sc.launch(x, w, logits, scratch(rows).view(torch.uint8), scalars=(rows,))
        torch.cuda.synchronize()
        _assert_bits_eq(fold(parts, rows), logits, f"qwen4moe partials fold rows={rows}")
        _assert_finite_nonzero(logits, "qwen4moe router logits")
    for bucket in (64, 128):
        for live in (0, 1, 13, bucket):
            x_in = x_all[:bucket].clone()
            x_in[live:].fill_(float("nan"))
            d_live.fill_(live)
            parts = scratch(bucket, p_pl)
            p_pl.launch(x_in, w, parts.view(torch.uint8), d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            view = parts[: splits * bucket * e].view(splits, bucket, e)
            assert torch.isnan(view[:, live:]).all(), f"partials past live rows b={bucket} l={live}"
            if live:
                ref = scratch(bucket)
                p_pa.launch(x_all[:bucket].contiguous(), w, ref.view(torch.uint8), scalars=(bucket,))
                torch.cuda.synchronize()
                ref_view = ref[: splits * bucket * e].view(splits, bucket, e)
                _assert_bits_eq(view[:, :live], ref_view[:, :live], f"qwen4moe live partials b={bucket} l={live}")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("family", ["qwen4", "qwen4moe"])
def test_qwen4_core_live_rows_gpu_bitwise(family: str):
    """GPU oracle: hc_pre, hc_post_pre, hc_post, head, mtp_feedback, router_scores, shared, add, head_fp8, expert_input_quant."""
    import torch
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
    from b12x.integration.cuteafd import qwen4

    dev = torch.device("cuda")
    g = QWEN38_FLASH_NEXT if family == "qwen4" else QWEN4_MOE
    gen = torch.Generator(device="cpu").manual_seed(35001 + (0 if family == "qwen4" else 100))
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    h, n, c, r = g.hidden, g.hc_count, g.hc_width, g.hc_lowrank

    # 1. hc_pre, hc_post_pre, hc_post, head
    p_pre_e, p_pre_l = qwen4.compile_qwen4_hc_pre_aot(g), qwen4.compile_qwen4_hc_pre_aot(g, live_rows=True)
    p_pp_e, p_pp_l = qwen4.compile_qwen4_hc_post_pre_aot(g), qwen4.compile_qwen4_hc_post_pre_aot(g, live_rows=True)
    p_post_e, p_post_l = qwen4.compile_qwen4_hc_post_aot(g), qwen4.compile_qwen4_hc_post_aot(g, live_rows=True)
    p_head_e, p_head_l = qwen4.compile_qwen4_head_aot(g), qwen4.compile_qwen4_head_aot(g, live_rows=True)

    streams_clean = (torch.randn((64, n, h), generator=gen) * 0.5).bfloat16().to(dev)
    x_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    inj_clean = (torch.randn((64, n), generator=gen) * 0.5).bfloat16().to(dev)
    norm_w = (torch.randn((c,), generator=gen) * 0.2).bfloat16().to(dev)
    w_di = (torch.randn((r + n, c), generator=gen) * 0.05).bfloat16().to(dev)
    w_down = w_di[:r].contiguous()
    w_up = (torch.randn((c, r), generator=gen) * 0.05).bfloat16().to(dev)
    hc_scratch = torch.empty((p_pre_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    hc_scratch_ref = torch.empty_like(hc_scratch)

    for bucket in (4, 16, 64):
        for live in [lv for lv in (0, 1, 3, 4, 7, 16, 31, 64) if lv <= bucket]:
            st_in = streams_clean[:bucket].clone()
            x_in = x_clean[:bucket].clone()
            inj_in = inj_clean[:bucket].clone()
            if live < bucket:
                st_in[live:].fill_(float("nan"))
                x_in[live:].fill_(float("nan"))
                inj_in[live:].fill_(float("nan"))
            d_live.fill_(live)

            # hc_pre
            y_l = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            inj_l = torch.full((bucket, n), float("nan"), dtype=torch.bfloat16, device=dev)
            p_pre_l.launch(st_in, norm_w, w_di, w_up, y_l, inj_l, hc_scratch, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                y_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                inj_r = torch.empty((live, n), dtype=torch.bfloat16, device=dev)
                p_pre_e.launch(streams_clean[:live], norm_w, w_di, w_up, y_r, inj_r, hc_scratch_ref, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_eq(y_l[:live], y_r, f"{family} hc_pre y b={bucket} l={live}")
                _assert_bits_eq(inj_l[:live], inj_r, f"{family} hc_pre inj b={bucket} l={live}")
                _assert_finite_nonzero(y_l[:live], f"{family} hc_pre")
            if live < bucket:
                assert torch.isnan(y_l[live:].float()).all()
                assert torch.isnan(inj_l[live:].float()).all()

            # hc_post_pre (in-place inject)
            inj_pp_l = inj_in.clone()
            res_out_l = torch.full((bucket, n, h), float("nan"), dtype=torch.bfloat16, device=dev)
            y_pp_l = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            p_pp_l.launch(x_in, st_in, inj_pp_l, norm_w, w_di, w_up, res_out_l, y_pp_l, hc_scratch, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                inj_pp_r = inj_clean[:live].clone()
                res_out_r = torch.empty((live, n, h), dtype=torch.bfloat16, device=dev)
                y_pp_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_pp_e.launch(x_clean[:live], streams_clean[:live], inj_pp_r, norm_w, w_di, w_up,
                              res_out_r, y_pp_r, hc_scratch_ref, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_eq(res_out_l[:live], res_out_r, f"{family} hc_post_pre res b={bucket} l={live}")
                _assert_bits_eq(y_pp_l[:live], y_pp_r, f"{family} hc_post_pre y b={bucket} l={live}")
                _assert_bits_eq(inj_pp_l[:live], inj_pp_r, f"{family} hc_post_pre inj b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(res_out_l[live:].float()).all()
                assert torch.isnan(y_pp_l[live:].float()).all()
                assert torch.isnan(inj_pp_l[live:].float()).all()

            # hc_post
            post_l = torch.full((bucket, n, h), float("nan"), dtype=torch.bfloat16, device=dev)
            p_post_l.launch(x_in, st_in, inj_in, post_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                post_r = torch.empty((live, n, h), dtype=torch.bfloat16, device=dev)
                p_post_e.launch(x_clean[:live], streams_clean[:live], inj_clean[:live], post_r, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_eq(post_l[:live], post_r, f"{family} hc_post b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(post_l[live:].float()).all()

            # head
            head_l = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            p_head_l.launch(st_in, norm_w, w_down, w_up, head_l, hc_scratch, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                head_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_head_e.launch(streams_clean[:live], norm_w, w_down, w_up, head_r, hc_scratch_ref, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_eq(head_l[:live], head_r, f"{family} head b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(head_l[live:].float()).all()

    # Clamping (>bucket, negative) + NULL fallback on hc_pre at bucket=16
    for mode, val, expect in (("gt", 99, 16), ("neg", 0xFFFFFFFF, 0), ("null", None, 16)):
        y_l = torch.full((16, h), float("nan"), dtype=torch.bfloat16, device=dev)
        inj_l = torch.full((16, n), float("nan"), dtype=torch.bfloat16, device=dev)
        if val is None:
            _launch_with_null_live(p_pre_l, streams_clean[:16], norm_w, w_di, w_up, y_l, inj_l, hc_scratch, None, scalars=(16,))
        else:
            d_live.fill_(val)
            p_pre_l.launch(streams_clean[:16], norm_w, w_di, w_up, y_l, inj_l, hc_scratch, d_live, scalars=(16,))
        torch.cuda.synchronize()
        if expect == 0:
            assert torch.isnan(y_l.float()).all() and torch.isnan(inj_l.float()).all()
        else:
            y_r = torch.empty((16, h), dtype=torch.bfloat16, device=dev)
            inj_r = torch.empty((16, n), dtype=torch.bfloat16, device=dev)
            p_pre_e.launch(streams_clean[:16], norm_w, w_di, w_up, y_r, inj_r, hc_scratch_ref, scalars=(16,))
            torch.cuda.synchronize()
            _assert_bits_eq(y_l, y_r, f"{family} hc_pre {mode}")
            _assert_bits_eq(inj_l, inj_r, f"{family} hc_pre inj {mode}")

    # 2. mtp_feedback (tests Qwen4ScaleLiveRows crossing 4*live == 16 skinny vs TMA!)
    p_mtp_e = qwen4.compile_qwen4_mtp_feedback_aot(g)
    p_mtp_l = qwen4.compile_qwen4_mtp_feedback_aot(g, live_rows=True)
    src_hidden = (torch.randn((20, n, h), generator=gen) * 0.5).bfloat16().to(dev)
    pick_clean = torch.arange(16, dtype=torch.int32, device=dev)
    embed_clean = (torch.randn((16, h), generator=gen) * 0.2).bfloat16().to(dev)
    norm_h = (torch.randn((c,), generator=gen) * 0.2).bfloat16().to(dev)
    norm_e = (torch.randn((h,), generator=gen) * 0.2).bfloat16().to(dev)
    fc_h = (torch.randn((h, h), generator=gen) * 0.05).bfloat16().to(dev)
    fc_e = (torch.randn((h, h), generator=gen) * 0.05).bfloat16().to(dev)
    mtp_sc_l = torch.empty((p_mtp_l.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
    mtp_sc_r = torch.empty((p_mtp_e.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)

    for live in (0, 1, 3, 4, 5, 7, 16):  # 4*live = 0,4,12,16,20,28,64 crosses skinny/TMA!
        pick_in = pick_clean.clone()
        emb_in = embed_clean.clone()
        if live < 16:
            pick_in[live:].fill_(999_999)
            emb_in[live:].fill_(float("nan"))
        st_l = torch.full((16, n, h), float("nan"), dtype=torch.bfloat16, device=dev)
        de_l = torch.full((16, h), float("nan"), dtype=torch.bfloat16, device=dev)
        in_l = torch.full((16, n), float("nan"), dtype=torch.bfloat16, device=dev)
        d_live.fill_(live)
        p_mtp_l.launch(src_hidden, pick_in, emb_in, norm_h, norm_e, fc_h, fc_e,
                       st_l, de_l, in_l, mtp_sc_l, d_live, scalars=(16,))
        torch.cuda.synchronize()
        if live > 0:
            st_r = torch.empty((live, n, h), dtype=torch.bfloat16, device=dev)
            de_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
            in_r = torch.empty((live, n), dtype=torch.bfloat16, device=dev)
            p_mtp_e.launch(src_hidden, pick_clean[:live], embed_clean[:live], norm_h, norm_e, fc_h, fc_e,
                           st_r, de_r, in_r, mtp_sc_r, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bits_eq(st_l[:live], st_r, f"{family} mtp streams l={live}")
            _assert_bits_eq(de_l[:live], de_r, f"{family} mtp delta l={live}")
            _assert_bits_eq(in_l[:live], in_r, f"{family} mtp inject l={live}")
            _assert_finite_nonzero(st_l[:live], f"{family} mtp streams")
        if live < 16:
            assert torch.isnan(st_l[live:].float()).all()
            assert torch.isnan(de_l[live:].float()).all()
            assert torch.isnan(in_l[live:].float()).all()

    # NULL fallback on mtp_feedback
    st_null = torch.full((16, n, h), float("nan"), dtype=torch.bfloat16, device=dev)
    de_null = torch.full((16, h), float("nan"), dtype=torch.bfloat16, device=dev)
    in_null = torch.full((16, n), float("nan"), dtype=torch.bfloat16, device=dev)
    _launch_with_null_live(p_mtp_l, src_hidden, pick_clean, embed_clean, norm_h, norm_e, fc_h, fc_e,
                           st_null, de_null, in_null, mtp_sc_l, None, scalars=(16,))
    st_r = torch.empty((16, n, h), dtype=torch.bfloat16, device=dev)
    de_r = torch.empty((16, h), dtype=torch.bfloat16, device=dev)
    in_r = torch.empty((16, n), dtype=torch.bfloat16, device=dev)
    p_mtp_e.launch(src_hidden, pick_clean, embed_clean, norm_h, norm_e, fc_h, fc_e,
                   st_r, de_r, in_r, mtp_sc_r, scalars=(16,))
    torch.cuda.synchronize()
    _assert_bits_eq(st_null, st_r, f"{family} mtp null streams")
    _assert_bits_eq(de_null, de_r, f"{family} mtp null delta")

    # 3. router_scores, shared, add
    p_rtr_e = qwen4.compile_qwen4_router_scores_aot(g)
    p_rtr_l = qwen4.compile_qwen4_router_scores_aot(g, live_rows=True)
    w_rtr = (torch.randn((g.routed_experts, h), generator=gen) * 0.2).bfloat16().to(dev)
    # Qwen4 MoE's split-K router folds FP32 partials from a scratch operand; Flash Next's has none.
    rtr_sc = tuple(torch.empty((p_rtr_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
                   for _ in p_rtr_l.scratch)
    rtr_sc_r = tuple(torch.empty_like(t) for t in rtr_sc)

    p_sh_e = qwen4.compile_qwen4_shared_aot(g)
    p_sh_l = qwen4.compile_qwen4_shared_aot(g, live_rows=True)
    sh_rows = qwen4._shared_rows(g)
    w_gu = (torch.randn((sh_rows, h), generator=gen) * 0.05).bfloat16().to(dev)
    w_dn = (torch.randn((h, g.shared_inter), generator=gen) * 0.05).bfloat16().to(dev)
    sh_sc = torch.empty((p_sh_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    sh_sc_r = torch.empty_like(sh_sc)

    p_add_e = qwen4.compile_qwen4_add_aot(g)
    p_add_l = qwen4.compile_qwen4_add_aot(g, live_rows=True)
    b_clean = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)

    for bucket in (4, 16, 64):
        for live in [lv for lv in (0, 1, 3, 7, 16, 64) if lv <= bucket]:
            x_in = x_clean[:bucket].clone()
            b_in = b_clean[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
                b_in[live:].fill_(float("nan"))
            d_live.fill_(live)

            r_l = torch.full((bucket, g.routed_experts), float("nan"), dtype=torch.float32, device=dev)
            p_rtr_l.launch(x_in, w_rtr, r_l, *rtr_sc, d_live, scalars=(bucket,))
            s_l = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            p_sh_l.launch(x_in, w_gu, w_dn, s_l, sh_sc, d_live, scalars=(bucket,))
            a_l = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            p_add_l.launch(x_in, b_in, a_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                r_r = torch.empty((live, g.routed_experts), dtype=torch.float32, device=dev)
                p_rtr_e.launch(x_clean[:live], w_rtr, r_r, *rtr_sc_r, scalars=(live,))
                s_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_sh_e.launch(x_clean[:live], w_gu, w_dn, s_r, sh_sc_r, scalars=(live,))
                a_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_add_e.launch(x_clean[:live], b_clean[:live], a_r, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_eq(r_l[:live], r_r, f"{family} router b={bucket} l={live}")
                _assert_bits_eq(s_l[:live], s_r, f"{family} shared b={bucket} l={live}")
                _assert_bits_eq(a_l[:live], a_r, f"{family} add b={bucket} l={live}")
                _assert_finite_nonzero(r_l[:live], f"{family} router")
                _assert_finite_nonzero(s_l[:live], f"{family} shared")
            if live < bucket:
                assert torch.isnan(r_l[live:]).all()
                assert torch.isnan(s_l[live:].float()).all()
                assert torch.isnan(a_l[live:].float()).all()

    # 4. FlashNext-only: head_fp8 & expert_input_quant
    if family == "qwen4":
        p_hf_e = qwen4.compile_qwen4_head_fp8_aot(g)
        p_hf_l = qwen4.compile_qwen4_head_fp8_aot(g, live_rows=True)
        w_hf, s_hf = _make_row_fp8_weight(g.vocab, h, gen=gen, device=dev)
        for live in (0, 1, 3, 7, 16, 64):
            x_in = x_clean.clone()
            if live < 64:
                x_in[live:].fill_(float("nan"))
            out_l = torch.full((64, g.vocab), float("nan"), dtype=torch.float32, device=dev)
            d_live.fill_(live)
            p_hf_l.launch(x_in, w_hf, s_hf, out_l, d_live, scalars=(64,))
            torch.cuda.synchronize()
            if live > 0:
                out_r = torch.empty((live, g.vocab), dtype=torch.float32, device=dev)
                p_hf_e.launch(x_clean[:live], w_hf, s_hf, out_r, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_eq(out_l[:live], out_r, f"head_fp8 l={live}")
                _assert_finite_nonzero(out_l[:live], "head_fp8")
            if live < 64:
                assert torch.isnan(out_l[live:]).all()
        del w_hf, s_hf, out_l
        torch.cuda.empty_cache()

        p_eq_e = qwen4.compile_qwen4_expert_input_quant_aot(g)
        p_eq_l = qwen4.compile_qwen4_expert_input_quant_aot(g, live_rows=True)
        row_bytes = h + h // 32
        dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)
        for bucket in (4, 16, 64):
            for live in [lv for lv in (0, 1, 3, 7, 16, 64) if lv <= bucket]:
                x_in = x_clean[:bucket].clone()
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                wire_l = torch.full((bucket, row_bytes), 0xA5, dtype=torch.uint8, device=dev)
                d_live.fill_(live)
                p_eq_l.launch(x_in, wire_l, wire_l[:, h:], dummy_mma, d_live, scalars=(bucket, bucket))
                torch.cuda.synchronize()
                if live > 0:
                    wire_r = torch.zeros((live, row_bytes), dtype=torch.uint8, device=dev)
                    p_eq_e.launch(x_clean[:live], wire_r, wire_r[:, h:], dummy_mma, scalars=(live, live))
                    torch.cuda.synchronize()
                    assert torch.equal(wire_l[:live], wire_r), f"expert_input_quant b={bucket} l={live}"
                if live < bucket:
                    assert (wire_l[live:] == 0xA5).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("family,fp8", [("qwen4", False), ("qwen4", True), ("qwen4moe", True)])
def test_qwen4_ple_live_rows_gpu_bitwise(family: str, fp8: bool):
    """GPU oracle: qwen4_ple_bf16, qwen4_ple_fp8, qwen4moe_ple_fp8 (spec=0 and spec=1, multi-seq, -1 skip, poisoned tail)."""
    import torch
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
    from b12x.integration.cuteafd import qwen4

    dev = torch.device("cuda")
    g = QWEN38_FLASH_NEXT if family == "qwen4" else QWEN4_MOE
    gen = torch.Generator(device="cpu").manual_seed(35020 + int(fp8) + (10 if family == "qwen4moe" else 0))
    p_e = qwen4.compile_qwen4_ple_aot(g, fp8=fp8, live_rows=False)
    p_l = qwen4.compile_qwen4_ple_aot(g, fp8=fp8, live_rows=True)
    c, h, n = g.hc_width, g.hidden, g.hc_count
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    table_bf = (torch.randn((128, g.ple_row_dim), generator=gen) * 0.3).bfloat16().to(dev)
    table = table_bf.float().clamp(-400, 400).to(torch.float8_e4m3fn) if fp8 else table_bf
    scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    w_kv = (torch.randn((c + h, g.ple_dim), generator=gen) * 0.05).bfloat16().to(dev)
    norms = [(torch.randn((c,), generator=gen) * 0.2).bfloat16().to(dev) for _ in range(3)]
    conv_w = (torch.randn((c, g.ple_conv), generator=gen) * 0.3).to(dev)
    state0 = (torch.randn((4, g.ple_state_rows, c), generator=gen) * 0.3).bfloat16().to(dev)
    streams0 = (torch.randn((32, n, h), generator=gen) * 0.5).bfloat16().to(dev)
    ids0 = torch.randint(0, 128, (32, g.ple_rows), generator=gen, dtype=torch.int64).to(dev)
    sc_l = torch.empty((p_l.scratch_bytes(32)["scratch"],), dtype=torch.uint8, device=dev)
    sc_r = torch.empty_like(sc_l)

    for spec in (0, 1):
        for bucket in (4, 16, 32):
            for live in [lv for lv in (0, 1, 3, 5, 16, 32) if lv <= bucket]:
                counts, slot_ids = _split_counts(live)
                sl_live, sf_live = _make_seq_plan(counts, slot_ids, dev)
                st_in = streams0[:bucket].clone()
                ids_in = ids0[:bucket].clone()
                sl_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
                sf_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
                if live > 0:
                    sl_in[:live] = sl_live
                    sf_in[:live] = sf_live
                if live < bucket:
                    st_in[live:].fill_(float("nan"))
                    ids_in[live:].fill_(999_999_999)
                    for r_idx in range(live, bucket):
                        # Alternate real unreferenced slot 2 (must stay untouched!) and OOB slot 999_999_999!
                        sl_in[r_idx] = 2 if (r_idx % 2 == 0) else 999_999_999
                        sf_in[r_idx] = 999_999_999
                state_l = state0.clone()
                replay_l = torch.full((64, c), float("nan"), dtype=torch.bfloat16, device=dev)
                d_live.fill_(live)
                p_l.launch(st_in, ids_in, table, scale, w_kv, *norms, conv_w, state_l, sl_in, sf_in,
                           replay_l, sc_l, d_live, scalars=(bucket, spec))
                torch.cuda.synchronize()
                if live > 0:
                    st_r = streams0[:live].clone()
                    state_r = state0.clone()
                    replay_r = torch.full((64, c), float("nan"), dtype=torch.bfloat16, device=dev)
                    p_e.launch(st_r, ids0[:live], table, scale, w_kv, *norms, conv_w, state_r, sl_live, sf_live,
                               replay_r, sc_r, scalars=(live, spec))
                    torch.cuda.synchronize()
                    _assert_bits_eq(st_in[:live], st_r, f"{family} ple fp8={fp8} spec={spec} b={bucket} l={live}")
                    _assert_bits_eq(state_l, state_r, f"{family} ple state fp8={fp8} spec={spec} b={bucket} l={live}")
                    if spec == 1:
                        _assert_bits_eq(replay_l[:live], replay_r[:live], f"{family} ple replay l={live}")
                        _assert_bits_eq(state_l, state0, f"{family} ple spec=1 mutated state")
                else:
                    _assert_bits_eq(state_l, state0, f"{family} ple l=0 mutated state")
                if live < bucket:
                    assert torch.isnan(st_in[live:].float()).all()
                    _assert_bits_eq(state_l[2], state0[2], f"{family} ple padded row corrupted slot 2!")
                    if spec == 1:
                        assert torch.isnan(replay_l[live:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize(
    "family,mode,max_rows",
    [
        ("qwen4", "bf16", 64),
        ("qwen4", "bf16", 128),
        ("qwen4", "fp8", 64),
        ("qwen4", "w8", 64),
        ("qwen4", "w8", 128),
        ("qwen4moe", "bf16", 64),
        ("qwen4moe", "bf16", 128),
    ],
)
def test_qwen4_gdn_live_rows_gpu_bitwise(family: str, mode: str, max_rows: int):
    """GPU oracle: qwen4_gdn (BF16/FP8/W8, m64/m128) & qwen4moe_gdn (m64/m128), spec=0/1, poisoned tail, clamping."""
    import torch
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
    from b12x.integration.cuteafd import qwen4_gdn as gdn

    dev = torch.device("cuda")
    g = QWEN38_FLASH_NEXT if family == "qwen4" else QWEN4_MOE
    gen = torch.Generator(device="cpu").manual_seed(35040 + max_rows + hash((family, mode)) % 97)
    kw = {"max_rows": max_rows}
    if mode == "fp8":
        kw["fp8"] = True
    elif mode == "w8":
        kw["fp8_only"] = "decode"
    elif max_rows == 128:
        kw["decode"] = True
    p_e = gdn.compile_qwen4_gdn_aot(g, **kw, live_rows=False)
    p_l = gdn.compile_qwen4_gdn_aot(g, **kw, live_rows=True)

    h, c, v, p, vh = g.hidden, g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width, g.gdn_value_heads
    i_bf, i8, i_s = _make_block_fp8_weight(p, h, gen=gen, device=dev)
    o_bf, o8, o_s = _make_block_fp8_weight(h, v, gen=gen, device=dev)
    conv_w = (torch.randn((c, 4), generator=gen) * 0.3).to(dev)
    a_log = (torch.randn((vh,), generator=gen) * 0.5).to(dev)
    dt_bias = (torch.randn((vh,), generator=gen) * 0.5).to(dev)
    norm_w = (1.0 + 0.1 * torch.randn((g.gdn_head_dim,), generator=gen)).bfloat16().to(dev)

    w_in_ops = (i_bf,) if mode == "bf16" else ((i_bf, i8, i_s) if mode == "fp8" else (i8, i_s))
    w_out_ops = (o_bf,) if mode == "bf16" else ((o_bf, o8, o_s) if mode == "fp8" else (o8, o_s))

    x0 = (torch.randn((max_rows, h), generator=gen) * 0.5).bfloat16().to(dev)
    conv0 = (torch.randn((4, 3, c), generator=gen) * 0.3).bfloat16().to(dev)
    state0 = (torch.randn((4, vh, 128, 128), generator=gen) * 0.05).to(dev)
    replay_words = p_l.geometry["replay_bytes"] // 4
    sc_l = torch.empty((p_l.scratch_bytes(max_rows)["scratch"],), dtype=torch.uint8, device=dev)
    sc_r = torch.empty_like(sc_l)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    buckets = (16, 64) if max_rows == 64 else (128,)
    live_vals = (0, 1, 3, 7, 16, 64) if max_rows == 64 else (0, 1, 17, 65, 128)
    for spec in (0, 1):
        for bucket in buckets:
            for live in [lv for lv in live_vals if lv <= bucket]:
                counts, slot_ids = _split_counts(live)
                sl_live, sf_live = _make_seq_plan(counts, slot_ids, dev)
                x_in = x0[:bucket].clone()
                sl_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
                sf_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
                if live > 0:
                    sl_in[:live] = sl_live
                    sf_in[:live] = sf_live
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                    for r_idx in range(live, bucket):
                        sl_in[r_idx] = 2 if (r_idx % 2 == 0) else 999_999_999
                        sf_in[r_idx] = 999_999_999
                conv_l, state_l = conv0.clone(), state0.clone()
                out_l = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                replay_l = torch.full((replay_words,), float("nan"), dtype=torch.float32, device=dev)
                d_live.fill_(live)
                p_l.launch(x_in, *w_in_ops, conv_w, a_log, dt_bias, norm_w, *w_out_ops,
                           conv_l, state_l, sl_in, sf_in, out_l, replay_l, sc_l, d_live, scalars=(bucket, spec))
                torch.cuda.synchronize()
                if live > 0:
                    conv_r, state_r = conv0.clone(), state0.clone()
                    out_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    replay_r = torch.full((replay_words,), float("nan"), dtype=torch.float32, device=dev)
                    p_e.launch(x0[:live], *w_in_ops, conv_w, a_log, dt_bias, norm_w, *w_out_ops,
                               conv_r, state_r, sl_live, sf_live, out_r, replay_r, sc_r, scalars=(live, spec))
                    torch.cuda.synchronize()
                    _assert_bits_eq(out_l[:live], out_r, f"{family} gdn {mode} m{max_rows} s={spec} b={bucket} l={live}")
                    _assert_bits_eq(conv_l, conv_r, f"{family} gdn conv {mode} l={live}")
                    _assert_bits_eq(state_l, state_r, f"{family} gdn state {mode} l={live}")
                    _assert_finite_nonzero(out_l[:live], f"{family} gdn {mode}")
                    if spec == 1:
                        _assert_bits_eq(conv_l, conv0)
                        _assert_bits_eq(state_l, state0)
                else:
                    _assert_bits_eq(conv_l, conv0)
                    _assert_bits_eq(state_l, state0)
                if live < bucket:
                    assert torch.isnan(out_l[live:].float()).all()
                    _assert_bits_eq(conv_l[2], conv0[2], "padded row corrupted GDN conv slot 2")
                    _assert_bits_eq(state_l[2], state0[2], "padded row corrupted GDN recurrent slot 2")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("family", ["qwen4", "qwen4moe"])
def test_qwen4_attention_live_rows_gpu_bitwise(family: str):
    """GPU oracle: all 7 qwen4_attention compilers across FlashNext & Qwen4-MoE (all KV formats, plan_rows, rows_per_cta)."""
    import torch
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
    from b12x.integration.cuteafd import qwen4_attention as attn

    dev = torch.device("cuda")
    g = QWEN38_FLASH_NEXT if family == "qwen4" else QWEN4_MOE
    gen = torch.Generator(device="cpu").manual_seed(35060 + (0 if family == "qwen4" else 100))
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    h, n, d, ih, idim = g.hidden, g.heads, g.head_dim, g.index_heads, g.index_head_dim
    x0 = (torch.randn((64, h), generator=gen) * 0.5).bfloat16().to(dev)
    w_in_bf, w_in_8, w_in_s = _make_block_fp8_weight(g.attn_in_width, h, gen=gen, device=dev)
    w_o_bf, w_o_8, w_o_s = _make_block_fp8_weight(h, n * d, gen=gen, device=dev)
    q_norm = (torch.randn((d,), generator=gen) * 0.1).bfloat16().to(dev)
    k_norm = (torch.randn((d,), generator=gen) * 0.1).bfloat16().to(dev)
    iq_norm = (torch.randn((idim,), generator=gen) * 0.1).bfloat16().to(dev)
    ik_norm = (torch.randn((idim,), generator=gen) * 0.1).bfloat16().to(dev)

    # 1. attn_projection & attn_o (BF16; plus FP8 & W8 on FlashNext)
    variants = ("bf16", "fp8", "w8") if family == "qwen4" else ("bf16",)
    attn_in0 = (torch.randn((64, n * d), generator=gen) * 0.5).bfloat16().to(dev)
    gate_in0 = (torch.randn((64, n * d), generator=gen) * 0.5).bfloat16().to(dev)
    for var in variants:
        vkw = {"fp8": True} if var == "fp8" else ({"fp8_only": "decode"} if var == "w8" else {})
        pp_e = attn.compile_qwen4_attn_projection_aot(g, max_rows=64, **vkw, live_rows=False)
        pp_l = attn.compile_qwen4_attn_projection_aot(g, max_rows=64, **vkw, live_rows=True)
        po_e = attn.compile_qwen4_attn_o_aot(g, max_rows=64, **vkw, live_rows=False)
        po_l = attn.compile_qwen4_attn_o_aot(g, max_rows=64, **vkw, live_rows=True)
        win_ops = (w_in_bf,) if var == "bf16" else ((w_in_bf, w_in_8, w_in_s) if var == "fp8" else (w_in_8, w_in_s))
        wo_ops = (w_o_bf,) if var == "bf16" else ((w_o_bf, w_o_8, w_o_s) if var == "fp8" else (w_o_8, w_o_s))
        o_sc_l = torch.empty((po_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
        o_sc_r = torch.empty_like(o_sc_l)
        for bucket in (4, 16, 64):
            for live in [lv for lv in (0, 1, 3, 7, 16, 64) if lv <= bucket]:
                x_in = x0[:bucket].clone()
                at_in = attn_in0[:bucket].clone()
                ga_in = gate_in0[:bucket].clone()
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                    at_in[live:].fill_(float("nan"))
                    ga_in[live:].fill_(float("nan"))
                d_live.fill_(live)
                proj_l = torch.full((pp_l.scratch_bytes(bucket)["scratch"] // 2,), float("nan"),
                                    dtype=torch.bfloat16, device=dev)
                pp_l.launch(x_in, *win_ops, proj_l.view(torch.uint8), d_live, scalars=(bucket,))
                o_l = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                po_l.launch(at_in, ga_in, *wo_ops, o_l, o_sc_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize()
                if live > 0:
                    proj_r = torch.empty((pp_e.scratch_bytes(live)["scratch"] // 2,), dtype=torch.bfloat16, device=dev)
                    pp_e.launch(x0[:live], *win_ops, proj_r.view(torch.uint8), scalars=(live,))
                    o_r = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    po_e.launch(attn_in0[:live], gate_in0[:live], *wo_ops, o_r, o_sc_r, scalars=(live,))
                    torch.cuda.synchronize()
                    _assert_bits_eq(proj_l[: live * g.attn_in_width], proj_r[: live * g.attn_in_width],
                                    f"{family} attn_proj {var} b={bucket} l={live}")
                    _assert_bits_eq(o_l[:live], o_r, f"{family} attn_o {var} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(proj_l[live * g.attn_in_width : bucket * g.attn_in_width].float()).all()
                    assert torch.isnan(o_l[live:].float()).all()

    # 2. attn_post (all KV formats) + attn_producer (FlashNext BF16/FP8/W8)
    kv_fmts = ("bf16", "fp8", "i8", "i8:i4", "i4") if family == "qwen4" else ("bf16", "fp8", "i8:i4")
    proj0 = (torch.randn((16, g.attn_in_width), generator=gen) * 0.5).bfloat16().to(dev)
    rope0 = torch.arange(16, dtype=torch.int32, device=dev)[:, None].expand(-1, 3).contiguous()
    block_rope0 = ((torch.arange(16, dtype=torch.int32, device=dev) // 4) * 4)[:, None].expand(-1, 3).contiguous()
    kv_slots0 = torch.arange(16, dtype=torch.int64, device=dev) + 64  # page 1, block-aligned
    kv_slots0[4] = -1  # active-row cache skip
    pool_slots0 = torch.tensor([64 + r // 4 if (r % 4 == 3 and r != 4) else -1 for r in range(16)],
                               dtype=torch.int64, device=dev)
    num_pages = 8
    for fmt in kv_fmts:
        ap_e = attn.compile_qwen4_attn_post_aot(g, max_rows=64, kv_format=fmt, live_rows=False)
        ap_l = attn.compile_qwen4_attn_post_aot(g, max_rows=64, kv_format=fmt, live_rows=True)
        rec_b = g.kv_record_bytes(fmt)
        page_b = g.page_rows * rec_b
        for live in (0, 1, 4, 5, 7, 16):
            pr_in = proj0.clone()
            rp_in = rope0.clone()
            brp_in = block_rope0.clone()
            kvs_in = kv_slots0.clone()
            pls_in = pool_slots0.clone()
            if live < 16:
                pr_in[live:].fill_(float("nan"))
                rp_in[live:].fill_(999_999_999)
                brp_in[live:].fill_(999_999_999)
                for r_idx in range(live, 16):
                    kvs_in[r_idx] = (5 * 64 + r_idx) if (r_idx % 2 == 0) else 999_999_999
                    pls_in[r_idx] = (5 * 64 + r_idx) if (r_idx % 2 == 0) else 999_999_999
            kvc_l = torch.full((num_pages, page_b), 0xA5, dtype=torch.uint8, device=dev)
            tk_l = torch.full((num_pages * 64, idim), 0.25, dtype=torch.bfloat16, device=dev)
            ic_l = torch.full((num_pages * 64, idim), float("nan"), dtype=torch.bfloat16, device=dev)
            q_l = torch.full((16, n, d), float("nan"), dtype=torch.bfloat16, device=dev)
            gt_l = torch.full((16, n * d), float("nan"), dtype=torch.bfloat16, device=dev)
            iq_l = torch.full((16, ih, idim), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            ap_l.launch(pr_in, q_norm, k_norm, iq_norm, ik_norm, rp_in, brp_in, kvs_in, pls_in,
                        kvc_l, tk_l, ic_l, q_l, gt_l, iq_l, d_live, scalars=(16,))
            torch.cuda.synchronize()
            if live > 0:
                kvc_r = torch.full((num_pages, page_b), 0xA5, dtype=torch.uint8, device=dev)
                tk_r = torch.full((num_pages * 64, idim), 0.25, dtype=torch.bfloat16, device=dev)
                ic_r = torch.full((num_pages * 64, idim), float("nan"), dtype=torch.bfloat16, device=dev)
                q_r = torch.empty((live, n, d), dtype=torch.bfloat16, device=dev)
                gt_r = torch.empty((live, n * d), dtype=torch.bfloat16, device=dev)
                iq_r = torch.empty((live, ih, idim), dtype=torch.bfloat16, device=dev)
                ap_e.launch(proj0[:live], q_norm, k_norm, iq_norm, ik_norm, rope0[:live], block_rope0[:live],
                            kv_slots0[:live], pool_slots0[:live], kvc_r, tk_r, ic_r, q_r, gt_r, iq_r, scalars=(live,))
                torch.cuda.synchronize()
                assert torch.equal(kvc_l, kvc_r), f"{family} attn_post {fmt} kv_cache l={live}"
                _assert_bits_eq(tk_l, tk_r, f"{family} attn_post {fmt} token_keys l={live}")
                _assert_bits_eq(ic_l, ic_r, f"{family} attn_post {fmt} index_cache l={live}")
                _assert_bits_eq(q_l[:live], q_r, f"{family} attn_post {fmt} query l={live}")
                _assert_bits_eq(gt_l[:live], gt_r, f"{family} attn_post {fmt} gate l={live}")
                _assert_bits_eq(iq_l[:live], iq_r, f"{family} attn_post {fmt} index_q l={live}")
            else:
                assert (kvc_l == 0xA5).all()
                assert torch.isnan(ic_l.float()).all()
            if live < 16:
                assert (kvc_l[5] == 0xA5).all(), "padded row corrupted KV cache page 5!"
                assert torch.isnan(ic_l[5 * 64 : 6 * 64].float()).all(), "padded row corrupted index_cache page 5!"
                assert torch.isnan(q_l[live:].float()).all()
                assert torch.isnan(gt_l[live:].float()).all()
                assert torch.isnan(iq_l[live:].float()).all()

    if family == "qwen4":
        pos0 = torch.arange(16, dtype=torch.int64, device=dev)
        for var in ("bf16", "fp8", "w8"):
            vkw = {"fp8": True} if var == "fp8" else ({"fp8_only": "decode"} if var == "w8" else {})
            prod_e = attn.compile_qwen4_attn_producer_aot(g, max_rows=64, kv_format="fp8", **vkw, live_rows=False)
            prod_l = attn.compile_qwen4_attn_producer_aot(g, max_rows=64, kv_format="fp8", **vkw, live_rows=True)
            win_ops = (w_in_bf,) if var == "bf16" else ((w_in_bf, w_in_8, w_in_s) if var == "fp8" else (w_in_8, w_in_s))
            sc_l = torch.empty((prod_l.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
            sc_r = torch.empty_like(sc_l)
            page_b = g.page_rows * g.kv_record_bytes("fp8")
            for live in (0, 1, 4, 7, 16):
                x_in = x0[:16].clone()
                kvs_in = kv_slots0.clone()
                pls_in = pool_slots0.clone()
                if live < 16:
                    x_in[live:].fill_(float("nan"))
                    kvs_in[live:].fill_(5 * 64 + 1)
                    pls_in[live:].fill_(5 * 64 + 1)
                kvc_l = torch.full((num_pages, page_b), 0xA5, dtype=torch.uint8, device=dev)
                tk_l = torch.full((num_pages * 64, idim), 0.25, dtype=torch.bfloat16, device=dev)
                ic_l = torch.full((num_pages * 64, idim), float("nan"), dtype=torch.bfloat16, device=dev)
                q_l = torch.full((16, n, d), float("nan"), dtype=torch.bfloat16, device=dev)
                gt_l = torch.full((16, n * d), float("nan"), dtype=torch.bfloat16, device=dev)
                iq_l = torch.full((16, ih, idim), float("nan"), dtype=torch.bfloat16, device=dev)
                d_live.fill_(live)
                prod_l.launch(x_in, *win_ops, q_norm, k_norm, iq_norm, ik_norm, pos0, rope0, block_rope0,
                              kvs_in, pls_in, kvc_l, tk_l, ic_l, q_l, gt_l, iq_l, sc_l, d_live, scalars=(16,))
                torch.cuda.synchronize()
                if live > 0:
                    kvc_r = torch.full((num_pages, page_b), 0xA5, dtype=torch.uint8, device=dev)
                    tk_r = torch.full((num_pages * 64, idim), 0.25, dtype=torch.bfloat16, device=dev)
                    ic_r = torch.full((num_pages * 64, idim), float("nan"), dtype=torch.bfloat16, device=dev)
                    q_r = torch.empty((live, n, d), dtype=torch.bfloat16, device=dev)
                    gt_r = torch.empty((live, n * d), dtype=torch.bfloat16, device=dev)
                    iq_r = torch.empty((live, ih, idim), dtype=torch.bfloat16, device=dev)
                    prod_e.launch(x0[:live], *win_ops, q_norm, k_norm, iq_norm, ik_norm, pos0[:live], rope0[:live],
                                  block_rope0[:live], kv_slots0[:live], pool_slots0[:live], kvc_r, tk_r, ic_r,
                                  q_r, gt_r, iq_r, sc_r, scalars=(live,))
                    torch.cuda.synchronize()
                    assert torch.equal(kvc_l, kvc_r), f"producer {var} kvc l={live}"
                    _assert_bits_eq(q_l[:live], q_r, f"producer {var} q l={live}")
                    _assert_bits_eq(gt_l[:live], gt_r, f"producer {var} gate l={live}")
                    _assert_bits_eq(iq_l[:live], iq_r, f"producer {var} iq l={live}")
                if live < 16:
                    assert (kvc_l[5] == 0xA5).all()
                    assert torch.isnan(q_l[live:].float()).all()

    # 3. index_topk & index_expand
    tk_e = attn.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=4096, live_rows=False)
    tk_l = attn.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=4096, live_rows=True)
    ex_e = attn.compile_qwen4_index_expand_aot(g, live_rows=False)
    ex_l = attn.compile_qwen4_index_expand_aot(g, live_rows=True)

    iq0 = (torch.randn((16, ih, idim), generator=gen) * 0.5).bfloat16().to(dev)
    ic_pool = (torch.randn((16 * 64, idim), generator=gen) * 0.5).bfloat16().to(dev)
    pos_long = torch.tensor([2400 + r * 7 for r in range(16)], dtype=torch.int64, device=dev)
    pt_shared = torch.arange(16, dtype=torch.int32, device=dev)
    pt_per_row = torch.stack([torch.roll(pt_shared, shifts=r) for r in range(16)]).contiguous()
    tk_sc_l = torch.empty((tk_l.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
    tk_sc_r = torch.empty_like(tk_sc_l)

    for tstride, pt0 in ((0, pt_shared), (16, pt_per_row)):
        for live in (0, 1, 3, 7, 16):
            iq_in = iq0.clone()
            pos_in = pos_long.clone()
            pt_in = pt0.clone()
            if live < 16:
                iq_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999_999)
                if tstride > 0:
                    pt_in[live:].fill_(999_999_999)
            out_l = torch.full((16, g.index_blocks), -777, dtype=torch.int32, device=dev)
            d_live.fill_(live)
            tk_l.launch(iq_in, pos_in, ic_pool, pt_in, out_l, tk_sc_l, d_live, scalars=(16, tstride))
            torch.cuda.synchronize()
            if live > 0:
                out_r = torch.full((live, g.index_blocks), -777, dtype=torch.int32, device=dev)
                tk_e.launch(iq0[:live], pos_long[:live], ic_pool, pt0[:live] if tstride > 0 else pt0,
                            out_r, tk_sc_r, scalars=(live, tstride))
                torch.cuda.synchronize()
                assert torch.equal(out_l[:live], out_r), f"{family} index_topk stride={tstride} l={live}"
            if live < 16:
                assert (out_l[live:] == -777).all()

    # index_expand mixing dense (<=2051) and sparse (>2051) rows
    pos_mix = torch.tensor([120, 2051, 2400, 17, 2600, 500, 2800, 3000] * 2, dtype=torch.int64, device=dev)
    blk0 = torch.arange(g.index_blocks, dtype=torch.int32, device=dev)[None, :].expand(16, -1).contiguous()
    for live in (0, 1, 3, 7, 16):
        pos_in = pos_mix.clone()
        blk_in = blk0.clone()
        if live < 16:
            pos_in[live:].fill_(999_999_999)
            blk_in[live:].fill_(999_999_999)
        idx_l = torch.full((16, g.sparse_topk), -777, dtype=torch.int32, device=dev)
        len_l = torch.full((16,), -777, dtype=torch.int32, device=dev)
        d_live.fill_(live)
        ex_l.launch(pos_in, blk_in, idx_l, len_l, d_live, scalars=(16,))
        torch.cuda.synchronize()
        if live > 0:
            idx_r = torch.full((live, g.sparse_topk), -777, dtype=torch.int32, device=dev)
            len_r = torch.full((live,), -777, dtype=torch.int32, device=dev)
            ex_e.launch(pos_mix[:live], blk0[:live], idx_r, len_r, scalars=(live,))
            torch.cuda.synchronize()
            assert torch.equal(idx_l[:live], idx_r), f"{family} index_expand idx l={live}"
            assert torch.equal(len_l[:live], len_r), f"{family} index_expand len l={live}"
        if live < 16:
            assert (idx_l[live:] == -777).all() and (len_l[live:] == -777).all()

    # 4. sparse_gqa (all KV formats; plan_rows in (1, 4, 64) on FlashNext; rows_per_cta=4 boundary on Qwen4-MoE)
    q0 = (torch.randn((16, n, d), generator=gen) * 0.5).bfloat16().to(dev)
    pos_gqa = torch.full((16,), 255, dtype=torch.int64, device=dev)
    sel = torch.arange(131, dtype=torch.int32, device=dev) * 2
    sel = sel.clamp_max(255)
    indices0 = torch.full((16, g.sparse_topk), -1, dtype=torch.int32, device=dev)
    indices0[:, :131] = sel[None, :]
    pt_gqa_shared = torch.arange(4, dtype=torch.int32, device=dev)
    pt_gqa_rows = torch.arange(4, dtype=torch.int32, device=dev)[None, :].expand(16, -1).contiguous()

    for fmt in kv_fmts:
        sg_e = attn.compile_qwen4_sparse_gqa_aot(g, max_rows=64, kv_format=fmt, route="decode", live_rows=False)
        sg_l = attn.compile_qwen4_sparse_gqa_aot(g, max_rows=64, kv_format=fmt, route="decode", live_rows=True)
        # Populate valid KV cache bytes via attn_post for exact format validity!
        ap_pop = attn.compile_qwen4_attn_post_aot(g, max_rows=256, kv_format=fmt)
        page_b = g.page_rows * g.kv_record_bytes(fmt)
        kvc = torch.zeros((4, page_b), dtype=torch.uint8, device=dev)
        proj_kv = (torch.randn((256, g.attn_in_width), generator=gen) * 0.4).bfloat16().to(dev)
        rp_kv = torch.arange(256, dtype=torch.int32, device=dev)[:, None].expand(-1, 3).contiguous()
        sl_kv = torch.arange(256, dtype=torch.int64, device=dev)
        pl_kv = torch.full((256,), -1, dtype=torch.int64, device=dev)
        tk_tmp = torch.empty((256, idim), dtype=torch.bfloat16, device=dev)
        ic_tmp = torch.empty((64, idim), dtype=torch.bfloat16, device=dev)
        q_tmp = torch.empty((256, n, d), dtype=torch.bfloat16, device=dev)
        gt_tmp = torch.empty((256, n * d), dtype=torch.bfloat16, device=dev)
        iq_tmp = torch.empty((256, ih, idim), dtype=torch.bfloat16, device=dev)
        ap_pop.launch(proj_kv, q_norm, k_norm, iq_norm, ik_norm, rp_kv, rp_kv, sl_kv, pl_kv,
                      kvc, tk_tmp, ic_tmp, q_tmp, gt_tmp, iq_tmp, scalars=(256,))
        torch.cuda.synchronize()

        sc_l = torch.empty((sg_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
        sc_r = torch.empty_like(sc_l)
        plan_list = (1, 4, 64) if (family == "qwen4" and fmt == "fp8") else (64,)
        live_list = (0, 1, 2, 3, 4, 5, 7, 16) if family == "qwen4moe" else (0, 1, 3, 7, 16)
        for plan_r in plan_list:
            for tstride, pt_src in ((0, pt_gqa_shared), (4, pt_gqa_rows)):
                for live in live_list:
                    q_in = q0.clone()
                    pos_in = pos_gqa.clone()
                    pt_in = pt_src.clone()
                    idx_in = indices0.clone()
                    if live < 16:
                        q_in[live:].fill_(float("nan"))
                        pos_in[live:].fill_(999_999_999)
                        idx_in[live:].fill_(999_999_999)
                        if tstride > 0:
                            pt_in[live:].fill_(999_999_999)
                    out_l = torch.full((16, n * d), float("nan"), dtype=torch.bfloat16, device=dev)
                    d_live.fill_(live)
                    sg_l.launch(q_in, kvc, pos_in, pt_in, idx_in, out_l, sc_l, d_live,
                                scalars=(16, 4, tstride, plan_r))
                    torch.cuda.synchronize()
                    if live > 0:
                        out_r = torch.empty((live, n * d), dtype=torch.bfloat16, device=dev)
                        sg_e.launch(q0[:live], kvc, pos_gqa[:live], pt_src[:live] if tstride > 0 else pt_src,
                                    indices0[:live], out_r, sc_r, scalars=(live, 4, tstride, plan_r))
                        torch.cuda.synchronize()
                        _assert_bits_eq(out_l[:live], out_r,
                                        f"{family} sparse_gqa {fmt} pr={plan_r} ts={tstride} l={live}")
                        _assert_finite_nonzero(out_l[:live], f"{family} sparse_gqa {fmt}")
                    if live < 16:
                        assert torch.isnan(out_l[live:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("units,owned", [(4, 1024), (1, 128)])
def test_qwen4moe_w8a8_live_rows_gpu_bitwise(units: int, owned: int):
    """GPU oracle: qwen4moe_w8a8 routed experts bitwise parity, partial ownership, poisoned tail, clamping & NULL."""
    import torch
    from b12x.integration.cuteafd import qwen4moe_w8a8 as mw

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35080 + owned)
    p_e = mw.compile_qwen4moe_w8a8_aot(max_rows=64, units_per_expert=units, owned_units=owned, live_rows=False)
    p_l = mw.compile_qwen4moe_w8a8_aot(max_rows=64, units_per_expert=units, owned_units=owned, live_rows=True)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    x0 = (torch.randn((64, mw.HIDDEN), generator=gen) * 0.5).bfloat16().to(dev)
    ids0 = torch.stack([torch.randperm(mw.EXPERTS, generator=gen)[: mw.TOP_K] for _ in range(64)]).to(
        dtype=torch.int32, device=dev
    )
    w0 = torch.softmax(torch.randn((64, mw.TOP_K), generator=gen), dim=-1).bfloat16().to(dev)
    n_owned_exp = owned // units
    first_unit = torch.full((mw.EXPERTS,), -1, dtype=torch.int16, device=dev)
    for e in range(n_owned_exp):
        first_unit[e] = e * units

    gate = (torch.randn((owned, 128, mw.HIDDEN), generator=gen) * 0.4).to(torch.float8_e4m3fn).to(dev)
    gate_s = (0.01 + 0.02 * torch.rand((owned, 1, 16), generator=gen)).to(dev)
    up = (torch.randn((owned, 128, mw.HIDDEN), generator=gen) * 0.4).to(torch.float8_e4m3fn).to(dev)
    up_s = (0.01 + 0.02 * torch.rand((owned, 1, 16), generator=gen)).to(dev)
    down = (torch.randn((owned, mw.HIDDEN, 128), generator=gen) * 0.4).to(torch.float8_e4m3fn).to(dev)
    down_s = (0.01 + 0.02 * torch.rand((owned, 16, 1), generator=gen)).to(dev)
    sc_l = torch.empty((p_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    sc_r = torch.empty_like(sc_l)

    for bucket in (4, 16, 64):
        for live in [lv for lv in (0, 1, 3, 4, 7, 16, 64) if lv <= bucket]:
            x_in = x0[:bucket].clone()
            ids_in = ids0[:bucket].clone()
            w_in = w0[:bucket].clone()
            if live < bucket:
                x_in[live:].fill_(float("nan"))
                ids_in[live:].fill_(999_999)
                w_in[live:].fill_(float("nan"))
            out_l = torch.full((bucket, mw.HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live.fill_(live)
            p_l.launch(x_in, ids_in, w_in, first_unit, gate, gate_s, up, up_s, down, down_s,
                       out_l, sc_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                out_r = torch.empty((live, mw.HIDDEN), dtype=torch.bfloat16, device=dev)
                p_e.launch(x0[:live], ids0[:live], w0[:live], first_unit, gate, gate_s, up, up_s, down, down_s,
                           out_r, sc_r, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_eq(out_l[:live], out_r, f"w8a8 u={units} owned={owned} b={bucket} l={live}")
                if units == 4:
                    _assert_finite_nonzero(out_l[:live], f"w8a8 u={units}")
            if live < bucket:
                assert torch.isnan(out_l[live:].float()).all()

    # Clamping (>bucket, negative) & NULL fallback at bucket=16
    for mode, val, expect in (("gt", 99, 16), ("neg", 0xFFFFFFFF, 0), ("null", None, 16)):
        out_l = torch.full((16, mw.HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
        if val is None:
            _launch_with_null_live(p_l, x0[:16], ids0[:16], w0[:16], first_unit, gate, gate_s, up, up_s,
                                   down, down_s, out_l, sc_l, None, scalars=(16,))
        else:
            d_live.fill_(val)
            p_l.launch(x0[:16], ids0[:16], w0[:16], first_unit, gate, gate_s, up, up_s, down, down_s,
                       out_l, sc_l, d_live, scalars=(16,))
        torch.cuda.synchronize()
        if expect == 0:
            assert torch.isnan(out_l.float()).all()
        else:
            out_r = torch.empty((16, mw.HIDDEN), dtype=torch.bfloat16, device=dev)
            p_e.launch(x0[:16], ids0[:16], w0[:16], first_unit, gate, gate_s, up, up_s, down, down_s,
                       out_r, sc_r, scalars=(16,))
            torch.cuda.synchronize()
            _assert_bits_eq(out_l, out_r, f"w8a8 {mode}")


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_qwen_live_rows_big_pid_64bit_gpu():
    """64-bit addressing: live KV pages, index_cache pool pages, GDN recurrent state, and PLE conv_state past 2^31 bytes/elements."""
    import torch
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
    from b12x.integration.cuteafd import qwen4, qwen4_attention as attn, qwen4_gdn as gdn

    dev = torch.device("cuda")
    g = QWEN38_FLASH_NEXT
    gm = QWEN4_MOE
    gen = torch.Generator(device="cpu").manual_seed(35099)
    d_live = torch.tensor([3], dtype=torch.uint32, device=dev)

    # 1. Big-PID KV cache (>2^31 bytes AND >2^31 elements for bf16; >2^31 bytes/elements for fp8) + FlashNext & MoE sparse_gqa
    for fam, gg, fmt in (("qwen4", g, "bf16"), ("qwen4", g, "fp8"), ("qwen4moe", gm, "bf16")):
        rec_b = gg.kv_record_bytes(fmt)
        elem_b = 1 if fmt == "fp8" else 2
        page_elems = gg.page_rows * (rec_b // elem_b)
        page_base = (1 << 31) // page_elems + 1  # crosses 2^31 elements (and >= 2^31 bytes)
        total_pages = page_base + 5
        kvc = torch.empty((total_pages, gg.page_rows * rec_b), dtype=torch.uint8, device=dev)
        kvc[page_base:].fill_(0xA5)
        ap_e = attn.compile_qwen4_attn_post_aot(gg, max_rows=64, kv_format=fmt, live_rows=False)
        ap_l = attn.compile_qwen4_attn_post_aot(gg, max_rows=64, kv_format=fmt, live_rows=True)
        sg_e = attn.compile_qwen4_sparse_gqa_aot(gg, max_rows=64, kv_format=fmt, route="decode", live_rows=False)
        sg_l = attn.compile_qwen4_sparse_gqa_aot(gg, max_rows=64, kv_format=fmt, route="decode", live_rows=True)

        q_norm = (torch.randn((gg.head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
        k_norm = (torch.randn((gg.head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
        iq_norm = (torch.randn((gg.index_head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
        ik_norm = (torch.randn((gg.index_head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
        proj_p = (torch.randn((16, gg.attn_in_width), generator=gen) * 0.5).bfloat16().to(dev)
        proj_p[3:].fill_(float("nan"))
        rp = torch.arange(16, dtype=torch.int32, device=dev)[:, None].expand(-1, 3).contiguous()
        rp[3:].fill_(999_999_999)
        kvs = torch.arange(16, dtype=torch.int64, device=dev) + page_base * gg.page_rows
        kvs[3] = (page_base + 4) * gg.page_rows  # high-pid untouched sentinel page
        kvs[4:].fill_(999_999_999)
        pls = torch.full((16,), -1, dtype=torch.int64, device=dev)
        # token_keys only needs slots up to page_base*64 + 16; keep small with separate big-pid index_cache test below!
        tk_big = torch.empty(((page_base + 1) * gg.page_rows, gg.index_head_dim), dtype=torch.bfloat16, device=dev)
        ic_small = torch.empty((64, gg.index_head_dim), dtype=torch.bfloat16, device=dev)
        q_l = torch.full((16, gg.heads, gg.head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
        gt_l = torch.full((16, gg.heads * gg.head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
        iq_l = torch.full((16, gg.index_heads, gg.index_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)

        ap_l.launch(proj_p, q_norm, k_norm, iq_norm, ik_norm, rp, rp, kvs, pls,
                    kvc, tk_big, ic_small, q_l, gt_l, iq_l, d_live, scalars=(16,))
        torch.cuda.synchronize()
        assert torch.isnan(q_l[3:].float()).all()
        assert (kvc[page_base + 4] == 0xA5).all()

        # Compare sparse_gqa reading the high-pid pages against exact live=3 on a 5-page low-pid copy!
        kvc_low = kvc[page_base : page_base + 5].contiguous()
        pos_q = torch.full((16,), 2, dtype=torch.int64, device=dev)
        pos_q[3:].fill_(999_999_999)
        pt_hi = torch.arange(page_base, page_base + 4, dtype=torch.int32, device=dev)
        pt_lo = torch.arange(0, 4, dtype=torch.int32, device=dev)
        idx = torch.full((16, gg.sparse_topk), -1, dtype=torch.int32, device=dev)
        idx[:3, :3] = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
        idx[3:].fill_(999_999_999)
        out_hi = torch.full((16, gg.heads * gg.head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
        out_lo = torch.empty((3, gg.heads * gg.head_dim), dtype=torch.bfloat16, device=dev)
        sc = torch.empty((sg_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
        sg_l.launch(q_l, kvc, pos_q, pt_hi, idx, out_hi, sc, d_live, scalars=(16, 4, 0, 4))
        sg_e.launch(q_l[:3].contiguous(), kvc_low, pos_q[:3], pt_lo, idx[:3], out_lo, sc, scalars=(3, 4, 0, 4))
        torch.cuda.synchronize()
        _assert_bits_eq(out_hi[:3], out_lo, f"big-pid {fam} {fmt} sparse_gqa")
        _assert_finite_nonzero(out_hi[:3], f"big-pid {fam} {fmt} sparse_gqa")
        assert torch.isnan(out_hi[3:].float()).all()
        del kvc, kvc_low, tk_big
        torch.cuda.empty_cache()

    # 2. Big-PID index_cache (>2^31 bytes AND elements) for attn_post (Qwen4PoolKeys) + index_topk
    pool_page_base = (1 << 31) // (g.page_rows * g.index_head_dim) + 1  # 262145 -> ~4.3 GiB
    ic_big = torch.empty(((pool_page_base + 12) * g.page_rows, g.index_head_dim), dtype=torch.bfloat16, device=dev)
    ic_big[pool_page_base * g.page_rows :].fill_(float("nan"))
    # Verify Qwen4PoolKeys writes block key at pool_slot > 2^31 elements (and padded rows don't touch pool_page_base+11)
    ap_e_pk = attn.compile_qwen4_attn_post_aot(g, max_rows=64, kv_format="bf16", live_rows=False)
    ap_l_pk = attn.compile_qwen4_attn_post_aot(g, max_rows=64, kv_format="bf16", live_rows=True)
    qn_pk = (torch.randn((g.head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    kn_pk = (torch.randn((g.head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    iqn_pk = (torch.randn((g.index_head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    ikn_pk = (torch.randn((g.index_head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    proj_pk = (torch.randn((16, g.attn_in_width), generator=gen) * 0.5).bfloat16().to(dev)
    proj_pk[4:].fill_(float("nan"))
    rp_pk = torch.arange(16, dtype=torch.int32, device=dev)[:, None].expand(-1, 3).contiguous()
    brp_pk = ((torch.arange(16, dtype=torch.int32, device=dev) // 4) * 4)[:, None].expand(-1, 3).contiguous()
    kvs_pk = torch.arange(16, dtype=torch.int64, device=dev)
    kvs_pk[4:].fill_(999_999_999)
    pls_pk = torch.full((16,), -1, dtype=torch.int64, device=dev)
    pls_pk[3] = pool_page_base * g.page_rows
    pls_pk[4] = (pool_page_base + 11) * g.page_rows
    pls_pk[5:].fill_(999_999_999)
    kvc_pk = torch.zeros((2, g.page_rows * g.kv_record_bytes("bf16")), dtype=torch.uint8, device=dev)
    tk_pk = torch.zeros((2 * g.page_rows, g.index_head_dim), dtype=torch.bfloat16, device=dev)
    q_pk = torch.full((16, g.heads, g.head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    gt_pk = torch.full((16, g.heads * g.head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    iq_pk = torch.full((16, g.index_heads, g.index_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    d_live4 = torch.tensor([4], dtype=torch.uint32, device=dev)
    ap_l_pk.launch(proj_pk, qn_pk, kn_pk, iqn_pk, ikn_pk, rp_pk, brp_pk, kvs_pk, pls_pk,
                   kvc_pk, tk_pk, ic_big, q_pk, gt_pk, iq_pk, d_live4, scalars=(16,))
    ic_ref_pk = torch.full((64, g.index_head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
    pls_ref_pk = torch.tensor([-1, -1, -1, 0], dtype=torch.int64, device=dev)
    ap_e_pk.launch(proj_pk[:4].contiguous(), qn_pk, kn_pk, iqn_pk, ikn_pk, rp_pk[:4], brp_pk[:4],
                   kvs_pk[:4], pls_ref_pk, kvc_pk.clone(), tk_pk.clone(), ic_ref_pk,
                   q_pk[:4].clone(), gt_pk[:4].clone(), iq_pk[:4].clone(), scalars=(4,))
    torch.cuda.synchronize()
    _assert_bits_eq(ic_big[pool_page_base * g.page_rows], ic_ref_pk[0], "big-pid Qwen4PoolKeys index_cache")
    assert torch.isnan(ic_big[(pool_page_base + 11) * g.page_rows].float()).all()

    ic_tail = (torch.randn((12 * g.page_rows, g.index_head_dim), generator=gen) * 0.5).bfloat16().to(dev)
    ic_big[pool_page_base * g.page_rows :].copy_(ic_tail)
    tk_e = attn.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=4096, live_rows=False)
    tk_l = attn.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=4096, live_rows=True)
    iq = (torch.randn((16, g.index_heads, g.index_head_dim), generator=gen) * 0.5).bfloat16().to(dev)
    iq[3:].fill_(float("nan"))
    pos = torch.tensor([2400, 2500, 2600] + [999_999_999] * 13, dtype=torch.int64, device=dev)
    pt_hi = torch.arange(pool_page_base, pool_page_base + 12, dtype=torch.int32, device=dev)
    pt_lo = torch.arange(0, 12, dtype=torch.int32, device=dev)
    out_hi = torch.full((16, g.index_blocks), -777, dtype=torch.int32, device=dev)
    out_lo = torch.full((3, g.index_blocks), -777, dtype=torch.int32, device=dev)
    sc = torch.empty((tk_l.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
    tk_l.launch(iq, pos, ic_big, pt_hi, out_hi, sc, d_live, scalars=(16, 0))
    tk_e.launch(iq[:3].contiguous(), pos[:3], ic_tail, pt_lo, out_lo, sc, scalars=(3, 0))
    torch.cuda.synchronize()
    assert torch.equal(out_hi[:3], out_lo), "big-pid index_topk mismatch"
    assert (out_hi[3:] == -777).all()
    del ic_big, ic_tail
    torch.cuda.empty_cache()

    # 3. Big-PID GDN recurrent state (>2^31 bytes -> slot past 2^31 / (48*128*128*4) = 683; use >2^31 elems = 2731 -> 8.2 GiB)
    slot_elems = g.gdn_value_heads * 128 * 128
    big_slot = (1 << 31) // slot_elems + 1  # 2731 -> crosses BOTH 2^31 elements and 2^31 bytes!
    state_big = torch.empty((big_slot + 2, g.gdn_value_heads, 128, 128), dtype=torch.float32, device=dev)
    state_init = (torch.randn((2, g.gdn_value_heads, 128, 128), generator=gen) * 0.05).to(dev)
    state_big[big_slot : big_slot + 2].copy_(state_init)
    conv_big = torch.empty((big_slot + 2, 3, g.gdn_conv_width), dtype=torch.bfloat16, device=dev)
    conv_init = (torch.randn((2, 3, g.gdn_conv_width), generator=gen) * 0.3).bfloat16().to(dev)
    conv_big[big_slot : big_slot + 2].copy_(conv_init)
    pg_e = gdn.compile_qwen4_gdn_aot(g, max_rows=64, live_rows=False)
    pg_l = gdn.compile_qwen4_gdn_aot(g, max_rows=64, live_rows=True)
    w_in = (torch.randn((g.gdn_in_width, g.hidden), generator=gen) * 0.05).bfloat16().to(dev)
    w_out = (torch.randn((g.hidden, g.gdn_value_width), generator=gen) * 0.05).bfloat16().to(dev)
    conv_w = (torch.randn((g.gdn_conv_width, 4), generator=gen) * 0.3).to(dev)
    a_log = (torch.randn((g.gdn_value_heads,), generator=gen) * 0.5).to(dev)
    dt_bias = (torch.randn((g.gdn_value_heads,), generator=gen) * 0.5).to(dev)
    norm_w = (1.0 + 0.1 * torch.randn((128,), generator=gen)).bfloat16().to(dev)
    x = (torch.randn((16, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    x[3:].fill_(float("nan"))
    sl_hi = torch.tensor([big_slot, big_slot, big_slot] + [999_999_999] * 13, dtype=torch.int32, device=dev)
    sf_hi = torch.tensor([0, 0, 0] + [999_999_999] * 13, dtype=torch.int32, device=dev)
    sl_lo = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
    sf_lo = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
    out_hi = torch.full((16, g.hidden), float("nan"), dtype=torch.bfloat16, device=dev)
    out_lo = torch.empty((3, g.hidden), dtype=torch.bfloat16, device=dev)
    rep = torch.zeros((pg_l.geometry["replay_bytes"] // 4,), dtype=torch.float32, device=dev)
    sc = torch.empty((pg_l.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
    state_lo, conv_lo = state_init.clone(), conv_init.clone()
    pg_l.launch(x, w_in, conv_w, a_log, dt_bias, norm_w, w_out, conv_big, state_big, sl_hi, sf_hi,
                out_hi, rep, sc, d_live, scalars=(16, 0))
    pg_e.launch(x[:3].contiguous(), w_in, conv_w, a_log, dt_bias, norm_w, w_out, conv_lo, state_lo, sl_lo, sf_lo,
                out_lo, rep, sc, scalars=(3, 0))
    torch.cuda.synchronize()
    _assert_bits_eq(out_hi[:3], out_lo, "big-pid GDN out")
    _assert_bits_eq(state_big[big_slot : big_slot + 2], state_lo, "big-pid GDN state")
    _assert_bits_eq(conv_big[big_slot : big_slot + 2], conv_lo, "big-pid GDN conv")
    assert torch.isnan(out_hi[3:].float()).all()
    del state_big, conv_big, state_lo, conv_lo
    torch.cuda.empty_cache()

    # 4. Big-PID PLE conv_state (>2^31 elements AND bytes)
    ple_slot_elems = g.ple_state_rows * g.hc_width
    ple_big_slot = (1 << 31) // ple_slot_elems + 1  # 23302 -> ~4.3 GiB
    ple_state_big = torch.empty((ple_big_slot + 2, g.ple_state_rows, g.hc_width), dtype=torch.bfloat16, device=dev)
    ple_init = (torch.randn((2, g.ple_state_rows, g.hc_width), generator=gen) * 0.3).bfloat16().to(dev)
    ple_state_big[ple_big_slot : ple_big_slot + 2].copy_(ple_init)
    pp_e = qwen4.compile_qwen4_ple_aot(g, fp8=True, live_rows=False)
    pp_l = qwen4.compile_qwen4_ple_aot(g, fp8=True, live_rows=True)
    streams_hi = (torch.randn((16, g.hc_count, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    streams_lo = streams_hi[:3].clone()
    streams_hi[3:].fill_(float("nan"))
    ids = torch.randint(0, 64, (16, g.ple_rows), generator=gen, dtype=torch.int64).to(dev)
    ids[3:].fill_(999_999_999)
    table = (torch.randn((64, g.ple_row_dim), generator=gen) * 0.3).to(torch.float8_e4m3fn).to(dev)
    scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
    w_kv = (torch.randn((g.hc_width + g.hidden, g.ple_dim), generator=gen) * 0.05).bfloat16().to(dev)
    norms = [(torch.randn((g.hc_width,), generator=gen) * 0.2).bfloat16().to(dev) for _ in range(3)]
    conv_w = (torch.randn((g.hc_width, g.ple_conv), generator=gen) * 0.3).to(dev)
    sl_hi = torch.tensor([ple_big_slot, ple_big_slot, ple_big_slot] + [999_999_999] * 13, dtype=torch.int32, device=dev)
    sf_hi = torch.tensor([0, 0, 0] + [999_999_999] * 13, dtype=torch.int32, device=dev)
    rep_p = torch.zeros((64, g.hc_width), dtype=torch.bfloat16, device=dev)
    sc_p = torch.empty((pp_l.scratch_bytes(16)["scratch"],), dtype=torch.uint8, device=dev)
    ple_state_lo = ple_init.clone()
    pp_l.launch(streams_hi, ids, table, scale, w_kv, *norms, conv_w, ple_state_big, sl_hi, sf_hi,
                rep_p, sc_p, d_live, scalars=(16, 0))
    pp_e.launch(streams_lo, ids[:3].contiguous(), table, scale, w_kv, *norms, conv_w, ple_state_lo,
                torch.zeros((3,), dtype=torch.int32, device=dev), torch.zeros((3,), dtype=torch.int32, device=dev),
                rep_p, sc_p, scalars=(3, 0))
    torch.cuda.synchronize()
    _assert_bits_eq(streams_hi[:3], streams_lo, "big-pid PLE streams")
    _assert_bits_eq(ple_state_big[ple_big_slot : ple_big_slot + 2], ple_state_lo, "big-pid PLE state")
    assert torch.isnan(streams_hi[3:].float()).all()
    del ple_state_big, ple_state_lo
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("family", ["qwen4", "qwen4moe"])
def test_qwen_live_rows_frozen_cuda_graph_replay_gpu(family: str):
    """Capture ONE frozen CUDA graph covering the full decode pipeline and replay across dynamic *d_live_rows values."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
    from b12x.integration.cuteafd import qwen4, qwen4_attention as attn, qwen4_gdn as gdn, qwen4moe_w8a8 as mw

    dev = torch.device("cuda")
    g = QWEN38_FLASH_NEXT if family == "qwen4" else QWEN4_MOE
    gen = torch.Generator(device="cpu").manual_seed(35120 + (0 if family == "qwen4" else 100))
    bucket = 16
    h, n, c, r = g.hidden, g.hc_count, g.hc_width, g.hc_lowrank
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # Compile live and exact programs BEFORE entering kernel_resolution_guard
    p_pre_e, p_pre_l = qwen4.compile_qwen4_hc_pre_aot(g), qwen4.compile_qwen4_hc_pre_aot(g, live_rows=True)
    p_pp_e, p_pp_l = qwen4.compile_qwen4_hc_post_pre_aot(g), qwen4.compile_qwen4_hc_post_pre_aot(g, live_rows=True)
    p_hpost_e, p_hpost_l = qwen4.compile_qwen4_hc_post_aot(g), qwen4.compile_qwen4_hc_post_aot(g, live_rows=True)
    p_head_e, p_head_l = qwen4.compile_qwen4_head_aot(g), qwen4.compile_qwen4_head_aot(g, live_rows=True)
    p_gdn_kw = {"max_rows": 64, **({"fp8_only": "decode"} if family == "qwen4" else {})}
    p_gdn_e = gdn.compile_qwen4_gdn_aot(g, **p_gdn_kw, live_rows=False)
    p_gdn_l = gdn.compile_qwen4_gdn_aot(g, **p_gdn_kw, live_rows=True)
    p_aproj_kw = {"max_rows": 64, **({"fp8_only": "decode"} if family == "qwen4" else {})}
    p_aproj_e = attn.compile_qwen4_attn_projection_aot(g, **p_aproj_kw, live_rows=False)
    p_aproj_l = attn.compile_qwen4_attn_projection_aot(g, **p_aproj_kw, live_rows=True)
    p_post_e = attn.compile_qwen4_attn_post_aot(g, max_rows=64, kv_format="fp8", live_rows=False)
    p_post_l = attn.compile_qwen4_attn_post_aot(g, max_rows=64, kv_format="fp8", live_rows=True)
    p_topk_e = attn.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=4096, live_rows=False)
    p_topk_l = attn.compile_qwen4_index_topk_aot(g, max_rows=64, max_context=4096, live_rows=True)
    p_exp_e = attn.compile_qwen4_index_expand_aot(g, live_rows=False)
    p_exp_l = attn.compile_qwen4_index_expand_aot(g, live_rows=True)
    p_sg_e = attn.compile_qwen4_sparse_gqa_aot(g, max_rows=64, kv_format="fp8", route="decode", live_rows=False)
    p_sg_l = attn.compile_qwen4_sparse_gqa_aot(g, max_rows=64, kv_format="fp8", route="decode", live_rows=True)
    p_ao_kw = {"max_rows": 64, **({"fp8_only": "decode"} if family == "qwen4" else {})}
    p_ao_e = attn.compile_qwen4_attn_o_aot(g, **p_ao_kw, live_rows=False)
    p_ao_l = attn.compile_qwen4_attn_o_aot(g, **p_ao_kw, live_rows=True)
    p_rtr_e, p_rtr_l = qwen4.compile_qwen4_router_scores_aot(g), qwen4.compile_qwen4_router_scores_aot(g, live_rows=True)
    # Qwen4 MoE's split-K router folds FP32 partials from a scratch operand; Flash Next's has none.
    rtr_sc = tuple(torch.empty((p_rtr_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
                   for _ in p_rtr_l.scratch)
    rtr_sc_r = tuple(torch.empty_like(t) for t in rtr_sc)
    p_sh_e, p_sh_l = qwen4.compile_qwen4_shared_aot(g), qwen4.compile_qwen4_shared_aot(g, live_rows=True)
    p_add_e, p_add_l = qwen4.compile_qwen4_add_aot(g), qwen4.compile_qwen4_add_aot(g, live_rows=True)
    p_ple_e = qwen4.compile_qwen4_ple_aot(g, fp8=True, live_rows=False)
    p_ple_l = qwen4.compile_qwen4_ple_aot(g, fp8=True, live_rows=True)
    p_mtp_e, p_mtp_l = qwen4.compile_qwen4_mtp_feedback_aot(g), qwen4.compile_qwen4_mtp_feedback_aot(g, live_rows=True)
    if family == "qwen4moe":
        p_w8_e = mw.compile_qwen4moe_w8a8_aot(max_rows=64, units_per_expert=4, owned_units=1024, live_rows=False)
        p_w8_l = mw.compile_qwen4moe_w8a8_aot(max_rows=64, units_per_expert=4, owned_units=1024, live_rows=True)
    else:
        p_eq_e = qwen4.compile_qwen4_expert_input_quant_aot(g, live_rows=False)
        p_eq_l = qwen4.compile_qwen4_expert_input_quant_aot(g, live_rows=True)

    # Shared weights
    norm_w = (torch.randn((c,), generator=gen) * 0.2).bfloat16().to(dev)
    w_di = (torch.randn((r + n, c), generator=gen) * 0.05).bfloat16().to(dev)
    w_down = w_di[:r].contiguous()
    w_up = (torch.randn((c, r), generator=gen) * 0.05).bfloat16().to(dev)
    awin_bf, awin_8, awin_s = _make_block_fp8_weight(g.attn_in_width, h, gen=gen, device=dev)
    awin_ops = (awin_8, awin_s) if family == "qwen4" else (awin_bf,)
    gdn_in_bf, gdn_in_8, gdn_in_s = _make_block_fp8_weight(g.gdn_in_width, h, gen=gen, device=dev)
    gdn_out_bf, gdn_out_8, gdn_out_s = _make_block_fp8_weight(h, g.gdn_value_width, gen=gen, device=dev)
    gdn_win_ops = (gdn_in_8, gdn_in_s) if family == "qwen4" else (gdn_in_bf,)
    gdn_wout_ops = (gdn_out_8, gdn_out_s) if family == "qwen4" else (gdn_out_bf,)
    gdn_cw = (torch.randn((g.gdn_conv_width, 4), generator=gen) * 0.3).to(dev)
    gdn_al = (torch.randn((g.gdn_value_heads,), generator=gen) * 0.5).to(dev)
    gdn_dt = (torch.randn((g.gdn_value_heads,), generator=gen) * 0.5).to(dev)
    gdn_nw = (1.0 + 0.1 * torch.randn((128,), generator=gen)).bfloat16().to(dev)
    q_norm = (torch.randn((g.head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    k_norm = (torch.randn((g.head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    iq_norm = (torch.randn((g.index_head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    ik_norm = (torch.randn((g.index_head_dim,), generator=gen) * 0.1).bfloat16().to(dev)
    wo_bf, wo_8, wo_s = _make_block_fp8_weight(h, g.heads * g.head_dim, gen=gen, device=dev)
    wo_ops = (wo_8, wo_s) if family == "qwen4" else (wo_bf,)
    w_rtr = (torch.randn((g.routed_experts, h), generator=gen) * 0.2).bfloat16().to(dev)
    w_gu = (torch.randn((qwen4._shared_rows(g), h), generator=gen) * 0.05).bfloat16().to(dev)
    w_dn = (torch.randn((h, g.shared_inter), generator=gen) * 0.05).bfloat16().to(dev)
    ple_tbl = (torch.randn((64, g.ple_row_dim), generator=gen) * 0.3).to(torch.float8_e4m3fn).to(dev)
    ple_sc = torch.tensor([0.25], dtype=torch.float32, device=dev)
    ple_wkv = (torch.randn((c + h, g.ple_dim), generator=gen) * 0.05).bfloat16().to(dev)
    ple_norms = [(torch.randn((c,), generator=gen) * 0.2).bfloat16().to(dev) for _ in range(3)]
    ple_cw = (torch.randn((c, g.ple_conv), generator=gen) * 0.3).to(dev)
    mtp_nh = (torch.randn((c,), generator=gen) * 0.2).bfloat16().to(dev)
    mtp_ne = (torch.randn((h,), generator=gen) * 0.2).bfloat16().to(dev)
    mtp_fch = (torch.randn((h, h), generator=gen) * 0.05).bfloat16().to(dev)
    mtp_fce = (torch.randn((h, h), generator=gen) * 0.05).bfloat16().to(dev)
    if family == "qwen4moe":
        fu = torch.arange(0, 1024, 4, dtype=torch.int16, device=dev)
        mg = (torch.randn((1024, 128, h), generator=gen) * 0.3).to(torch.float8_e4m3fn).to(dev)
        mgs = (0.01 + 0.02 * torch.rand((1024, 1, 16), generator=gen)).to(dev)
        mu = (torch.randn((1024, 128, h), generator=gen) * 0.3).to(torch.float8_e4m3fn).to(dev)
        mus = (0.01 + 0.02 * torch.rand((1024, 1, 16), generator=gen)).to(dev)
        md = (torch.randn((1024, h, 128), generator=gen) * 0.3).to(torch.float8_e4m3fn).to(dev)
        mds = (0.01 + 0.02 * torch.rand((1024, 16, 1), generator=gen)).to(dev)

    # Clean base inputs & states
    streams0 = (torch.randn((bucket, n, h), generator=gen) * 0.4).bfloat16().to(dev)
    proj0 = (torch.randn((bucket, g.attn_in_width), generator=gen) * 0.4).bfloat16().to(dev)
    rope0 = torch.arange(bucket, dtype=torch.int32, device=dev)[:, None].expand(-1, 3).contiguous()
    kv_slots0 = torch.arange(bucket, dtype=torch.int64, device=dev)
    pool_slots0 = torch.full((bucket,), -1, dtype=torch.int64, device=dev)
    pos_gqa0 = torch.arange(bucket, dtype=torch.int64, device=dev)
    pt_gqa0 = torch.arange(2, dtype=torch.int32, device=dev)
    indices0 = torch.full((bucket, g.sparse_topk), -1, dtype=torch.int32, device=dev)
    for r_idx in range(bucket):
        indices0[r_idx, : r_idx + 1] = torch.arange(r_idx + 1, dtype=torch.int32, device=dev)
    gdn_conv0 = (torch.randn((3, 3, g.gdn_conv_width), generator=gen) * 0.3).bfloat16().to(dev)
    gdn_state0 = (torch.randn((3, g.gdn_value_heads, 128, 128), generator=gen) * 0.05).to(dev)
    ple_state0 = (torch.randn((3, g.ple_state_rows, c), generator=gen) * 0.3).bfloat16().to(dev)
    ple_ids0 = torch.randint(0, 64, (bucket, g.ple_rows), generator=gen, dtype=torch.int64).to(dev)
    mtp_pick0 = torch.arange(bucket, dtype=torch.int32, device=dev)
    mtp_emb0 = (torch.randn((bucket, h), generator=gen) * 0.2).bfloat16().to(dev)
    if family == "qwen4moe":
        moe_ids0 = torch.stack([torch.randperm(mw.EXPERTS, generator=gen)[: mw.TOP_K] for _ in range(bucket)]).to(
            dtype=torch.int32, device=dev
        )
        moe_w0 = torch.softmax(torch.randn((bucket, mw.TOP_K), generator=gen), dim=-1).bfloat16().to(dev)

    # Fixed graph buffers
    streams_buf = streams0.clone()
    proj_buf = proj0.clone()
    rope_buf = rope0.clone()
    kvs_buf = kv_slots0.clone()
    pls_buf = pool_slots0.clone()
    pos_buf = pos_gqa0.clone()
    idx_buf = indices0.clone()
    sl_buf = torch.zeros((bucket,), dtype=torch.int32, device=dev)
    sf_buf = torch.zeros((bucket,), dtype=torch.int32, device=dev)
    ple_ids_buf = ple_ids0.clone()
    mtp_pick_buf = mtp_pick0.clone()
    mtp_emb_buf = mtp_emb0.clone()
    if family == "qwen4moe":
        moe_ids_buf = moe_ids0.clone()
        moe_w_buf = moe_w0.clone()

    y_pre = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    inj_pre = torch.empty((bucket, n), dtype=torch.bfloat16, device=dev)
    res_pp = torch.empty((bucket, n, h), dtype=torch.bfloat16, device=dev)
    y_pp = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    res_post = torch.empty((bucket, n, h), dtype=torch.bfloat16, device=dev)
    head_out = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    gdn_conv = gdn_conv0.clone()
    gdn_state = gdn_state0.clone()
    gdn_out = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    gdn_rep = torch.zeros((p_gdn_l.geometry["replay_bytes"] // 4,), dtype=torch.float32, device=dev)
    kvc = torch.zeros((4, g.page_rows * g.kv_record_bytes("fp8")), dtype=torch.uint8, device=dev)
    tk = torch.zeros((4 * g.page_rows, g.index_head_dim), dtype=torch.bfloat16, device=dev)
    ic = (torch.randn((16 * g.page_rows, g.index_head_dim), generator=gen) * 0.4).bfloat16().to(dev)
    pt_topk0 = torch.arange(16, dtype=torch.int32, device=dev)
    pos_topk0 = torch.tensor([2400 + i for i in range(bucket)], dtype=torch.int64, device=dev)
    pos_topk_buf = pos_topk0.clone()
    topk_blk = torch.empty((bucket, g.index_blocks), dtype=torch.int32, device=dev)
    exp_idx = torch.empty((bucket, g.sparse_topk), dtype=torch.int32, device=dev)
    exp_len = torch.empty((bucket,), dtype=torch.int32, device=dev)
    q_buf = torch.empty((bucket, g.heads, g.head_dim), dtype=torch.bfloat16, device=dev)
    gt_buf = torch.empty((bucket, g.heads * g.head_dim), dtype=torch.bfloat16, device=dev)
    iq_buf = torch.empty((bucket, g.index_heads, g.index_head_dim), dtype=torch.bfloat16, device=dev)
    sg_out = torch.empty((bucket, g.heads * g.head_dim), dtype=torch.bfloat16, device=dev)
    ao_out = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    rtr_out = torch.empty((bucket, g.routed_experts), dtype=torch.float32, device=dev)
    sh_out = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    moe_out = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    add_out = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    ple_state = ple_state0.clone()
    ple_rep = torch.zeros((64, c), dtype=torch.bfloat16, device=dev)
    mtp_st = torch.empty((bucket, n, h), dtype=torch.bfloat16, device=dev)
    mtp_de = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    mtp_in = torch.empty((bucket, n), dtype=torch.bfloat16, device=dev)

    sc_hc = torch.empty((p_pre_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_gdn = torch.empty((p_gdn_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_ap = torch.empty((p_aproj_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    ap_proj_view = sc_ap.view(torch.bfloat16)[: bucket * g.attn_in_width].view(bucket, g.attn_in_width)
    sc_tk = torch.empty((p_topk_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_sg = torch.empty((p_sg_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    sc_ao = torch.empty((p_ao_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_sh = torch.empty((p_sh_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_ple = torch.empty((p_ple_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_mtp = torch.empty((p_mtp_l.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    if family == "qwen4moe":
        sc_w8 = torch.empty((p_w8_l.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    else:
        wire_buf = torch.empty((bucket, h + h // 32), dtype=torch.uint8, device=dev)
        dummy_mma = torch.empty((16,), dtype=torch.uint8, device=dev)

    def _run_pipeline():
        p_pre_l.launch(streams_buf, norm_w, w_di, w_up, y_pre, inj_pre, sc_hc, d_live, scalars=(bucket,))
        p_gdn_l.launch(y_pre, *gdn_win_ops, gdn_cw, gdn_al, gdn_dt, gdn_nw, *gdn_wout_ops,
                       gdn_conv, gdn_state, sl_buf, sf_buf, gdn_out, gdn_rep, sc_gdn, d_live, scalars=(bucket, 0))
        p_pp_l.launch(gdn_out, streams_buf, inj_pre, norm_w, w_di, w_up, res_pp, y_pp, sc_hc, d_live, scalars=(bucket,))
        p_aproj_l.launch(y_pp, *awin_ops, sc_ap, d_live, scalars=(bucket,))
        p_post_l.launch(ap_proj_view,
                        q_norm, k_norm, iq_norm, ik_norm, rope_buf, rope_buf, kvs_buf, pls_buf,
                        kvc, tk, ic, q_buf, gt_buf, iq_buf, d_live, scalars=(bucket,))
        p_topk_l.launch(iq_buf, pos_topk_buf, ic, pt_topk0, topk_blk, sc_tk, d_live, scalars=(bucket, 0))
        p_exp_l.launch(pos_topk_buf, topk_blk, exp_idx, exp_len, d_live, scalars=(bucket,))
        p_sg_l.launch(q_buf, kvc, pos_buf, pt_gqa0, idx_buf, sg_out, sc_sg, d_live, scalars=(bucket, 2, 0, 64))
        p_ao_l.launch(sg_out, gt_buf, *wo_ops, ao_out, sc_ao, d_live, scalars=(bucket,))
        p_rtr_l.launch(ao_out, w_rtr, rtr_out, *rtr_sc, d_live, scalars=(bucket,))
        p_sh_l.launch(ao_out, w_gu, w_dn, sh_out, sc_sh, d_live, scalars=(bucket,))
        if family == "qwen4moe":
            p_w8_l.launch(ao_out, moe_ids_buf, moe_w_buf, fu, mg, mgs, mu, mus, md, mds,
                          moe_out, sc_w8, d_live, scalars=(bucket,))
            p_add_l.launch(moe_out, sh_out, add_out, d_live, scalars=(bucket,))
        else:
            p_eq_l.launch(ao_out, wire_buf, wire_buf[:, h:], dummy_mma, d_live, scalars=(bucket, bucket))
            p_add_l.launch(gdn_out, sh_out, add_out, d_live, scalars=(bucket,))
        p_hpost_l.launch(add_out, res_pp, inj_pre, res_post, d_live, scalars=(bucket,))
        p_ple_l.launch(res_post, ple_ids_buf, ple_tbl, ple_sc, ple_wkv, *ple_norms, ple_cw,
                       ple_state, sl_buf, sf_buf, ple_rep, sc_ple, d_live, scalars=(bucket, 0))
        p_head_l.launch(res_post, norm_w, w_down, w_up, head_out, sc_hc, d_live, scalars=(bucket,))
        p_mtp_l.launch(res_post, mtp_pick_buf, mtp_emb_buf, mtp_nh, mtp_ne, mtp_fch, mtp_fce,
                       mtp_st, mtp_de, mtp_in, sc_mtp, d_live, scalars=(bucket,))

    # Warmup + capture under frozen kernel resolution!
    with kernel_resolution_guard(f"{family}_live_graph"):
        d_live.fill_(bucket)
        _run_pipeline()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_pipeline()

        for live in (0, 1, 3, 5, 7, 16, 2, 0):
            streams_buf.copy_(streams0)
            proj_buf.copy_(proj0)
            rope_buf.copy_(rope0)
            kvs_buf.copy_(kv_slots0)
            pls_buf.copy_(pool_slots0)
            pos_buf.copy_(pos_gqa0)
            pos_topk_buf.copy_(pos_topk0)
            idx_buf.copy_(indices0)
            ple_ids_buf.copy_(ple_ids0)
            mtp_pick_buf.copy_(mtp_pick0)
            mtp_emb_buf.copy_(mtp_emb0)
            if family == "qwen4moe":
                moe_ids_buf.copy_(moe_ids0)
                moe_w_buf.copy_(moe_w0)
            else:
                wire_buf.fill_(0xA5)
            sl_buf.zero_()
            sf_buf.zero_()
            if live < bucket:
                streams_buf[live:].fill_(float("nan"))
                proj_buf[live:].fill_(float("nan"))
                rope_buf[live:].fill_(999_999_999)
                kvs_buf[live:].fill_(999_999_999)
                pos_buf[live:].fill_(999_999_999)
                pos_topk_buf[live:].fill_(999_999_999)
                idx_buf[live:].fill_(999_999_999)
                sl_buf[live:].fill_(2)  # unreferenced state slot 2
                sf_buf[live:].fill_(999_999_999)
                ple_ids_buf[live:].fill_(999_999_999)
                mtp_pick_buf[live:].fill_(999_999_999)
                mtp_emb_buf[live:].fill_(float("nan"))
                if family == "qwen4moe":
                    moe_ids_buf[live:].fill_(999_999)
                    moe_w_buf[live:].fill_(float("nan"))
            gdn_conv.copy_(gdn_conv0)
            gdn_state.copy_(gdn_state0)
            ple_state.copy_(ple_state0)
            kvc.fill_(0xA5)
            topk_blk.fill_(-777)
            exp_idx.fill_(-777)
            exp_len.fill_(-777)
            for out_t in (y_pre, inj_pre, res_pp, y_pp, res_post, head_out, gdn_out, ao_out, sh_out, add_out, mtp_st, mtp_de, mtp_in):
                out_t.fill_(float("nan"))
            rtr_out.fill_(float("nan"))
            d_live.fill_(live)

            alloc_before = _gpu_alloc_count()
            graph.replay()
            alloc_after = _gpu_alloc_count()
            torch.cuda.synchronize()
            assert alloc_after == alloc_before, f"{family} graph replay allocated GPU memory at live={live}"

            if live > 0:
                # Exact non-live reference
                r_st = streams0[:live].clone()
                r_y_pre = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_inj = torch.empty((live, n), dtype=torch.bfloat16, device=dev)
                p_pre_e.launch(r_st, norm_w, w_di, w_up, r_y_pre, r_inj, sc_hc, scalars=(live,))
                r_gc, r_gs = gdn_conv0.clone(), gdn_state0.clone()
                r_gdn = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                z_sl = torch.zeros((live,), dtype=torch.int32, device=dev)
                p_gdn_e.launch(r_y_pre, *gdn_win_ops, gdn_cw, gdn_al, gdn_dt, gdn_nw, *gdn_wout_ops,
                               r_gc, r_gs, z_sl, z_sl, r_gdn, gdn_rep, sc_gdn, scalars=(live, 0))
                r_res_pp = torch.empty((live, n, h), dtype=torch.bfloat16, device=dev)
                r_y_pp = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_pp_e.launch(r_gdn, r_st, r_inj, norm_w, w_di, w_up, r_res_pp, r_y_pp, sc_hc, scalars=(live,))
                r_sc_ap = torch.empty((p_aproj_e.scratch_bytes(live)["scratch"],), dtype=torch.uint8, device=dev)
                p_aproj_e.launch(r_y_pp, *awin_ops, r_sc_ap, scalars=(live,))
                r_kvc = torch.full_like(kvc, 0xA5)
                r_tk = torch.zeros_like(tk)
                r_q = torch.empty((live, g.heads, g.head_dim), dtype=torch.bfloat16, device=dev)
                r_gt = torch.empty((live, g.heads * g.head_dim), dtype=torch.bfloat16, device=dev)
                r_iq = torch.empty((live, g.index_heads, g.index_head_dim), dtype=torch.bfloat16, device=dev)
                p_post_e.launch(r_sc_ap.view(torch.bfloat16)[: live * g.attn_in_width].view(live, g.attn_in_width),
                                q_norm, k_norm, iq_norm, ik_norm, rope0[:live], rope0[:live],
                                kv_slots0[:live], pool_slots0[:live], r_kvc, r_tk, ic, r_q, r_gt, r_iq, scalars=(live,))
                r_blk = torch.full((live, g.index_blocks), -777, dtype=torch.int32, device=dev)
                p_topk_e.launch(r_iq, pos_topk0[:live], ic, pt_topk0, r_blk, sc_tk, scalars=(live, 0))
                r_eidx = torch.full((live, g.sparse_topk), -777, dtype=torch.int32, device=dev)
                r_elen = torch.full((live,), -777, dtype=torch.int32, device=dev)
                p_exp_e.launch(pos_topk0[:live], r_blk, r_eidx, r_elen, scalars=(live,))
                r_sg = torch.empty((live, g.heads * g.head_dim), dtype=torch.bfloat16, device=dev)
                p_sg_e.launch(r_q, r_kvc, pos_gqa0[:live], pt_gqa0, indices0[:live], r_sg, sc_sg, scalars=(live, 2, 0, 64))
                r_ao = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_ao_e.launch(r_sg, r_gt, *wo_ops, r_ao, sc_ao, scalars=(live,))
                r_rtr = torch.empty((live, g.routed_experts), dtype=torch.float32, device=dev)
                p_rtr_e.launch(r_ao, w_rtr, r_rtr, *rtr_sc_r, scalars=(live,))
                r_sh = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_sh_e.launch(r_ao, w_gu, w_dn, r_sh, sc_sh, scalars=(live,))
                r_add = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                if family == "qwen4moe":
                    r_moe = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    p_w8_e.launch(r_ao, moe_ids0[:live], moe_w0[:live], fu, mg, mgs, mu, mus, md, mds,
                                  r_moe, sc_w8, scalars=(live,))
                    p_add_e.launch(r_moe, r_sh, r_add, scalars=(live,))
                else:
                    r_wire = torch.full((live, h + h // 32), 0xA5, dtype=torch.uint8, device=dev)
                    p_eq_e.launch(r_ao, r_wire, r_wire[:, h:], dummy_mma, scalars=(live, live))
                    p_add_e.launch(r_gdn, r_sh, r_add, scalars=(live,))
                r_rpost = torch.empty((live, n, h), dtype=torch.bfloat16, device=dev)
                p_hpost_e.launch(r_add, r_res_pp, r_inj, r_rpost, scalars=(live,))
                r_ps = ple_state0.clone()
                p_ple_e.launch(r_rpost, ple_ids0[:live], ple_tbl, ple_sc, ple_wkv, *ple_norms, ple_cw,
                               r_ps, z_sl, z_sl, ple_rep, sc_ple, scalars=(live, 0))
                r_head = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                p_head_e.launch(r_rpost, norm_w, w_down, w_up, r_head, sc_hc, scalars=(live,))
                r_mst = torch.empty((live, n, h), dtype=torch.bfloat16, device=dev)
                r_mde = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                r_min = torch.empty((live, n), dtype=torch.bfloat16, device=dev)
                p_mtp_e.launch(r_rpost, mtp_pick0[:live], mtp_emb0[:live], mtp_nh, mtp_ne, mtp_fch, mtp_fce,
                               r_mst, r_mde, r_min, sc_mtp, scalars=(live,))
                torch.cuda.synchronize()

                _assert_bits_eq(add_out[:live], r_add, f"{family} graph add l={live}")
                _assert_bits_eq(rtr_out[:live], r_rtr, f"{family} graph router l={live}")
                _assert_bits_eq(head_out[:live], r_head, f"{family} graph head l={live}")
                _assert_bits_eq(gdn_state, r_gs, f"{family} graph gdn_state l={live}")
                _assert_bits_eq(gdn_conv, r_gc, f"{family} graph gdn_conv l={live}")
                _assert_bits_eq(ple_state, r_ps, f"{family} graph ple_state l={live}")
                _assert_bits_eq(mtp_st[:live], r_mst, f"{family} graph mtp_st l={live}")
                _assert_bits_eq(mtp_de[:live], r_mde, f"{family} graph mtp_de l={live}")
                assert torch.equal(topk_blk[:live], r_blk), f"{family} graph topk l={live}"
                assert torch.equal(exp_idx[:live], r_eidx), f"{family} graph expand idx l={live}"
                assert torch.equal(exp_len[:live], r_elen), f"{family} graph expand len l={live}"
                assert torch.equal(kvc, r_kvc), f"{family} graph kvc l={live}"
                if family == "qwen4":
                    assert torch.equal(wire_buf[:live], r_wire), f"{family} graph wire l={live}"
            else:
                _assert_bits_eq(gdn_state, gdn_state0)
                _assert_bits_eq(gdn_conv, gdn_conv0)
                _assert_bits_eq(ple_state, ple_state0)
                assert (kvc == 0xA5).all()
            if live < bucket:
                assert torch.isnan(add_out[live:].float()).all()
                assert torch.isnan(rtr_out[live:]).all()
                assert torch.isnan(head_out[live:].float()).all()
                assert torch.isnan(mtp_st[live:].float()).all()
                assert (topk_blk[live:] == -777).all()
                assert (exp_idx[live:] == -777).all() and (exp_len[live:] == -777).all()
                if family == "qwen4":
                    assert (wire_buf[live:] == 0xA5).all()
                _assert_bits_eq(gdn_state[2], gdn_state0[2])
                _assert_bits_eq(ple_state[2], ple_state0[2])
