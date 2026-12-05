"""CPU offline AOT + SM12x GPU verification for #344 Kimi K3 / K3.1 *d_live_rows decode kernels.

Covers every Kimi K3 / K3.1 decode AOT compiler across:
- ``b12x.integration.cuteafd.kimi_residual`` (4 compilers)
- ``b12x.integration.cuteafd.kimi_mla`` (13 compilers)
- ``b12x.integration.cuteafd.kimi_dsa`` (6 compilers)
- ``b12x.integration.cuteafd.kimi_split`` (3 new MLA split compilers + KDA pad-sentinel verification)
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
BASELINE_COMMIT = "7f80dd30e8b3"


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
        timeout=900,
    )


_CPU_AOT_CASES_SNIPPET = r"""
from b12x.integration.cuteafd._kda_contract import KDAGeometry
from b12x.integration.cuteafd.kimi_dsa import (
    KimiDsaGeometry,
    compile_kimi_context_index_topk_aot,
    compile_kimi_index_post_aot,
    compile_kimi_index_producer_aot,
    compile_kimi_index_topk_aot,
    compile_kimi_sparse_mla_aot,
    compile_kimi_sparse_mla_partial_aot,
)
from b12x.integration.cuteafd.kimi_mla import (
    CausalMlaDraftGeometry,
    KimiMlaGeometry,
    MlaDraftGeometry,
    compile_kimi_dense_mla_aot,
    compile_kimi_mla_output_aot,
    compile_kimi_mla_packed_rank_norm_aot,
    compile_kimi_mla_partial_aot,
    compile_kimi_mla_producer_aot,
    compile_kimi_mla_stock_qkv_aot,
    compile_kimi_mla_stock_query_aot,
    compile_mla_draft_attention_aot,
    compile_mla_draft_output_aot,
    compile_mla_draft_output_fp8_weights_aot,
    compile_mla_draft_partial_aot,
    compile_mla_draft_producer_aot,
    compile_mla_draft_producer_fp8_weights_aot,
)
from b12x.integration.cuteafd.kimi_residual import (
    compile_kimi_attn_res_rmsnorm_aot,
    compile_kimi_attn_res_stream_aot,
    compile_kimi_rmsnorm_aot,
    compile_kimi_situ_aot,
)
from b12x.integration.cuteafd.kimi_split import (
    compile_kimi_kda_core_aot,
    compile_kimi_mla_gate_output_aot,
    compile_kimi_mla_query_aot,
    compile_kimi_mla_rank_norm_aot,
)

def build_cases(include_live: bool):
    def kw(live):
        return {"live_rows": live} if include_live else {}

    g48_bf16 = KimiMlaGeometry(heads=48, kv_cache="bf16")
    g48_fp8 = KimiMlaGeometry(heads=48, kv_cache="fp8")
    g48_i8 = KimiMlaGeometry(heads=48, kv_cache="i8:bf16")
    g48_i4 = KimiMlaGeometry(heads=48, kv_cache="i4:bf16")
    g96_fp8 = KimiMlaGeometry(heads=96, kv_cache="fp8")
    g96_i8 = KimiMlaGeometry(heads=96, kv_cache="i8:bf16")
    g96_k31_fp8 = KimiMlaGeometry(heads=96, kv_cache="fp8", norm_eps=1e-5)
    g48_k31_fp8 = KimiMlaGeometry(heads=48, kv_cache="fp8", norm_eps=1e-5)
    g48_k31_i8 = KimiMlaGeometry(heads=48, kv_cache="i8:bf16", norm_eps=1e-5)
    draft_fp8 = MlaDraftGeometry(window_size=4096, kv_cache="fp8")
    draft_full_fp8 = MlaDraftGeometry(window_size=None, kv_cache="fp8")
    draft_causal_fp8 = CausalMlaDraftGeometry(kv_cache="fp8")
    draft_causal_i8 = CausalMlaDraftGeometry(kv_cache="i8:i8")
    dsa_g = KimiDsaGeometry()
    kda_g48 = KDAGeometry(hidden=7168, kda_heads=48)

    return [
        # kimi_residual.py (4 compilers)
        ("kimi_rmsnorm_h3584", lambda live: compile_kimi_rmsnorm_aot(hidden=3584, **kw(live))),
        ("kimi_rmsnorm_h7168", lambda live: compile_kimi_rmsnorm_aot(hidden=7168, **kw(live))),
        ("kimi_attn_res_c1_keep_append", lambda live: compile_kimi_attn_res_rmsnorm_aot(
            hidden=7168, candidates=1, prefix_mode="keep", append=True, has_mix=False, **kw(live))),
        ("kimi_attn_res_c4_add", lambda live: compile_kimi_attn_res_rmsnorm_aot(
            hidden=7168, candidates=4, prefix_mode="add", append=False, has_mix=True, **kw(live))),
        ("kimi_attn_res_c8_add_append", lambda live: compile_kimi_attn_res_rmsnorm_aot(
            hidden=7168, candidates=8, prefix_mode="add", append=True, has_mix=True, **kw(live))),
        ("kimi_attn_res_c9_replace", lambda live: compile_kimi_attn_res_rmsnorm_aot(
            hidden=7168, candidates=9, prefix_mode="replace", append=False, has_mix=True, **kw(live))),
        ("kimi_attn_res_stream_c8", lambda live: compile_kimi_attn_res_stream_aot(
            hidden=7168, candidates=8, **kw(live))),
        ("kimi_situ_i3072", lambda live: compile_kimi_situ_aot(intermediate=3072, **kw(live))),
        ("kimi_situ_i6144", lambda live: compile_kimi_situ_aot(intermediate=6144, **kw(live))),

        # kimi_mla.py (13 compilers)
        ("kimi_mla_stock_qkv_m64", lambda live: compile_kimi_mla_stock_qkv_aot(max_rows=64, **kw(live))),
        ("kimi_mla_packed_rank_norm_bf16", lambda live: compile_kimi_mla_packed_rank_norm_aot(
            g96_fp8.__class__(kv_cache="bf16"), max_rows=4096, **kw(live))),
        ("kimi_mla_packed_rank_norm_fp8", lambda live: compile_kimi_mla_packed_rank_norm_aot(
            g96_fp8, max_rows=4096, **kw(live))),
        ("kimi_mla_packed_rank_norm_i8", lambda live: compile_kimi_mla_packed_rank_norm_aot(
            g96_i8, max_rows=4096, **kw(live))),
        ("kimi_mla_packed_rank_norm_i4", lambda live: compile_kimi_mla_packed_rank_norm_aot(
            KimiMlaGeometry(kv_cache="i4:bf16"), max_rows=4096, **kw(live))),
        ("kimi_mla_stock_query_h48_m64", lambda live: compile_kimi_mla_stock_query_aot(
            heads=48, max_rows=64, **kw(live))),
        ("kimi_mla_producer_h48_fp8_m64", lambda live: compile_kimi_mla_producer_aot(
            g48_fp8, max_rows=64, **kw(live))),
        ("kimi_mla_output_h48_m64", lambda live: compile_kimi_mla_output_aot(
            g48_bf16, max_rows=64, **kw(live))),
        ("kimi_dense_mla_decode_bf16_m64", lambda live: compile_kimi_dense_mla_aot(
            g48_bf16, max_rows=64, max_context=65536, mode="decode", **kw(live))),
        ("kimi_dense_mla_decode_fp8_m64", lambda live: compile_kimi_dense_mla_aot(
            g48_fp8, max_rows=64, max_context=65536, mode="decode", **kw(live))),
        ("kimi_dense_mla_verify_fp8_m64", lambda live: compile_kimi_dense_mla_aot(
            g48_fp8, max_rows=64, max_context=65536, mode="verify", **kw(live))),
        ("kimi_dense_mla_decode_i8_m64", lambda live: compile_kimi_dense_mla_aot(
            g48_i8, max_rows=64, max_context=65536, mode="decode", **kw(live))),
        ("kimi_dense_mla_decode_i4_m64", lambda live: compile_kimi_dense_mla_aot(
            g48_i4, max_rows=64, max_context=65536, mode="decode", **kw(live))),
        ("kimi_mla_partial_fp8_h0_t8_dev", lambda live: compile_kimi_mla_partial_aot(
            g96_fp8, max_rows=64, max_context=65536, head_begin=0, head_count=48, num_splits=16,
            device_splits=True, heads_per_tile=8, **kw(live))),
        ("kimi_mla_partial_fp8_h48_t16_host", lambda live: compile_kimi_mla_partial_aot(
            g96_fp8, max_rows=64, max_context=65536, head_begin=48, head_count=48, num_splits=16,
            device_splits=False, heads_per_tile=16, **kw(live))),
        ("kimi_mla_partial_i8_h0_t16_dev", lambda live: compile_kimi_mla_partial_aot(
            g96_i8, max_rows=64, max_context=65536, head_begin=0, head_count=48, num_splits=16,
            device_splits=True, heads_per_tile=16, **kw(live))),
        ("mla_draft_producer_fp8_m64", lambda live: compile_mla_draft_producer_aot(
            draft_fp8, max_rows=64, **kw(live))),
        ("mla_draft_producer_causal_i8_m64", lambda live: compile_mla_draft_producer_aot(
            draft_causal_i8, max_rows=64, **kw(live))),
        ("mla_draft_output_m64", lambda live: compile_mla_draft_output_aot(
            draft_fp8, max_rows=64, **kw(live))),
        ("mla_draft_producer_fp8w_m64", lambda live: compile_mla_draft_producer_fp8_weights_aot(
            draft_fp8, max_rows=64, **kw(live))),
        ("mla_draft_output_fp8w_m64", lambda live: compile_mla_draft_output_fp8_weights_aot(
            draft_fp8, max_rows=64, **kw(live))),
        ("mla_draft_attention_w4096_fp8_m64", lambda live: compile_mla_draft_attention_aot(
            draft_fp8, max_rows=64, max_context=65536, **kw(live))),
        ("mla_draft_attention_causal_fp8_m64", lambda live: compile_mla_draft_attention_aot(
            draft_causal_fp8, max_rows=64, max_context=65536, **kw(live))),
        ("mla_draft_partial_full_fp8_m64", lambda live: compile_mla_draft_partial_aot(
            draft_full_fp8, max_rows=64, max_context=65536, num_splits=16, **kw(live))),

        # kimi_dsa.py (6 compilers)
        ("kimi_index_post_m64", lambda live: compile_kimi_index_post_aot(dsa_g, max_rows=64, **kw(live))),
        ("kimi_index_producer_m64", lambda live: compile_kimi_index_producer_aot(dsa_g, max_rows=64, **kw(live))),
        ("kimi_index_topk_decode_m64", lambda live: compile_kimi_index_topk_aot(
            dsa_g, max_rows=64, max_pages=16, mode="decode", **kw(live))),
        ("kimi_context_index_topk_decode_m64", lambda live: compile_kimi_context_index_topk_aot(
            dsa_g, max_rows=64, max_pages=16, mode="decode", **kw(live))),
        ("kimi_sparse_mla_fp8_chunk64_m64", lambda live: compile_kimi_sparse_mla_aot(
            g48_k31_fp8, max_rows=64, row_chunk_size=64, **kw(live))),
        ("kimi_sparse_mla_fp8_chunk64_m128", lambda live: compile_kimi_sparse_mla_aot(
            g48_k31_fp8, max_rows=128, row_chunk_size=64, **kw(live))),
        ("kimi_sparse_mla_i8_nochunk_m64", lambda live: compile_kimi_sparse_mla_aot(
            g48_k31_i8, max_rows=64, row_chunk_size=None, **kw(live))),
        ("kimi_sparse_mla_partial_fp8_h0_m64", lambda live: compile_kimi_sparse_mla_partial_aot(
            g96_k31_fp8, max_rows=64, head_begin=0, row_chunk_size=64, **kw(live))),
        ("kimi_sparse_mla_partial_fp8_h48_m128", lambda live: compile_kimi_sparse_mla_partial_aot(
            g96_k31_fp8, max_rows=128, head_begin=48, row_chunk_size=64, **kw(live))),

        # kimi_split.py (3 new + 1 existing KDA)
        ("kimi_mla_rank_norm_fp8_kv640", lambda live: compile_kimi_mla_rank_norm_aot(
            g96_fp8, max_rows=4096, kv_stride=640, **kw(live))),
        ("kimi_mla_rank_norm_bf16_kv576", lambda live: compile_kimi_mla_rank_norm_aot(
            g48_bf16, max_rows=64, kv_stride=576, **kw(live))),
        ("kimi_mla_query_h48_m64", lambda live: compile_kimi_mla_query_aot(
            g48_bf16, max_rows=64, **kw(live))),
        ("kimi_mla_gate_output_h48_m64", lambda live: compile_kimi_mla_gate_output_aot(
            g48_bf16, max_rows=64, **kw(live))),
        ("kimi_kda_core_h48_m64", lambda live: compile_kimi_kda_core_aot(
            kda_g48, max_rows=64, decode=True, **kw(live))),
    ]
"""

_CUBIN_HELPERS_SNIPPET = r"""
import re
import struct
import subprocess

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

def audit_object_res_usage(obj_path, scratch_dir):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no embedded CUDA cubins found in {obj_path}"
    rows = []
    for idx, cubin in enumerate(cubins):
        cubin_path = scratch_dir / f"{obj_path.stem}_{idx}.cubin"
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
    assert rows, f"no GPU functions found in {obj_path}"
    return rows, cubins

def extract_wrapper_params(header_path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{re.escape(sym)}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, f"wrapper declaration not found in {header_path}: {text}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]
"""


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_kimi_k3_live_rows_aot_export_abi_zero_spill_and_warm_cache(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export for every Kimi K3/K3.1 live kernel: ABI, STACK=0/LOCAL=0, fail-closed, cold+warm cache."""
    cache_dir = tmp_path / f"cache_{arch}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cold_dir = tmp_path / f"cold_{arch}"
    warm_dir = tmp_path / f"warm_{arch}"

    def make_code(out_dir: Path, check_fail_closed: bool) -> str:
        return (
            "from pathlib import Path\n"
            "import torch\n"
            "from b12x._lib.aot_target import describe_target\n"
            "from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header\n"
            + _CPU_AOT_CASES_SNIPPET
            + _CUBIN_HELPERS_SNIPPET
            + f"""
arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

cases = build_cases(include_live=True)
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

        base_params = extract_wrapper_params(out_dir / f"{{sym_base}}.h", sym_base)
        live_params = extract_wrapper_params(out_dir / f"{{sym_live}}.h", sym_live)
        n_base_ops = len(base.operands)
        assert len(live_params) == len(base_params) + 1, (label, base_params, live_params)
        assert base_params[1 : 1 + n_base_ops] == live_params[1 : 1 + n_base_ops], label
        assert base_params[1 + n_base_ops :] == live_params[2 + n_base_ops :], label
        assert "*" in live_params[1 + n_base_ops], (label, live_params[1 + n_base_ops])

        base_res, _ = audit_object_res_usage(out_dir / f"{{sym_base}}.o", cubin_dir)
        live_res, _ = audit_object_res_usage(out_dir / f"{{sym_live}}.o", cubin_dir)
        assert len(live_res) <= len(base_res), f"{{label}}: duplicate kernels ({{len(live_res)}} vs {{len(base_res)}})"
        for tag, res in (("base", base_res), ("live", live_res)):
            for fn, reg, stack, shared, local in res:
                assert stack == 0 and local == 0, (
                    f"{{arch}} {{label}} {{tag}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                )

        b_max_reg = max(r[1] for r in base_res)
        l_max_reg = max(r[1] for r in live_res)
        print(
            f"AUDIT {{arch}} {{label}}: kernels={{len(base_res)}}->{{len(live_res)}} "
            f"reg={{b_max_reg}}->{{l_max_reg}} STACK=0 LOCAL=0"
        )

if {check_fail_closed!r}:
    # Prefill modes must fail closed when live_rows=True.
    for desc, fn in (
        ("dense_mla extend", lambda: compile_kimi_dense_mla_aot(
            KimiMlaGeometry(heads=48, kv_cache="fp8"), max_rows=64, max_context=65536, mode="extend", live_rows=True)),
        ("index_topk prefill", lambda: compile_kimi_index_topk_aot(
            KimiDsaGeometry(), max_rows=64, max_pages=16, mode="prefill", live_rows=True)),
        ("context_index_topk prefill", lambda: compile_kimi_context_index_topk_aot(
            KimiDsaGeometry(), max_rows=64, max_pages=16, mode="prefill", live_rows=True)),
        ("kda_core prefill", lambda: compile_kimi_kda_core_aot(
            KDAGeometry(hidden=7168, kda_heads=48), max_rows=64, decode=False, live_rows=True)),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{desc}} with live_rows=True did not fail closed")

assert not torch.cuda.is_initialized()
print("OK")
"""
        )

    cache_env = {
        "B12X_AOT_CACHE_DIR": str(cache_dir),
        "CUTE_DSL_CACHE_DIR": str(cache_dir / "cute_dsl"),
    }
    # 1. Cold cache run.
    res_cold = _run_cpu_py(make_code(cold_dir, True), tmp_path, extra_env=cache_env)
    assert res_cold.returncode == 0, f"COLD failed:\nstdout:\n{res_cold.stdout}\nstderr:\n{res_cold.stderr}"
    print(res_cold.stdout)
    assert res_cold.stdout.strip().endswith("OK")

    # 2. Warm cache run (same cache directory, verify deterministic outputs).
    res_warm = _run_cpu_py(make_code(warm_dir, False), tmp_path, extra_env=cache_env)
    assert res_warm.returncode == 0, f"WARM failed:\nstdout:\n{res_warm.stdout}\nstderr:\n{res_warm.stderr}"
    assert res_warm.stdout.strip().endswith("OK")
    for h_file in sorted(cold_dir.glob("*.h")):
        assert (warm_dir / h_file.name).read_bytes() == h_file.read_bytes(), f"warm/cold header drift: {h_file.name}"


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_non_live_aot_byte_exact_vs_baseline(tmp_path: Path, arch: str):
    """Verify live_rows=False produces byte-identical .h and embedded .cubin vs baseline 7f80dd30e8b3."""
    check_commit = subprocess.run(
        ["git", "-c", "safe.directory=*", "cat-file", "-e", f"{BASELINE_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
    )
    if check_commit.returncode != 0:
        pytest.skip(f"Baseline commit {BASELINE_COMMIT} not present in git object store")

    # Materialize a clean baseline checkout of b12x/ in tmp_path using git archive (read-only).
    base_repo = tmp_path / "baseline_repo"
    base_repo.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-c", "safe.directory=*", "archive", BASELINE_COMMIT, "b12x"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    subprocess.run(["tar", "-x", "-C", str(base_repo)], input=archive.stdout, check=True)

    base_out = tmp_path / f"base_{arch}"
    head_out = tmp_path / f"head_{arch}"

    def export_code(out_dir: Path) -> str:
        return (
            "from pathlib import Path\n"
            "import torch\n"
            "from b12x._lib.aot_target import describe_target\n"
            "from b12x.integration.cuteafd._common import exportable_compilation\n"
            + _CPU_AOT_CASES_SNIPPET
            + _CUBIN_HELPERS_SNIPPET
            + f"""
describe_target({arch!r})
assert not torch.cuda.is_initialized()
out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
with exportable_compilation():
    for label, build in build_cases(include_live=False):
        prog = build(False)
        sym = f"{{label}}_nonlive"
        prog.export_to_c(str(out_dir), sym, sym)
        cubins = extract_cuda_cubins((out_dir / f"{{sym}}.o").read_bytes())
        assert cubins, label
        for idx, cubin in enumerate(cubins):
            (out_dir / f"{{sym}}_{{idx}}.cubin").write_bytes(cubin)
assert not torch.cuda.is_initialized()
print("OK")
"""
        )

    res_base = _run_cpu_py(
        export_code(base_out),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(base_repo),
            "B12X_AOT_CACHE_DIR": str(tmp_path / f"base_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"base_cute_{arch}"),
        },
    )
    assert res_base.returncode == 0, f"BASELINE failed:\nstdout:\n{res_base.stdout}\nstderr:\n{res_base.stderr}"

    res_head = _run_cpu_py(
        export_code(head_out),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(ROOT),
            "B12X_AOT_CACHE_DIR": str(tmp_path / f"head_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"head_cute_{arch}"),
        },
    )
    assert res_head.returncode == 0, f"HEAD failed:\nstdout:\n{res_head.stdout}\nstderr:\n{res_head.stderr}"

    base_headers = sorted(p.name for p in base_out.glob("*.h"))
    head_headers = sorted(p.name for p in head_out.glob("*.h"))
    assert base_headers == head_headers and base_headers
    for name in base_headers:
        assert (head_out / name).read_bytes() == (base_out / name).read_bytes(), f"{arch} header drift in {name}"

    base_cubins = sorted(p.name for p in base_out.glob("*.cubin"))
    head_cubins = sorted(p.name for p in head_out.glob("*.cubin"))
    assert base_cubins == head_cubins and base_cubins
    for name in base_cubins:
        assert (head_out / name).read_bytes() == (base_out / name).read_bytes(), f"{arch} cubin drift in {name}"
    print(f"BYTE-EXACT {arch}: {len(base_headers)} headers, {len(base_cubins)} cubins matched {BASELINE_COMMIT}")


# ---------------------------------------------------------------------------
# GPU bitwise oracle, CUDA graph replay, and 64-bit addressing tests (SM12x)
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


BUCKETS = (4, 8, 16, 32, 64)
LIVE_VALUES_ALL = (0, 1, 3, 4, 7, 16, 31, 64)


def _live_sweep_for(bucket: int) -> list[int]:
    return [v for v in LIVE_VALUES_ALL if v <= bucket]


def _graph_seq_for(bucket: int) -> list[int]:
    seq = [0, 1, min(3, bucket), bucket, min(7, bucket)]
    if bucket >= 32:
        seq.extend([16, 31, bucket, 1])
    return seq


def _assert_bf16_bitwise_eq(a, b, msg: str = ""):
    import torch

    assert torch.equal(a.view(torch.uint16), b.view(torch.uint16)), msg


def _assert_f32_bitwise_eq(a, b, msg: str = ""):
    import torch

    assert torch.equal(a.view(torch.int32), b.view(torch.int32)), msg


def _assert_u8_bitwise_eq(a, b, msg: str = ""):
    import torch

    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), msg


def _assert_captured_replay_no_alloc(graph, fn_setup):
    import torch

    fn_setup()
    alloc_before = _gpu_alloc_count()
    graph.replay()
    alloc_after = _gpu_alloc_count()
    torch.cuda.synchronize()
    assert alloc_after == alloc_before, "CUDA graph replay performed GPU allocations"


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_kimi_residual_live_rows_gpu():
    """Bitwise parity, poisoned tail isolation, and frozen CUDA graph replay for all 4 kimi_residual compilers."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.kimi_residual import (
        compile_kimi_attn_res_rmsnorm_aot,
        compile_kimi_attn_res_stream_aot,
        compile_kimi_rmsnorm_aot,
        compile_kimi_situ_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34401)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # 1. KimiRmsNorm (hidden=3584 and 7168) across buckets {4, 8, 16, 32, 64}.
    for hidden in (3584, 7168):
        prog_exact = compile_kimi_rmsnorm_aot(hidden=hidden, live_rows=False)
        prog_live = compile_kimi_rmsnorm_aot(hidden=hidden, live_rows=True)
        w = (torch.randn((hidden,), device=dev, generator=gen) * 0.5 + 1.0).to(torch.bfloat16)
        x_clean = (torch.randn((64, hidden), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
        for bucket in BUCKETS:
            x_in = torch.empty((bucket, hidden), dtype=torch.bfloat16, device=dev)
            out_live = torch.empty((bucket, hidden), dtype=torch.bfloat16, device=dev)
            out_ref = torch.empty((bucket, hidden), dtype=torch.bfloat16, device=dev)
            for live in _live_sweep_for(bucket):
                x_in.copy_(x_clean[:bucket])
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                out_live.fill_(float("nan"))
                d_live.fill_(live)
                prog_live.launch(x_in, w, out_live, d_live, scalars=(bucket, 1e-5))
                torch.cuda.synchronize()
                if live > 0:
                    out_ref.fill_(float("nan"))
                    prog_exact.launch(x_clean[:live].contiguous(), w, out_ref[:live], scalars=(live, 1e-5))
                    torch.cuda.synchronize()
                    _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live], f"rmsnorm h={hidden} b={bucket} l={live}")
                    assert torch.isfinite(out_live[:live]).all() and torch.count_nonzero(out_live[:live]) > 0
                if live < bucket:
                    assert torch.isnan(out_live[live:]).all()
        # Clamping, NULL fallback, and frozen graph replay on bucket=64.
        bucket = 64
        x_in = x_clean.clone()
        out_live = torch.empty((bucket, hidden), dtype=torch.bfloat16, device=dev)
        out_ref = torch.empty((bucket, hidden), dtype=torch.bfloat16, device=dev)
        prog_exact.launch(x_clean, w, out_ref, scalars=(bucket, 1e-5))
        d_live.fill_(bucket + 19)
        out_live.fill_(float("nan"))
        prog_live.launch(x_in, w, out_live, d_live, scalars=(bucket, 1e-5))
        torch.cuda.synchronize()
        _assert_bf16_bitwise_eq(out_live, out_ref)
        d_live.fill_(0xFFFFFFFF)
        out_live.fill_(float("nan"))
        prog_live.launch(x_in, w, out_live, d_live, scalars=(bucket, 1e-5))
        torch.cuda.synchronize()
        assert torch.isnan(out_live).all()
        out_live.fill_(float("nan"))
        _launch_with_null_live(prog_live, x_in, w, out_live, None, scalars=(bucket, 1e-5))
        torch.cuda.synchronize()
        _assert_bf16_bitwise_eq(out_live, out_ref)
        with kernel_resolution_guard(f"kimi_rmsnorm_h{hidden}"):
            d_live.fill_(bucket)
            prog_live.launch(x_in, w, out_live, d_live, scalars=(bucket, 1e-5))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                prog_live.launch(x_in, w, out_live, d_live, scalars=(bucket, 1e-5))
            for live in _graph_seq_for(bucket):
                def _setup():
                    x_in.copy_(x_clean)
                    if live < bucket:
                        x_in[live:].fill_(float("nan"))
                    out_live.fill_(float("nan"))
                    d_live.fill_(live)
                _assert_captured_replay_no_alloc(graph, _setup)
                if live > 0:
                    _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live])
                if live < bucket:
                    assert torch.isnan(out_live[live:]).all()

    # 2. KimiAttnResRmsNorm (register-only and shared_candidates>0, append/add/replace/keep) + KimiAttnResStream.
    res_configs = [
        ("c1_keep_append", dict(hidden=7168, candidates=1, prefix_mode="keep", append=True, has_mix=False), False),
        ("c4_add", dict(hidden=7168, candidates=4, prefix_mode="add", append=False, has_mix=True), False),
        ("c8_add_append", dict(hidden=7168, candidates=8, prefix_mode="add", append=True, has_mix=True), False),
        ("c9_replace", dict(hidden=7168, candidates=9, prefix_mode="replace", append=False, has_mix=True), False),
        ("stream_c8", dict(hidden=7168, candidates=8), True),
    ]
    arena0 = (torch.randn((9, 64, 7168), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    delta_clean = (torch.randn((64, 7168), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    score_w = torch.randn((7168,), dtype=torch.float32, device=dev, generator=gen) * 0.1
    norm_w = (torch.randn((7168,), device=dev, generator=gen) * 0.5 + 1.0).to(torch.bfloat16)

    for tag, cfg, is_stream in res_configs:
        fn = compile_kimi_attn_res_stream_aot if is_stream else compile_kimi_attn_res_rmsnorm_aot
        prog_exact = fn(**cfg, live_rows=False)
        prog_live = fn(**cfg, live_rows=True)
        for bucket in (4, 16, 64):
            arena_live = torch.empty((9, bucket, 7168), dtype=torch.bfloat16, device=dev)
            arena_ref = torch.empty_like(arena_live)
            delta_in = torch.empty((bucket, 7168), dtype=torch.bfloat16, device=dev)
            out_live = torch.empty((bucket, 7168), dtype=torch.bfloat16, device=dev)
            out_ref = torch.empty_like(out_live)
            for live in _live_sweep_for(bucket):
                arena_live.copy_(arena0[:, :bucket, :])
                delta_in.copy_(delta_clean[:bucket])
                if live < bucket:
                    delta_in[live:].fill_(float("nan"))
                    arena_live[:, live:, :].fill_(float("nan"))
                arena_before_tail = arena_live[:, live:, :].clone()
                out_live.fill_(float("nan"))
                d_live.fill_(live)
                prog_live.launch(arena_live, delta_in, score_w, norm_w, out_live, d_live,
                                 scalars=(bucket, bucket, 1e-5))
                torch.cuda.synchronize()
                if live > 0:
                    arena_ref.copy_(arena0[:, :bucket, :])
                    out_ref.fill_(float("nan"))
                    prog_exact.launch(arena_ref, delta_clean[:bucket].contiguous(), score_w, norm_w, out_ref,
                                      scalars=(live, bucket, 1e-5))
                    torch.cuda.synchronize()
                    _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live], f"{tag} out b={bucket} l={live}")
                    _assert_bf16_bitwise_eq(arena_live[:, :live, :], arena_ref[:, :live, :],
                                            f"{tag} arena b={bucket} l={live}")
                    assert torch.isfinite(out_live[:live]).all() and torch.count_nonzero(out_live[:live]) > 0
                if live < bucket:
                    assert torch.isnan(out_live[live:]).all()
                    _assert_bf16_bitwise_eq(arena_live[:, live:, :], arena_before_tail,
                                            f"{tag} arena tail touched b={bucket} l={live}")
        # Frozen graph replay for c8_add_append and stream_c8.
        if tag in ("c8_add_append", "stream_c8"):
            bucket = 64
            arena_live = arena0.clone()
            delta_in = delta_clean.clone()
            out_live = torch.empty((bucket, 7168), dtype=torch.bfloat16, device=dev)
            arena_ref = arena0.clone()
            out_ref = torch.empty_like(out_live)
            prog_exact.launch(arena_ref, delta_clean, score_w, norm_w, out_ref, scalars=(bucket, bucket, 1e-5))
            with kernel_resolution_guard(f"kimi_res_{tag}"):
                d_live.fill_(bucket)
                prog_live.launch(arena_live, delta_in, score_w, norm_w, out_live, d_live,
                                 scalars=(bucket, bucket, 1e-5))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    prog_live.launch(arena_live, delta_in, score_w, norm_w, out_live, d_live,
                                     scalars=(bucket, bucket, 1e-5))
                for live in _graph_seq_for(bucket):
                    def _setup():
                        arena_live.copy_(arena0)
                        delta_in.copy_(delta_clean)
                        if live < bucket:
                            delta_in[live:].fill_(float("nan"))
                            arena_live[:, live:, :].fill_(float("nan"))
                        out_live.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live])
                        _assert_bf16_bitwise_eq(arena_live[:, :live, :], arena_ref[:, :live, :])
                    if live < bucket:
                        assert torch.isnan(out_live[live:]).all()
                        assert torch.isnan(arena_live[:, live:, :]).all()

    # 3. KimiSitu (intermediate=3072).
    inter = 3072
    prog_exact = compile_kimi_situ_aot(intermediate=inter, live_rows=False)
    prog_live = compile_kimi_situ_aot(intermediate=inter, live_rows=True)
    gu_clean = (torch.randn((64, 2 * inter), device=dev, generator=gen) * 1.5).to(torch.bfloat16)
    for bucket in BUCKETS:
        gu_in = torch.empty((bucket, 2 * inter), dtype=torch.bfloat16, device=dev)
        out_live = torch.empty((bucket, inter), dtype=torch.bfloat16, device=dev)
        out_ref = torch.empty_like(out_live)
        for live in _live_sweep_for(bucket):
            gu_in.copy_(gu_clean[:bucket])
            if live < bucket:
                gu_in[live:].fill_(float("nan"))
            out_live.fill_(float("nan"))
            d_live.fill_(live)
            prog_live.launch(gu_in, out_live, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                prog_exact.launch(gu_clean[:live].contiguous(), out_ref[:live], scalars=(live,))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live])
                assert torch.isfinite(out_live[:live]).all() and torch.count_nonzero(out_live[:live]) > 0
            if live < bucket:
                assert torch.isnan(out_live[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_kimi_mla_producers_outputs_and_split_live_rows_gpu():
    """Bitwise parity, sentinel slot=-1 & OOB tail isolation, and frozen graph replay for target MLA & split compilers."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_mla_output_aot,
        compile_kimi_mla_packed_rank_norm_aot,
        compile_kimi_mla_producer_aot,
        compile_kimi_mla_stock_qkv_aot,
        compile_kimi_mla_stock_query_aot,
    )
    from b12x.integration.cuteafd.kimi_split import (
        compile_kimi_mla_gate_output_aot,
        compile_kimi_mla_query_aot,
        compile_kimi_mla_rank_norm_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34402)
    bucket = 64
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # 1. compile_kimi_mla_stock_qkv_aot (exercises skinny <= 16 and TMA > 16 crossover!)
    prog_qkv_exact = compile_kimi_mla_stock_qkv_aot(max_rows=bucket, live_rows=False)
    prog_qkv_live = compile_kimi_mla_stock_qkv_aot(max_rows=bucket, live_rows=True)
    x_clean = (torch.randn((bucket, 7168), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_qkv_a = (torch.randn((2112, 7168), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    x_in = x_clean.clone()
    qkv_live = torch.empty((bucket, 2112), dtype=torch.bfloat16, device=dev)
    qkv_ref = torch.empty_like(qkv_live)
    for b_test in BUCKETS:
        for live in _live_sweep_for(b_test):
            x_in[:b_test].copy_(x_clean[:b_test])
            if live < b_test:
                x_in[live:b_test].fill_(float("nan"))
            qkv_live[:b_test].fill_(float("nan"))
            d_live.fill_(live)
            prog_qkv_live.launch(x_in[:b_test], w_qkv_a, qkv_live[:b_test], d_live, scalars=(b_test,))
            torch.cuda.synchronize()
            if live > 0:
                prog_qkv_exact.launch(x_clean[:live].contiguous(), w_qkv_a, qkv_ref[:live], scalars=(live,))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(qkv_live[:live], qkv_ref[:live], f"stock_qkv b={b_test} l={live}")
            if live < b_test:
                assert torch.isnan(qkv_live[live:b_test]).all()

    # 2. compile_kimi_mla_packed_rank_norm_aot across bf16, fp8, i8:bf16, i4:bf16 (with live slot=-1 & OOB tail).
    qkv_clean = (torch.randn((bucket, 2112), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    q_norm = (torch.randn((1536,), device=dev, generator=gen) * 0.5 + 1.0).to(torch.bfloat16)
    kv_norm = (torch.randn((512,), device=dev, generator=gen) * 0.5 + 1.0).to(torch.bfloat16)
    slots_clean = torch.arange(bucket, dtype=torch.int64, device=dev) + 10
    slots_clean[1] = -1  # Live sentinel slot: must skip cache write while computing q_resid.
    slots_clean[17] = -1
    cache_pages = 4

    for kv_cache in ("bf16", "fp8", "i8:bf16", "i4:bf16"):
        g = KimiMlaGeometry(heads=96, kv_cache=kv_cache)
        prog_exact = compile_kimi_mla_packed_rank_norm_aot(g, max_rows=4096, live_rows=False)
        prog_live = compile_kimi_mla_packed_rank_norm_aot(g, max_rows=4096, live_rows=True)
        cache_shape = (cache_pages, 64, 576) if kv_cache == "bf16" else (cache_pages, 64, g.record_bytes)
        cache_dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
        cache0 = torch.randint(0, 255, (cache_pages * 64 * g.record_bytes,), dtype=torch.uint8, device=dev).view(cache_dtype).view(cache_shape).clone()
        cache_live = cache0.clone()
        cache_ref = cache0.clone()
        qkv_in = qkv_clean.clone()
        slots_in = slots_clean.clone()
        q_resid_live = torch.empty((bucket, 1536), dtype=torch.bfloat16, device=dev)
        q_resid_ref = torch.empty_like(q_resid_live)
        for live in (0, 1, 3, 7, 31, 64):
            qkv_in.copy_(qkv_clean)
            slots_in.copy_(slots_clean)
            if live < bucket:
                qkv_in[live:].fill_(float("nan"))
                slots_in[live:].fill_(99999999)
            cache_live.copy_(cache0)
            q_resid_live.fill_(float("nan"))
            d_live.fill_(live)
            prog_live.launch(qkv_in, q_norm, kv_norm, slots_in, q_resid_live, cache_live, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                cache_ref.copy_(cache0)
                q_resid_ref.fill_(float("nan"))
                prog_exact.launch(qkv_clean[:live].contiguous(), q_norm, kv_norm, slots_clean[:live].contiguous(),
                                  q_resid_ref[:live], cache_ref, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(q_resid_live[:live], q_resid_ref[:live], f"packed_rank_norm {kv_cache} l={live}")
                _assert_u8_bitwise_eq(cache_live, cache_ref, f"packed_rank_norm cache {kv_cache} l={live}")
            else:
                _assert_u8_bitwise_eq(cache_live, cache0)
            if live < bucket:
                assert torch.isnan(q_resid_live[live:]).all()

    # 3. compile_kimi_mla_stock_query_aot + compile_kimi_mla_producer_aot + compile_kimi_mla_output_aot.
    g48 = KimiMlaGeometry(heads=48, kv_cache="fp8")
    w_q_b = (torch.randn((48 * 192, 1536), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_uk = (torch.randn((48, 512, 128), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_uv = (torch.randn((48, 128, 512), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_g = (torch.randn((48 * 128, 7168), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn((7168, 48 * 128), device=dev, generator=gen) * 0.05).to(torch.bfloat16)

    prog_sq_exact = compile_kimi_mla_stock_query_aot(heads=48, max_rows=bucket, live_rows=False)
    prog_sq_live = compile_kimi_mla_stock_query_aot(heads=48, max_rows=bucket, live_rows=True)
    qr_clean = (torch.randn((bucket, 1536), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    qr_in = qr_clean.clone()
    query_live = torch.empty((bucket, 48, 576), dtype=torch.bfloat16, device=dev)
    query_ref = torch.empty_like(query_live)
    sq_scratch_live = torch.empty((prog_sq_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sq_scratch_ref = torch.empty_like(sq_scratch_live)
    for live in (0, 1, 7, 16, 31, 64):
        qr_in.copy_(qr_clean)
        if live < bucket:
            qr_in[live:].fill_(float("nan"))
        query_live.fill_(float("nan"))
        sq_scratch_live.fill_(0xCD)
        d_live.fill_(live)
        prog_sq_live.launch(qr_in, w_q_b, w_uk, query_live, sq_scratch_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            query_ref.fill_(float("nan"))
            sq_scratch_ref.fill_(0xCD)
            prog_sq_exact.launch(qr_clean[:live].contiguous(), w_q_b, w_uk, query_ref[:live], sq_scratch_ref, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(query_live[:live], query_ref[:live], f"stock_query l={live}")
        if live < bucket:
            assert torch.isnan(query_live[live:]).all()

    # Full producer + output + frozen graph replay.
    prog_prod_exact = compile_kimi_mla_producer_aot(g48, max_rows=bucket, live_rows=False)
    prog_prod_live = compile_kimi_mla_producer_aot(g48, max_rows=bucket, live_rows=True)
    cache0_fp8 = torch.randint(0, 255, (cache_pages, 64, g48.record_bytes), dtype=torch.uint8, device=dev)
    cache_live = cache0_fp8.clone()
    cache_ref = cache0_fp8.clone()
    q_resid_live = torch.empty((bucket, 1536), dtype=torch.bfloat16, device=dev)
    q_resid_ref = torch.empty_like(q_resid_live)
    slots_in = slots_clean.clone()
    for live in (0, 1, 4, 16, 31, 64):
        x_in.copy_(x_clean)
        slots_in.copy_(slots_clean)
        if live < bucket:
            x_in[live:].fill_(float("nan"))
            slots_in[live:].fill_(99999999)
        cache_live.copy_(cache0_fp8)
        query_live.fill_(float("nan"))
        q_resid_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_prod_live.launch(x_in, slots_in, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk,
                              cache_live, query_live, q_resid_live, sq_scratch_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            cache_ref.copy_(cache0_fp8)
            query_ref.fill_(float("nan"))
            q_resid_ref.fill_(float("nan"))
            prog_prod_exact.launch(x_clean[:live].contiguous(), slots_clean[:live].contiguous(), w_qkv_a,
                                   q_norm, kv_norm, w_q_b, w_uk, cache_ref, query_ref[:live],
                                   q_resid_ref[:live], sq_scratch_ref, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(query_live[:live], query_ref[:live], f"producer query l={live}")
            _assert_bf16_bitwise_eq(q_resid_live[:live], q_resid_ref[:live], f"producer q_resid l={live}")
            _assert_u8_bitwise_eq(cache_live, cache_ref, f"producer cache l={live}")
        else:
            _assert_u8_bitwise_eq(cache_live, cache0_fp8)
        if live < bucket:
            assert torch.isnan(query_live[live:]).all()
            assert torch.isnan(q_resid_live[live:]).all()

    prog_out_exact = compile_kimi_mla_output_aot(g48, max_rows=bucket, live_rows=False)
    prog_out_live = compile_kimi_mla_output_aot(g48, max_rows=bucket, live_rows=True)
    attn_clean = (torch.randn((bucket, 48, 512), device=dev, generator=gen) * 0.1).to(torch.bfloat16)
    attn_in = attn_clean.clone()
    out_live = torch.empty((bucket, 7168), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(out_live)
    o_scratch_live = torch.empty((prog_out_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    o_scratch_ref = torch.empty_like(o_scratch_live)
    for live in (0, 1, 7, 16, 31, 64):
        attn_in.copy_(attn_clean)
        x_in.copy_(x_clean)
        if live < bucket:
            attn_in[live:].fill_(float("nan"))
            x_in[live:].fill_(float("nan"))
        out_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_out_live.launch(attn_in, x_in, w_uv, w_g, w_o, out_live, o_scratch_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            prog_out_exact.launch(attn_clean[:live].contiguous(), x_clean[:live].contiguous(),
                                  w_uv, w_g, w_o, out_ref[:live], o_scratch_ref, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live], f"mla_output l={live}")
        if live < bucket:
            assert torch.isnan(out_live[live:]).all()

    # Frozen graph replay on mla_output.
    with kernel_resolution_guard("kimi_mla_output_graph"):
        d_live.fill_(bucket)
        prog_out_live.launch(attn_in, x_in, w_uv, w_g, w_o, out_live, o_scratch_live, d_live, scalars=(bucket,))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_out_live.launch(attn_in, x_in, w_uv, w_g, w_o, out_live, o_scratch_live, d_live, scalars=(bucket,))
        prog_out_exact.launch(attn_clean, x_clean, w_uv, w_g, w_o, out_ref, o_scratch_ref, scalars=(bucket,))
        for live in _graph_seq_for(bucket):
            def _setup():
                attn_in.copy_(attn_clean)
                x_in.copy_(x_clean)
                if live < bucket:
                    attn_in[live:].fill_(float("nan"))
                    x_in[live:].fill_(float("nan"))
                out_live.fill_(float("nan"))
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            if live > 0:
                _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live])
            if live < bucket:
                assert torch.isnan(out_live[live:]).all()

    # 4. Split MLA compilers (rank_norm kv_stride=640, query, gate_output).
    prog_rn_exact = compile_kimi_mla_rank_norm_aot(g48, max_rows=4096, kv_stride=640, live_rows=False)
    prog_rn_live = compile_kimi_mla_rank_norm_aot(g48, max_rows=4096, kv_stride=640, live_rows=True)
    qa_clean = (torch.randn((bucket, 1536), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    kva_clean = (torch.randn((bucket, 640), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    qa_in, kva_in = qa_clean.clone(), kva_clean.clone()
    rn_scratch = torch.empty((prog_rn_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    for live in (0, 1, 7, 31, 64):
        qa_in.copy_(qa_clean)
        kva_in.copy_(kva_clean)
        slots_in.copy_(slots_clean)
        if live < bucket:
            qa_in[live:].fill_(float("nan"))
            kva_in[live:].fill_(float("nan"))
            slots_in[live:].fill_(99999999)
        cache_live.copy_(cache0_fp8)
        q_resid_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_rn_live.launch(qa_in, kva_in, q_norm, kv_norm, slots_in, q_resid_live, cache_live, rn_scratch,
                            d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            cache_ref.copy_(cache0_fp8)
            q_resid_ref.fill_(float("nan"))
            prog_rn_exact.launch(qa_clean[:live].contiguous(), kva_clean[:live].contiguous(), q_norm, kv_norm,
                                 slots_clean[:live].contiguous(), q_resid_ref[:live], cache_ref, rn_scratch,
                                 scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(q_resid_live[:live], q_resid_ref[:live], f"split rank_norm l={live}")
            _assert_u8_bitwise_eq(cache_live, cache_ref, f"split rank_norm cache l={live}")
        else:
            _assert_u8_bitwise_eq(cache_live, cache0_fp8)
        if live < bucket:
            assert torch.isnan(q_resid_live[live:]).all()

    prog_q_exact = compile_kimi_mla_query_aot(g48, max_rows=bucket, live_rows=False)
    prog_q_live = compile_kimi_mla_query_aot(g48, max_rows=bucket, live_rows=True)
    q_clean = (torch.randn((bucket, 48, 192), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    q_in = q_clean.clone()
    for live in (0, 1, 7, 31, 64):
        q_in.copy_(q_clean)
        if live < bucket:
            q_in[live:].fill_(float("nan"))
        query_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_q_live.launch(q_in, w_uk, query_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            prog_q_exact.launch(q_clean[:live].contiguous(), w_uk, query_ref[:live], scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(query_live[:live], query_ref[:live], f"split query l={live}")
        if live < bucket:
            assert torch.isnan(query_live[live:]).all()

    prog_go_exact = compile_kimi_mla_gate_output_aot(g48, max_rows=bucket, live_rows=False)
    prog_go_live = compile_kimi_mla_gate_output_aot(g48, max_rows=bucket, live_rows=True)
    gates_clean = (torch.randn((bucket, 48, 128), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    gates_in = gates_clean.clone()
    go_live = torch.empty((bucket, 48, 128), dtype=torch.bfloat16, device=dev)
    go_ref = torch.empty_like(go_live)
    for live in (0, 1, 7, 31, 64):
        attn_in.copy_(attn_clean)
        gates_in.copy_(gates_clean)
        if live < bucket:
            attn_in[live:].fill_(float("nan"))
            gates_in[live:].fill_(float("nan"))
        go_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_go_live.launch(attn_in, w_uv, gates_in, go_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            prog_go_exact.launch(attn_clean[:live].contiguous(), w_uv, gates_clean[:live].contiguous(),
                                 go_ref[:live], scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(go_live[:live], go_ref[:live], f"split gate_output l={live}")
        if live < bucket:
            assert torch.isnan(go_live[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_kimi_dense_and_partial_mla_live_rows_gpu():
    """Bitwise parity, poisoned metadata isolation, and frozen graph replay for dense MLA and context partials."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_dense_mla_aot,
        compile_kimi_mla_partial_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34403)
    bucket = 64
    max_context = 4096
    num_pages = 32
    table_width = 8
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # 1. compile_kimi_dense_mla_aot (decode & verify, bf16 / fp8 / i8:bf16 / i4:bf16).
    for kv_cache, mode in (("bf16", "decode"), ("fp8", "decode"), ("fp8", "verify"), ("i8:bf16", "decode"), ("i4:bf16", "decode")):
        g = KimiMlaGeometry(heads=48, kv_cache=kv_cache)
        prog_exact = compile_kimi_dense_mla_aot(g, max_rows=bucket, max_context=max_context, mode=mode, live_rows=False)
        prog_live = compile_kimi_dense_mla_aot(g, max_rows=bucket, max_context=max_context, mode=mode, live_rows=True)
        splits = prog_live.geometry["num_splits"]
        q_clean = (torch.randn((bucket, 48, 576), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        cache_dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
        cache_shape = (num_pages, 64, 576) if kv_cache == "bf16" else (num_pages, 64, g.record_bytes)
        if kv_cache == "bf16":
            kv_cache_buf = (torch.randn(cache_shape, device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        else:
            # Valid finite E4M3/int8 bytes + modest FP32 scale slots to avoid NaN in cache records.
            raw = torch.randint(0, 64, (num_pages, 64, g.record_bytes), dtype=torch.uint8, device=dev)
            if kv_cache == "fp8":
                raw[:, :, 512:528].view(torch.float32).fill_(0.05)
            kv_cache_buf = raw
        pt_clean = torch.randint(0, num_pages, (bucket, table_width), dtype=torch.int32, device=dev)
        len_clean = torch.randint(17, table_width * 64, (bucket,), dtype=torch.int32, device=dev)
        q_in = q_clean.clone()
        pt_in = pt_clean.clone()
        len_in = len_clean.clone()
        cu_in = torch.empty((bucket + 1,), dtype=torch.int32, device=dev)
        attn_live = torch.empty((bucket, 48, 512), dtype=torch.bfloat16, device=dev)
        lse_live = torch.empty((bucket, 48), dtype=torch.float32, device=dev)
        attn_ref = torch.empty_like(attn_live)
        lse_ref = torch.empty_like(lse_live)
        scratch_live = torch.empty((max(16, prog_live.scratch_bytes(bucket)["scratch"]),), dtype=torch.uint8, device=dev)
        scratch_ref = torch.empty_like(scratch_live)

        for live in (0, 1, 3, 7, 16, 31, 64):
            q_in.copy_(q_clean)
            pt_in.copy_(pt_clean)
            len_in.copy_(len_clean)
            if mode == "verify" and live >= 4:
                # Multi-row verify requests: e.g. req0=[0,3), req1=[3,live), padded reqs empty [live, live).
                cu_host = [0, 3, live] + [live] * (bucket - 2)
                live_batch = 2
            else:
                cu_host = list(range(live + 1)) + [live] * (bucket - live)
                live_batch = max(live, 1)
            cu_in.copy_(torch.tensor(cu_host, dtype=torch.int32, device=dev))
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                # Poison unused requests' page_table and cache_seqlens with huge OOB values.
                pt_in[live_batch:].fill_(99999999)
                len_in[live_batch:].fill_(99999999)
            attn_live.fill_(float("nan"))
            lse_live.fill_(float("nan"))
            d_live.fill_(live)
            prog_live.launch(q_in, kv_cache_buf, pt_in, len_in, cu_in, attn_live, lse_live, scratch_live, d_live,
                             scalars=(bucket, bucket, table_width, splits))
            torch.cuda.synchronize()
            if live > 0:
                cu_ref = torch.tensor(cu_host[: live_batch + 1], dtype=torch.int32, device=dev)
                prog_exact.launch(q_clean[:live].contiguous(), kv_cache_buf,
                                  pt_clean[:live_batch].contiguous(), len_clean[:live_batch].contiguous(),
                                  cu_ref, attn_ref[:live], lse_ref[:live], scratch_ref,
                                  scalars=(live, live_batch, table_width, splits))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(attn_live[:live], attn_ref[:live], f"dense_mla {kv_cache} {mode} attn l={live}")
                _assert_f32_bitwise_eq(lse_live[:live], lse_ref[:live], f"dense_mla {kv_cache} {mode} lse l={live}")
                assert torch.isfinite(attn_live[:live]).all()
            if live < bucket:
                assert torch.isnan(attn_live[live:]).all()
                assert torch.isnan(lse_live[live:]).all()

        # Frozen CUDA graph replay on fp8 verify.
        if kv_cache == "fp8" and mode == "verify":
            with kernel_resolution_guard("kimi_dense_mla_verify_graph"):
                cu_in.copy_(torch.arange(bucket + 1, dtype=torch.int32, device=dev))
                d_live.fill_(bucket)
                prog_live.launch(q_in, kv_cache_buf, pt_in, len_in, cu_in, attn_live, lse_live, scratch_live, d_live,
                                 scalars=(bucket, bucket, table_width, splits))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    prog_live.launch(q_in, kv_cache_buf, pt_in, len_in, cu_in, attn_live, lse_live, scratch_live, d_live,
                                     scalars=(bucket, bucket, table_width, splits))
                for live in _graph_seq_for(bucket):
                    cu_host = list(range(live + 1)) + [live] * (bucket - live)
                    def _setup():
                        q_in.copy_(q_clean)
                        pt_in.copy_(pt_clean)
                        len_in.copy_(len_clean)
                        cu_in.copy_(torch.tensor(cu_host, dtype=torch.int32, device=dev))
                        if live < bucket:
                            q_in[live:].fill_(float("nan"))
                            pt_in[live:].fill_(99999999)
                            len_in[live:].fill_(99999999)
                        attn_live.fill_(float("nan"))
                        lse_live.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        cu_ref = torch.arange(live + 1, dtype=torch.int32, device=dev)
                        prog_exact.launch(q_clean[:live].contiguous(), kv_cache_buf, pt_clean[:live].contiguous(),
                                          len_clean[:live].contiguous(), cu_ref, attn_ref[:live], lse_ref[:live],
                                          scratch_ref, scalars=(live, live, table_width, splits))
                        torch.cuda.synchronize()
                        _assert_bf16_bitwise_eq(attn_live[:live], attn_ref[:live])
                        _assert_f32_bitwise_eq(lse_live[:live], lse_ref[:live])
                    if live < bucket:
                        assert torch.isnan(attn_live[live:]).all()
                        assert torch.isnan(lse_live[live:]).all()

    # 2. compile_kimi_mla_partial_aot (device_splits=True/False, head_begin=0/48, heads_per_tile=8/16, empty shard len=0).
    g96 = KimiMlaGeometry(heads=96, kv_cache="fp8")
    q96_clean = (torch.randn((bucket, 96, 576), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    kv_fp8 = torch.randint(0, 64, (num_pages, 64, g96.record_bytes), dtype=torch.uint8, device=dev)
    kv_fp8[:, :, 512:528].view(torch.float32).fill_(0.05)
    pt_clean = torch.randint(0, num_pages, (bucket, table_width), dtype=torch.int32, device=dev)
    len_clean = torch.randint(17, table_width * 64, (bucket,), dtype=torch.int32, device=dev)
    len_clean[0] = 0  # Empty owned shard on live row 0 must emit 0 and -inf.
    d_splits = torch.tensor([8], dtype=torch.int32, device=dev)

    for head_begin, htile, dev_splits in ((0, 8, True), (48, 16, False)):
        prog_exact = compile_kimi_mla_partial_aot(
            g96, max_rows=bucket, max_context=max_context, head_begin=head_begin, head_count=48,
            num_splits=16, device_splits=dev_splits, heads_per_tile=htile, live_rows=False)
        prog_live = compile_kimi_mla_partial_aot(
            g96, max_rows=bucket, max_context=max_context, head_begin=head_begin, head_count=48,
            num_splits=16, device_splits=dev_splits, heads_per_tile=htile, live_rows=True)
        q_in, pt_in, len_in = q96_clean.clone(), pt_clean.clone(), len_clean.clone()
        cu_in = torch.arange(bucket + 1, dtype=torch.int32, device=dev)
        attn_live = torch.empty((bucket, 48, 512), dtype=torch.bfloat16, device=dev)
        lse_live = torch.empty((bucket, 48), dtype=torch.float32, device=dev)
        attn_ref = torch.empty_like(attn_live)
        lse_ref = torch.empty_like(lse_live)
        scratch_live = torch.empty((prog_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
        scratch_ref = torch.empty_like(scratch_live)
        for live in (0, 1, 4, 16, 31, 64):
            q_in.copy_(q96_clean)
            pt_in.copy_(pt_clean)
            len_in.copy_(len_clean)
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                pt_in[live:].fill_(99999999)
                len_in[live:].fill_(99999999)
            attn_live.fill_(float("nan"))
            lse_live.fill_(float("nan"))
            d_live.fill_(live)
            if dev_splits:
                prog_live.launch(q_in, kv_fp8, pt_in, len_in, cu_in, attn_live, lse_live,
                                 scratch_live, d_splits, d_live, scalars=(bucket, table_width))
            else:
                prog_live.launch(q_in, kv_fp8, pt_in, len_in, cu_in, attn_live, lse_live,
                                 scratch_live, d_live, scalars=(bucket, table_width, 8))
            torch.cuda.synchronize()
            if live > 0:
                cu_ref = torch.arange(live + 1, dtype=torch.int32, device=dev)
                if dev_splits:
                    prog_exact.launch(q96_clean[:live].contiguous(), kv_fp8, pt_clean[:live].contiguous(),
                                      len_clean[:live].contiguous(), cu_ref, attn_ref[:live], lse_ref[:live],
                                      scratch_ref, d_splits, scalars=(live, table_width))
                else:
                    prog_exact.launch(q96_clean[:live].contiguous(), kv_fp8, pt_clean[:live].contiguous(),
                                      len_clean[:live].contiguous(), cu_ref, attn_ref[:live], lse_ref[:live],
                                      scratch_ref, scalars=(live, table_width, 8))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(attn_live[:live], attn_ref[:live], f"partial h{head_begin} t{htile} dev={dev_splits} l={live}")
                _assert_f32_bitwise_eq(lse_live[:live], lse_ref[:live], f"partial lse l={live}")
                assert (lse_live[0] == float("-inf")).all()
            if live < bucket:
                assert torch.isnan(attn_live[live:]).all()
                assert torch.isnan(lse_live[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_kimi_mla_draft_live_rows_gpu():
    """Bitwise parity, poisoned tail isolation, and graph replay for all 6 MLA draft compilers."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.kimi_mla import (
        CausalMlaDraftGeometry,
        MlaDraftGeometry,
        compile_mla_draft_attention_aot,
        compile_mla_draft_output_aot,
        compile_mla_draft_output_fp8_weights_aot,
        compile_mla_draft_partial_aot,
        compile_mla_draft_producer_aot,
        compile_mla_draft_producer_fp8_weights_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34404)
    bucket = 64
    cache_pages = 8
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    g_nc = MlaDraftGeometry(window_size=4096, kv_cache="fp8")
    g_nc_full = MlaDraftGeometry(window_size=None, kv_cache="fp8")
    g_c_i8 = CausalMlaDraftGeometry(kv_cache="i8:i8")
    g_c_fp8 = CausalMlaDraftGeometry(kv_cache="fp8")

    x_clean = (torch.randn((bucket, 7168), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    slots_clean = torch.arange(bucket, dtype=torch.int64, device=dev) + 4
    slots_clean[2] = -1
    pos_clean = torch.arange(bucket, dtype=torch.int64, device=dev) + 100
    inv_freq = torch.linspace(0.01, 1.0, 32, dtype=torch.float32, device=dev)
    w_qkv_a = (torch.randn((2112, 7168), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    q_norm = (torch.randn((1536,), device=dev, generator=gen) * 0.5 + 1.0).to(torch.bfloat16)
    kv_norm = (torch.randn((512,), device=dev, generator=gen) * 0.5 + 1.0).to(torch.bfloat16)

    # 1. Draft BF16 producer (both fp8 noncausal h64 and i8:i8 causal h96 covering kernel + kernel_i8!).
    for g in (g_nc, g_c_i8):
        prog_exact = compile_mla_draft_producer_aot(g, max_rows=bucket, live_rows=False)
        prog_live = compile_mla_draft_producer_aot(g, max_rows=bucket, live_rows=True)
        w_q_b = (torch.randn((g.heads * 192, 1536), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        w_uk = (torch.randn((g.heads, 512, 128), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
        cache0 = torch.randint(0, 255, (cache_pages, 64, g.record_bytes), dtype=torch.uint8, device=dev)
        cache_live, cache_ref = cache0.clone(), cache0.clone()
        x_in, slots_in, pos_in = x_clean.clone(), slots_clean.clone(), pos_clean.clone()
        q_live = torch.empty((bucket, g.heads, 576), dtype=torch.bfloat16, device=dev)
        qr_live = torch.empty((bucket, 1536), dtype=torch.bfloat16, device=dev)
        q_ref, qr_ref = torch.empty_like(q_live), torch.empty_like(qr_live)
        sc_live = torch.empty((prog_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
        sc_ref = torch.empty_like(sc_live)
        for live in (0, 1, 4, 16, 31, 64):
            x_in.copy_(x_clean)
            slots_in.copy_(slots_clean)
            pos_in.copy_(pos_clean)
            if live < bucket:
                x_in[live:].fill_(float("nan"))
                slots_in[live:].fill_(99999999)
                pos_in[live:].fill_(-999999)
            cache_live.copy_(cache0)
            q_live.fill_(float("nan"))
            qr_live.fill_(float("nan"))
            d_live.fill_(live)
            prog_live.launch(x_in, slots_in, pos_in, inv_freq, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk,
                             cache_live, q_live, qr_live, sc_live, d_live, scalars=(1.0, bucket))
            torch.cuda.synchronize()
            if live > 0:
                cache_ref.copy_(cache0)
                prog_exact.launch(x_clean[:live].contiguous(), slots_clean[:live].contiguous(),
                                  pos_clean[:live].contiguous(), inv_freq, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk,
                                  cache_ref, q_ref[:live], qr_ref[:live], sc_ref, scalars=(1.0, live))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(q_live[:live], q_ref[:live], f"draft_prod {g.kv_cache} l={live}")
                _assert_bf16_bitwise_eq(qr_live[:live], qr_ref[:live])
                _assert_u8_bitwise_eq(cache_live, cache_ref)
            else:
                _assert_u8_bitwise_eq(cache_live, cache0)
            if live < bucket:
                assert torch.isnan(q_live[live:]).all()
                assert torch.isnan(qr_live[live:]).all()

    # 2. Draft BF16 output + FP8-weights producer & output.
    prog_do_exact = compile_mla_draft_output_aot(g_nc, max_rows=bucket, live_rows=False)
    prog_do_live = compile_mla_draft_output_aot(g_nc, max_rows=bucket, live_rows=True)
    attn_clean = (torch.randn((bucket, 64, 512), device=dev, generator=gen) * 0.1).to(torch.bfloat16)
    w_uv = (torch.randn((64, 128, 512), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_o = (torch.randn((7168, 64 * 128), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    attn_in = attn_clean.clone()
    out_live = torch.empty((bucket, 7168), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty_like(out_live)
    sc_do = torch.empty((prog_do_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    for live in (0, 1, 7, 31, 64):
        attn_in.copy_(attn_clean)
        if live < bucket:
            attn_in[live:].fill_(float("nan"))
        out_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_do_live.launch(attn_in, w_uv, w_o, out_live, sc_do, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            prog_do_exact.launch(attn_clean[:live].contiguous(), w_uv, w_o, out_ref[:live], sc_do, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live])
        if live < bucket:
            assert torch.isnan(out_live[live:]).all()

    # FP8 weights draft producer + output.
    prog_fp_exact = compile_mla_draft_producer_fp8_weights_aot(g_nc, max_rows=bucket, live_rows=False)
    prog_fp_live = compile_mla_draft_producer_fp8_weights_aot(g_nc, max_rows=bucket, live_rows=True)
    w_qkv_fp8 = torch.randint(0, 64, (2112, 7168), dtype=torch.uint8, device=dev)
    s_qkv = torch.full((2112, 7168 // 128), 0.02, dtype=torch.float32, device=dev)
    w_qb_fp8 = torch.randint(0, 64, (64 * 192, 1536), dtype=torch.uint8, device=dev)
    s_qb = torch.full((64 * 192, 12), 0.02, dtype=torch.float32, device=dev)
    w_uk_fp8 = torch.randint(0, 64, (64, 512, 128), dtype=torch.uint8, device=dev)
    s_uk = torch.full((64, 512, 2), 0.02, dtype=torch.float32, device=dev)
    cache0 = torch.randint(0, 255, (cache_pages, 64, g_nc.record_bytes), dtype=torch.uint8, device=dev)
    cache_live, cache_ref = cache0.clone(), cache0.clone()
    x_in, slots_in, pos_in = x_clean.clone(), slots_clean.clone(), pos_clean.clone()
    q_live = torch.empty((bucket, 64, 576), dtype=torch.bfloat16, device=dev)
    qr_live = torch.empty((bucket, 1536), dtype=torch.bfloat16, device=dev)
    q_ref, qr_ref = torch.empty_like(q_live), torch.empty_like(qr_live)
    sc_fp = torch.empty((prog_fp_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    for live in (0, 1, 7, 31, 64):
        x_in.copy_(x_clean)
        slots_in.copy_(slots_clean)
        pos_in.copy_(pos_clean)
        if live < bucket:
            x_in[live:].fill_(float("nan"))
            slots_in[live:].fill_(99999999)
            pos_in[live:].fill_(-999999)
        cache_live.copy_(cache0)
        q_live.fill_(float("nan"))
        qr_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_fp_live.launch(x_in, slots_in, pos_in, inv_freq, w_qkv_fp8, s_qkv, q_norm, kv_norm,
                            w_qb_fp8, s_qb, w_uk_fp8, s_uk, cache_live, q_live, qr_live, sc_fp, d_live,
                            scalars=(1.0, bucket))
        torch.cuda.synchronize()
        if live > 0:
            cache_ref.copy_(cache0)
            prog_fp_exact.launch(x_clean[:live].contiguous(), slots_clean[:live].contiguous(),
                                 pos_clean[:live].contiguous(), inv_freq, w_qkv_fp8, s_qkv, q_norm, kv_norm,
                                 w_qb_fp8, s_qb, w_uk_fp8, s_uk, cache_ref, q_ref[:live], qr_ref[:live], sc_fp,
                                 scalars=(1.0, live))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(q_live[:live], q_ref[:live], f"draft_prod_fp8 l={live}")
            _assert_bf16_bitwise_eq(qr_live[:live], qr_ref[:live])
            _assert_u8_bitwise_eq(cache_live, cache_ref)
        else:
            _assert_u8_bitwise_eq(cache_live, cache0)
        if live < bucket:
            assert torch.isnan(q_live[live:]).all()

    prog_fo_exact = compile_mla_draft_output_fp8_weights_aot(g_nc, max_rows=bucket, live_rows=False)
    prog_fo_live = compile_mla_draft_output_fp8_weights_aot(g_nc, max_rows=bucket, live_rows=True)
    w_uv_fp8 = torch.randint(0, 64, (64, 128, 512), dtype=torch.uint8, device=dev)
    s_uv = torch.full((64, 128, 8), 0.02, dtype=torch.float32, device=dev)
    w_o_fp8 = torch.randint(0, 64, (7168, 64 * 128), dtype=torch.uint8, device=dev)
    s_o = torch.full((7168, 64), 0.02, dtype=torch.float32, device=dev)
    for live in (0, 1, 16, 31, 64):
        attn_in.copy_(attn_clean)
        if live < bucket:
            attn_in[live:].fill_(float("nan"))
        out_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_fo_live.launch(attn_in, w_uv_fp8, s_uv, w_o_fp8, s_o, out_live, sc_do, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            prog_fo_exact.launch(attn_clean[:live].contiguous(), w_uv_fp8, s_uv, w_o_fp8, s_o,
                                 out_ref[:live], sc_do, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live], f"draft_out_fp8 l={live}")
        if live < bucket:
            assert torch.isnan(out_live[live:]).all()

    # 3. Draft attention (noncausal w4096 + causal w1024) + draft partial (explicit intervals) + graph replay.
    num_pages, table_width, max_context = 16, 8, 4096
    kv_fp8 = torch.randint(0, 64, (num_pages, 64, g_nc.record_bytes), dtype=torch.uint8, device=dev)
    kv_fp8[:, :, 512:528].view(torch.float32).fill_(0.05)
    pt_clean = torch.randint(0, num_pages, (bucket, table_width), dtype=torch.int32, device=dev)
    len_clean = torch.randint(32, table_width * 64, (bucket,), dtype=torch.int32, device=dev)

    for g in (g_nc, g_c_fp8):
        prog_da_exact = compile_mla_draft_attention_aot(g, max_rows=bucket, max_context=max_context, live_rows=False)
        prog_da_live = compile_mla_draft_attention_aot(g, max_rows=bucket, max_context=max_context, live_rows=True)
        splits = prog_da_live.geometry["num_splits"]
        qd_clean = (torch.randn((bucket, g.heads, 576), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        qd_in, pt_in, len_in = qd_clean.clone(), pt_clean.clone(), len_clean.clone()
        cu_in = torch.empty((bucket + 1,), dtype=torch.int32, device=dev)
        a_live = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
        l_live = torch.empty((bucket, g.heads), dtype=torch.float32, device=dev)
        a_ref, l_ref = torch.empty_like(a_live), torch.empty_like(l_live)
        sc_da = torch.empty((max(16, prog_da_live.scratch_bytes(bucket)["scratch"]),), dtype=torch.uint8, device=dev)
        for live in (0, 1, 7, 31, 64):
            qd_in.copy_(qd_clean)
            pt_in.copy_(pt_clean)
            len_in.copy_(len_clean)
            cu_host = list(range(live + 1)) + [live] * (bucket - live)
            cu_in.copy_(torch.tensor(cu_host, dtype=torch.int32, device=dev))
            if live < bucket:
                qd_in[live:].fill_(float("nan"))
                pt_in[live:].fill_(99999999)
                len_in[live:].fill_(99999999)
            a_live.fill_(float("nan"))
            l_live.fill_(float("nan"))
            d_live.fill_(live)
            prog_da_live.launch(qd_in, kv_fp8, pt_in, len_in, cu_in, a_live, l_live, sc_da, d_live,
                                scalars=(bucket, bucket, table_width, splits, 192 ** -0.5))
            torch.cuda.synchronize()
            if live > 0:
                cu_ref = torch.arange(live + 1, dtype=torch.int32, device=dev)
                prog_da_exact.launch(qd_clean[:live].contiguous(), kv_fp8, pt_clean[:live].contiguous(),
                                     len_clean[:live].contiguous(), cu_ref, a_ref[:live], l_ref[:live], sc_da,
                                     scalars=(live, live, table_width, splits, 192 ** -0.5))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(a_live[:live], a_ref[:live], f"draft_attn h{g.heads} l={live}")
                _assert_f32_bitwise_eq(l_live[:live], l_ref[:live])
            if live < bucket:
                assert torch.isnan(a_live[live:]).all()
                assert torch.isnan(l_live[live:]).all()

    # Draft context partial with explicit intervals + frozen graph replay.
    prog_dp_exact = compile_mla_draft_partial_aot(g_nc_full, max_rows=bucket, max_context=max_context,
                                                  num_splits=16, live_rows=False)
    prog_dp_live = compile_mla_draft_partial_aot(g_nc_full, max_rows=bucket, max_context=max_context,
                                                 num_splits=16, live_rows=True)
    qd_clean = (torch.randn((bucket, 64, 576), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    intervals_clean = torch.stack([
        torch.randint(0, 64, (bucket,), dtype=torch.int32, device=dev),
        torch.randint(96, table_width * 64, (bucket,), dtype=torch.int32, device=dev),
    ], dim=1).contiguous()
    intervals_clean[0] = torch.tensor([10, 10], dtype=torch.int32, device=dev)  # Empty visible interval.
    qd_in, pt_in, int_in = qd_clean.clone(), pt_clean.clone(), intervals_clean.clone()
    cu_in = torch.arange(bucket + 1, dtype=torch.int32, device=dev)
    a_live = torch.empty((bucket, 64, 512), dtype=torch.bfloat16, device=dev)
    l_live = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
    a_ref, l_ref = torch.empty_like(a_live), torch.empty_like(l_live)
    sc_dp = torch.empty((prog_dp_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    with kernel_resolution_guard("kimi_draft_partial_graph"):
        d_live.fill_(bucket)
        prog_dp_live.launch(qd_in, kv_fp8, pt_in, int_in, cu_in, a_live, l_live, sc_dp, d_live,
                            scalars=(bucket, table_width, 8, 192 ** -0.5))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_dp_live.launch(qd_in, kv_fp8, pt_in, int_in, cu_in, a_live, l_live, sc_dp, d_live,
                                scalars=(bucket, table_width, 8, 192 ** -0.5))
        for live in _graph_seq_for(bucket):
            def _setup():
                qd_in.copy_(qd_clean)
                pt_in.copy_(pt_clean)
                int_in.copy_(intervals_clean)
                if live < bucket:
                    qd_in[live:].fill_(float("nan"))
                    pt_in[live:].fill_(99999999)
                    int_in[live:].fill_(99999999)
                a_live.fill_(float("nan"))
                l_live.fill_(float("nan"))
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            if live > 0:
                cu_ref = torch.arange(live + 1, dtype=torch.int32, device=dev)
                prog_dp_exact.launch(qd_clean[:live].contiguous(), kv_fp8, pt_clean[:live].contiguous(),
                                     intervals_clean[:live].contiguous(), cu_ref, a_ref[:live], l_ref[:live], sc_dp,
                                     scalars=(live, table_width, 8, 192 ** -0.5))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(a_live[:live], a_ref[:live])
                _assert_f32_bitwise_eq(l_live[:live], l_ref[:live])
            if live < bucket:
                assert torch.isnan(a_live[live:]).all()
                assert torch.isnan(l_live[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_kimi_dsa_live_rows_gpu():
    """Bitwise parity, multi-chunk m128 live bounds, sentinel slots, and graph replay for all 6 kimi_dsa compilers."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.kimi_dsa import (
        KimiDsaGeometry,
        compile_kimi_context_index_topk_aot,
        compile_kimi_index_post_aot,
        compile_kimi_index_producer_aot,
        compile_kimi_index_topk_aot,
        compile_kimi_sparse_mla_aot,
        compile_kimi_sparse_mla_partial_aot,
    )
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34405)
    bucket = 64
    dsa_g = KimiDsaGeometry()
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    cache_pages = 8
    cos_sin = torch.zeros((256, 64), dtype=torch.float32, device=dev)
    k_w = (torch.randn((128,), device=dev, generator=gen) * 0.5 + 1.0).to(torch.bfloat16)
    k_b = (torch.randn((128,), device=dev, generator=gen) * 0.1).to(torch.bfloat16)
    pos_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots_clean = torch.arange(bucket, dtype=torch.int64, device=dev) + 8
    slots_clean[1] = -1  # Live sentinel slot skips index cache write.

    # 1. compile_kimi_index_post_aot.
    prog_post_exact = compile_kimi_index_post_aot(dsa_g, max_rows=bucket, live_rows=False)
    prog_post_live = compile_kimi_index_post_aot(dsa_g, max_rows=bucket, live_rows=True)
    iq_clean = (torch.randn((bucket, 32, 128), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    kw_clean = (torch.randn((bucket, 160), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    cache0 = torch.randint(0, 64, (cache_pages, 8448), dtype=torch.uint8, device=dev)
    cache_live, cache_ref = cache0.clone(), cache0.clone()
    iq_in, kw_in, pos_in, slots_in = iq_clean.clone(), kw_clean.clone(), pos_clean.clone(), slots_clean.clone()
    qfp8_live = torch.empty((bucket, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
    hw_live = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
    qfp8_ref, hw_ref = torch.empty_like(qfp8_live), torch.empty_like(hw_live)
    for live in (0, 1, 3, 7, 31, 64):
        iq_in.copy_(iq_clean)
        kw_in.copy_(kw_clean)
        pos_in.copy_(pos_clean)
        slots_in.copy_(slots_clean)
        if live < bucket:
            iq_in[live:].fill_(float("nan"))
            kw_in[live:].fill_(float("nan"))
            pos_in[live:].fill_(-999999)
            slots_in[live:].fill_(99999999)
        cache_live.copy_(cache0)
        qfp8_live.view(torch.uint8).fill_(0xAB)
        hw_live.fill_(float("nan"))
        d_live.fill_(live)
        prog_post_live.launch(iq_in, kw_in, pos_in, slots_in, cos_sin, k_w, k_b, qfp8_live, hw_live,
                              cache_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            cache_ref.copy_(cache0)
            prog_post_exact.launch(iq_clean[:live].contiguous(), kw_clean[:live].contiguous(),
                                   pos_clean[:live].contiguous(), slots_clean[:live].contiguous(),
                                   cos_sin, k_w, k_b, qfp8_ref[:live], hw_ref[:live], cache_ref, scalars=(live,))
            torch.cuda.synchronize()
            _assert_u8_bitwise_eq(qfp8_live[:live], qfp8_ref[:live], f"index_post qfp8 l={live}")
            _assert_f32_bitwise_eq(hw_live[:live], hw_ref[:live], f"index_post hw l={live}")
            _assert_u8_bitwise_eq(cache_live, cache_ref, f"index_post cache l={live}")
        else:
            _assert_u8_bitwise_eq(cache_live, cache0)
        if live < bucket:
            assert (qfp8_live[live:].view(torch.uint8) == 0xAB).all()
            assert torch.isnan(hw_live[live:]).all()

    # 2. compile_kimi_index_producer_aot + frozen graph replay.
    prog_ip_exact = compile_kimi_index_producer_aot(dsa_g, max_rows=bucket, live_rows=False)
    prog_ip_live = compile_kimi_index_producer_aot(dsa_g, max_rows=bucket, live_rows=True)
    x_clean = (torch.randn((bucket, 7168), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    qr_clean = (torch.randn((bucket, 1536), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_iq = (torch.randn((4096, 1536), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    w_ik = (torch.randn((160, 7168), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    x_in, qr_in = x_clean.clone(), qr_clean.clone()
    sc_ip = torch.empty((prog_ip_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    with kernel_resolution_guard("kimi_index_producer_graph"):
        d_live.fill_(bucket)
        prog_ip_live.launch(x_in, qr_in, pos_in, slots_in, cos_sin, w_iq, w_ik, k_w, k_b,
                            cache_live, qfp8_live, hw_live, sc_ip, d_live, scalars=(bucket,))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_ip_live.launch(x_in, qr_in, pos_in, slots_in, cos_sin, w_iq, w_ik, k_w, k_b,
                                cache_live, qfp8_live, hw_live, sc_ip, d_live, scalars=(bucket,))
        for live in _graph_seq_for(bucket):
            def _setup():
                x_in.copy_(x_clean)
                qr_in.copy_(qr_clean)
                pos_in.copy_(pos_clean)
                slots_in.copy_(slots_clean)
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                    qr_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(-999999)
                    slots_in[live:].fill_(99999999)
                cache_live.copy_(cache0)
                qfp8_live.view(torch.uint8).fill_(0xAB)
                hw_live.fill_(float("nan"))
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            if live > 0:
                cache_ref.copy_(cache0)
                prog_ip_exact.launch(x_clean[:live].contiguous(), qr_clean[:live].contiguous(),
                                     pos_clean[:live].contiguous(), slots_clean[:live].contiguous(),
                                     cos_sin, w_iq, w_ik, k_w, k_b, cache_ref, qfp8_ref[:live],
                                     hw_ref[:live], sc_ip, scalars=(live,))
                torch.cuda.synchronize()
                _assert_u8_bitwise_eq(qfp8_live[:live], qfp8_ref[:live], f"index_prod qfp8 l={live}")
                _assert_f32_bitwise_eq(hw_live[:live], hw_ref[:live], f"index_prod hw l={live}")
                _assert_u8_bitwise_eq(cache_live, cache_ref, f"index_prod cache l={live}")
            else:
                _assert_u8_bitwise_eq(cache_live, cache0)
            if live < bucket:
                assert (qfp8_live[live:].view(torch.uint8) == 0xAB).all()
                assert torch.isnan(hw_live[live:]).all()

    # 3. compile_kimi_index_topk_aot & compile_kimi_context_index_topk_aot.
    max_pages = 16
    table_w = 8
    prog_tk_exact = compile_kimi_index_topk_aot(dsa_g, max_rows=bucket, max_pages=max_pages, mode="decode", live_rows=False)
    prog_tk_live = compile_kimi_index_topk_aot(dsa_g, max_rows=bucket, max_pages=max_pages, mode="decode", live_rows=True)
    prog_stk_exact = compile_kimi_context_index_topk_aot(dsa_g, max_rows=bucket, max_pages=max_pages, mode="decode", live_rows=False)
    prog_stk_live = compile_kimi_context_index_topk_aot(dsa_g, max_rows=bucket, max_pages=max_pages, mode="decode", live_rows=True)

    # Populate valid index cache pages via index_post.
    idx_cache = torch.zeros((max_pages, 8448), dtype=torch.uint8, device=dev)
    idx_cache[:, : 64 * 128].copy_(torch.randint(0, 64, (max_pages, 64 * 128), dtype=torch.uint8, device=dev))
    idx_cache[:, 64 * 128 :].view(torch.float32).fill_(0.05)
    qfp8_clean = torch.randint(0, 64, (bucket, 32, 128), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    hw_clean = torch.randn((bucket, 32), dtype=torch.float32, device=dev, generator=gen) * 0.25
    pt_clean = torch.randint(0, max_pages, (bucket, table_w), dtype=torch.int32, device=dev)
    len_clean = torch.randint(32, table_w * 64, (bucket,), dtype=torch.int32, device=dev)
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count

    qfp8_in, hw_in, pt_in, len_in = qfp8_clean.clone(), hw_clean.clone(), pt_clean.clone(), len_clean.clone()
    out_idx_live = torch.empty((bucket, 2048), dtype=torch.int32, device=dev)
    out_idx_ref = torch.empty_like(out_idx_live)
    out_sc_live = torch.empty((bucket, 2048), dtype=torch.float32, device=dev)
    out_sc_ref = torch.empty_like(out_sc_live)
    sc_tk_live = torch.zeros((prog_tk_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_tk_ref = torch.zeros_like(sc_tk_live)
    sc_stk_live = torch.zeros((prog_stk_live.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    sc_stk_ref = torch.zeros_like(sc_stk_live)

    for live in (0, 1, 7, 31, 64):
        qfp8_in.copy_(qfp8_clean)
        hw_in.copy_(hw_clean)
        pt_in.copy_(pt_clean)
        len_in.copy_(len_clean)
        if live < bucket:
            hw_in[live:].fill_(float("nan"))
            pt_in[live:].fill_(99999999)
            len_in[live:].fill_(99999999)
        out_idx_live.fill_(-777)
        out_sc_live.fill_(float("nan"))
        d_live.fill_(live)
        tk_scalars = (bucket, table_w, table_w, sm_count) if len(prog_tk_live.scalars) == 4 else (bucket, table_w, table_w)
        prog_tk_live.launch(qfp8_in, hw_in, idx_cache, pt_in, len_in, out_idx_live, sc_tk_live, d_live, scalars=tk_scalars)
        torch.cuda.synchronize()
        if live > 0:
            tk_ref_scalars = (live, table_w, table_w, sm_count) if len(prog_tk_exact.scalars) == 4 else (live, table_w, table_w)
            prog_tk_exact.launch(qfp8_clean[:live].contiguous(), hw_clean[:live].contiguous(), idx_cache,
                                 pt_clean[:live].contiguous(), len_clean[:live].contiguous(),
                                 out_idx_ref[:live], sc_tk_ref, scalars=tk_ref_scalars)
            torch.cuda.synchronize()
            assert torch.equal(out_idx_live[:live], out_idx_ref[:live]), f"index_topk l={live}"
        if live < bucket:
            assert (out_idx_live[live:] == -777).all()

        # Scored context topk.
        out_idx_live.fill_(-777)
        out_sc_live.fill_(float("nan"))
        prog_stk_live.launch(qfp8_in, hw_in, idx_cache, pt_in, len_in, out_idx_live, out_sc_live,
                             sc_stk_live, d_live, scalars=(bucket, table_w, table_w, 1, 0, max_pages))
        torch.cuda.synchronize()
        if live > 0:
            prog_stk_exact.launch(qfp8_clean[:live].contiguous(), hw_clean[:live].contiguous(), idx_cache,
                                  pt_clean[:live].contiguous(), len_clean[:live].contiguous(),
                                  out_idx_ref[:live], out_sc_ref[:live], sc_stk_ref,
                                  scalars=(live, table_w, table_w, 1, 0, max_pages))
            torch.cuda.synchronize()
            assert torch.equal(out_idx_live[:live], out_idx_ref[:live]), f"scored_topk idx l={live}"
            _assert_f32_bitwise_eq(out_sc_live[:live], out_sc_ref[:live], f"scored_topk scores l={live}")
        if live < bucket:
            assert (out_idx_live[live:] == -777).all()
            assert torch.isnan(out_sc_live[live:]).all()

    # 4. compile_kimi_sparse_mla_aot & compile_kimi_sparse_mla_partial_aot across BOTH m64 and multi-chunk m128!
    g48_k31 = KimiMlaGeometry(heads=48, kv_cache="fp8", norm_eps=1e-5)
    g96_k31 = KimiMlaGeometry(heads=96, kv_cache="fp8", norm_eps=1e-5)
    pool_tokens = 2048
    kv_pool = torch.randint(0, 64, (pool_tokens, g48_k31.record_bytes), dtype=torch.uint8, device=dev)
    kv_pool[:, 512:528].view(torch.float32).fill_(0.05)

    for cap, live_vals in ((64, (0, 1, 7, 31, 64)), (128, (0, 1, 31, 64, 70, 128))):
        prog_sm_exact = compile_kimi_sparse_mla_aot(g48_k31, max_rows=cap, row_chunk_size=64, live_rows=False)
        prog_sm_live = compile_kimi_sparse_mla_aot(g48_k31, max_rows=cap, row_chunk_size=64, live_rows=True)
        qs_clean = (torch.randn((cap, 48, 576), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        idx_clean = torch.randint(0, pool_tokens, (cap, 2048), dtype=torch.int32, device=dev)
        sl_clean = torch.randint(16, 256, (cap,), dtype=torch.int32, device=dev)
        qs_in, idx_in, sl_in = qs_clean.clone(), idx_clean.clone(), sl_clean.clone()
        cu_dummy = torch.arange(cap + 1, dtype=torch.int32, device=dev)
        a_live = torch.empty((cap, 48, 512), dtype=torch.bfloat16, device=dev)
        l_live = torch.empty((cap, 48), dtype=torch.float32, device=dev)
        a_ref, l_ref = torch.empty_like(a_live), torch.empty_like(l_live)
        sc_sm = torch.empty((prog_sm_live.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device=dev)
        for live in live_vals:
            qs_in.copy_(qs_clean)
            idx_in.copy_(idx_clean)
            sl_in.copy_(sl_clean)
            if live < cap:
                qs_in[live:].fill_(float("nan"))
                idx_in[live:].fill_(99999999)
                sl_in[live:].fill_(99999999)
            a_live.fill_(float("nan"))
            l_live.fill_(float("nan"))
            d_live.fill_(live)
            prog_sm_live.launch(qs_in, kv_pool, idx_in, sl_in, cu_dummy, a_live, l_live, sc_sm, d_live,
                                scalars=(cap, cap, 2048, 16))
            torch.cuda.synchronize()
            if live > 0:
                prog_sm_exact.launch(qs_clean[:live].contiguous(), kv_pool, idx_clean[:live].contiguous(),
                                     sl_clean[:live].contiguous(), cu_dummy[: live + 1], a_ref[:live], l_ref[:live],
                                     sc_sm, scalars=(live, live, 2048, 16))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(a_live[:live], a_ref[:live], f"sparse_mla cap={cap} l={live}")
                _assert_f32_bitwise_eq(l_live[:live], l_ref[:live], f"sparse_mla lse cap={cap} l={live}")
            if live < cap:
                assert torch.isnan(a_live[live:]).all()
                assert torch.isnan(l_live[live:]).all()

        # Sparse MLA partial (head_begin=48 on cap=128 exercises multi-chunk + head offset + empty row 0!).
        prog_sp_exact = compile_kimi_sparse_mla_partial_aot(
            g96_k31, max_rows=cap, head_begin=48 if cap == 128 else 0, row_chunk_size=64, live_rows=False)
        prog_sp_live = compile_kimi_sparse_mla_partial_aot(
            g96_k31, max_rows=cap, head_begin=48 if cap == 128 else 0, row_chunk_size=64, live_rows=True)
        q96_clean = (torch.randn((cap, 96, 576), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        sl_p_clean = sl_clean.clone()
        sl_p_clean[0] = 0  # Empty local parity shard on live row 0.
        q96_in, sl_p_in = q96_clean.clone(), sl_p_clean.clone()
        sc_sp = torch.empty((prog_sp_live.scratch_bytes(cap)["scratch"],), dtype=torch.uint8, device=dev)
        for live in live_vals:
            q96_in.copy_(q96_clean)
            idx_in.copy_(idx_clean)
            sl_p_in.copy_(sl_p_clean)
            if live < cap:
                q96_in[live:].fill_(float("nan"))
                idx_in[live:].fill_(99999999)
                sl_p_in[live:].fill_(99999999)
            a_live.fill_(float("nan"))
            l_live.fill_(float("nan"))
            d_live.fill_(live)
            prog_sp_live.launch(q96_in, kv_pool, idx_in, sl_p_in, cu_dummy, a_live, l_live, sc_sp, d_live,
                                scalars=(cap, 2048, 16))
            torch.cuda.synchronize()
            if live > 0:
                prog_sp_exact.launch(q96_clean[:live].contiguous(), kv_pool, idx_clean[:live].contiguous(),
                                     sl_p_clean[:live].contiguous(), cu_dummy[: live + 1], a_ref[:live], l_ref[:live],
                                     sc_sp, scalars=(live, 2048, 16))
                torch.cuda.synchronize()
                _assert_bf16_bitwise_eq(a_live[:live], a_ref[:live], f"sparse_partial cap={cap} l={live}")
                _assert_f32_bitwise_eq(l_live[:live], l_ref[:live], f"sparse_partial lse cap={cap} l={live}")
                assert (l_live[0] == float("-inf")).all()
            if live < cap:
                assert torch.isnan(a_live[live:]).all()
                assert torch.isnan(l_live[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_kimi_kda_pad_sentinel_and_bucket_sweep_gpu():
    """End-to-end verification of Kimi KDA state pad sentinel (slot=-1 & row>=live_rows) across buckets {4,8,16,32,64}."""
    import torch
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd._kda_contract import KDAGeometry
    from b12x.integration.cuteafd.kimi_split import compile_kimi_kda_core_aot

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(34406)
    g = KDAGeometry(hidden=7168, kda_heads=48)
    h, d, heads, aux = g.hidden, g.kda_width, g.kda_heads, 128 + g.kda_heads
    prog_exact = compile_kimi_kda_core_aot(g, max_rows=64, decode=True, live_rows=False)
    prog_live = compile_kimi_kda_core_aot(g, max_rows=64, decode=True, live_rows=True)

    x_clean = (torch.randn((64, h), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    q_clean = (torch.randn((64, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    k_clean = (torch.randn((64, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    v_clean = (torch.randn((64, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    gate_clean = (torch.randn((64, d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    w_fab = (torch.randn((aux, h), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    w_f = (torch.randn((1, d, 128), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    conv_w = torch.randn((3 * d, 4), dtype=torch.float32, device=dev, generator=gen) * 0.05
    a_log = torch.randn((heads,), dtype=torch.float32, device=dev, generator=gen) * 0.05
    dt_bias = torch.randn((d,), dtype=torch.float32, device=dev, generator=gen) * 0.05
    o_norm = torch.randn((128,), dtype=torch.float32, device=dev, generator=gen) * 0.5 + 1.0

    state0 = torch.randn((4, heads, 128, 128), dtype=torch.float32, device=dev, generator=gen) * 0.025
    conv0 = (torch.randn((4, 3, 3 * d), device=dev, generator=gen) * 0.025).to(torch.bfloat16)
    beta_off, proj_off, replay_bytes = kda_replay_layout(heads, 3 * d, 64)
    scratch = torch.empty((prog_live.scratch_bytes(64)["scratch"],), dtype=torch.uint8, device=dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    for bucket in BUCKETS:
        x_in = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
        q_in = torch.empty((bucket, d), dtype=torch.bfloat16, device=dev)
        k_in = torch.empty((bucket, d), dtype=torch.bfloat16, device=dev)
        v_in = torch.empty((bucket, d), dtype=torch.bfloat16, device=dev)
        g_in = torch.empty((bucket, d), dtype=torch.bfloat16, device=dev)
        slots_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        first_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        out_live = torch.empty((bucket, d), dtype=torch.bfloat16, device=dev)
        out_ref = torch.empty_like(out_live)
        state_live, state_ref = state0.clone(), state0.clone()
        conv_live, conv_ref = conv0.clone(), conv0.clone()
        replay_live = torch.empty((replay_bytes // 4,), dtype=torch.float32, device=dev)
        replay_ref = torch.empty_like(replay_live)

        for spec in (0, 1):
            for live in _live_sweep_for(bucket):
                x_in.copy_(x_clean[:bucket])
                q_in.copy_(q_clean[:bucket])
                k_in.copy_(k_clean[:bucket])
                v_in.copy_(v_clean[:bucket])
                g_in.copy_(gate_clean[:bucket])
                if live > 0:
                    # KDA contract: each sequence's rows are contiguous with matching seq_first.
                    sl = torch.zeros((live,), dtype=torch.int32, device=dev)
                    sf = torch.zeros((live,), dtype=torch.int32, device=dev)
                    if live == 2:
                        sl[1] = -1
                        sf[1] = 1
                    elif live >= 3:
                        mid = live // 2
                        sl[:mid] = 0
                        sf[:mid] = 0
                        sl[mid : live - 1] = 1
                        sf[mid : live - 1] = mid
                        sl[live - 1] = -1  # Pad sentinel inside live rows.
                        sf[live - 1] = live - 1
                    slots_in[:live].copy_(sl)
                    first_in[:live].copy_(sf)
                if live < bucket:
                    x_in[live:].fill_(float("nan"))
                    q_in[live:].fill_(float("nan"))
                    k_in[live:].fill_(float("nan"))
                    v_in[live:].fill_(float("nan"))
                    g_in[live:].fill_(float("nan"))
                    slots_in[live:].fill_(999999)
                    first_in[live:].fill_(-999)
                state_live.copy_(state0)
                conv_live.copy_(conv0)
                out_live.fill_(float("nan"))
                replay_live.view(torch.uint16).fill_(0x7FC1)
                d_live.fill_(live)
                prog_live.launch(
                    x_in, q_in, k_in, v_in, g_in, w_fab, w_f, conv_w, a_log, dt_bias, o_norm,
                    conv_live, state_live, slots_in, first_in, out_live, replay_live, scratch, d_live,
                    scalars=(bucket, spec),
                )
                torch.cuda.synchronize()
                if live == 0:
                    assert torch.isnan(out_live).all()
                    _assert_u8_bitwise_eq(state_live, state0)
                    _assert_u8_bitwise_eq(conv_live, conv0)
                    assert (replay_live.view(torch.uint16) == 0x7FC1).all()
                else:
                    state_ref.copy_(state0)
                    conv_ref.copy_(conv0)
                    out_ref.fill_(float("nan"))
                    replay_ref.view(torch.uint16).fill_(0x7FC1)
                    prog_exact.launch(
                        x_clean[:live].contiguous(), q_clean[:live].contiguous(), k_clean[:live].contiguous(),
                        v_clean[:live].contiguous(), gate_clean[:live].contiguous(), w_fab, w_f, conv_w,
                        a_log, dt_bias, o_norm, conv_ref, state_ref, slots_in[:live].contiguous(),
                        first_in[:live].contiguous(), out_ref[:live], replay_ref, scratch,
                        scalars=(live, spec),
                    )
                    torch.cuda.synchronize()
                    _assert_bf16_bitwise_eq(out_live[:live], out_ref[:live], f"kda b={bucket} s={spec} l={live}")
                    _assert_u8_bitwise_eq(state_live, state_ref, f"kda state b={bucket} s={spec} l={live}")
                    _assert_u8_bitwise_eq(conv_live, conv_ref, f"kda conv b={bucket} s={spec} l={live}")
                    # Unused slots 2 and 3 must never be written.
                    _assert_u8_bitwise_eq(state_live[2:], state0[2:])
                    _assert_u8_bitwise_eq(conv_live[2:], conv0[2:])
                    if spec == 1:
                        _assert_u8_bitwise_eq(state_live, state0)
                        _assert_u8_bitwise_eq(conv_live, conv0)
                        _assert_u8_bitwise_eq(replay_live, replay_ref, f"kda replay b={bucket} l={live}")
                        # Verify padded rows in all three replay sections stayed untouched.
                        rb = replay_live.view(torch.uint8)
                        kdv_u16 = rb[:beta_off].view(torch.uint16).view(64, -1)
                        beta_u16 = rb[beta_off:proj_off].view(torch.uint16).view(64, -1)
                        proj_u16 = rb[proj_off:].view(torch.uint16).view(64, -1)
                        if live < 64:
                            assert (kdv_u16[live:] == 0x7FC1).all()
                            assert (beta_u16[live:] == 0x7FC1).all()
                            assert (proj_u16[live:] == 0x7FC1).all()
                    else:
                        assert (replay_live.view(torch.uint16) == 0x7FC1).all()
                    if live < bucket:
                        assert torch.isnan(out_live[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_kimi_64bit_big_pid_pool_addressing_gpu():
    """Verify Int64 pool-scaled offsets past 2^31 bytes on packed_rank_norm, dense_mla, sparse_mla, and index_post."""
    import torch
    from b12x.integration.cuteafd.kimi_dsa import (
        KimiDsaGeometry,
        compile_kimi_index_post_aot,
        compile_kimi_sparse_mla_aot,
    )
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_dense_mla_aot,
        compile_kimi_mla_packed_rank_norm_aot,
    )

    dev = torch.device("cuda")
    free_bytes, _ = torch.cuda.mem_get_info(dev)
    if free_bytes < 4 * 1024**3:
        pytest.skip("Need >= 4 GiB free GPU memory for >2 GiB 64-bit big-pid pool test")

    g_fp8 = KimiMlaGeometry(heads=48, kv_cache="fp8")
    g_k31 = KimiMlaGeometry(heads=48, kv_cache="fp8", norm_eps=1e-5)
    record_bytes = g_fp8.record_bytes  # 656
    page_bytes = 64 * record_bytes  # 41984
    # Pick a high page id strictly past 2^31 bytes (51200 * 41984 = 2,149,580,800 > 2^31 - 1).
    high_page = (1 << 31) // page_bytes + 4
    total_pages = high_page + 2
    high_slot = high_page * 64 + 7

    pool = torch.empty((total_pages, 64, record_bytes), dtype=torch.uint8, device=dev)
    pool[high_page].zero_()
    pool[high_page, :, 512:528].view(torch.float32).fill_(0.05)

    bucket = 8
    live = 2
    d_live = torch.tensor([live], dtype=torch.uint32, device=dev)
    qkv = torch.ones((bucket, 2112), dtype=torch.bfloat16, device=dev) * 0.25
    qkv[live:].fill_(float("nan"))
    q_norm = torch.ones((1536,), dtype=torch.bfloat16, device=dev)
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([high_slot, high_slot + 1] + [99999999] * (bucket - live), dtype=torch.int64, device=dev)
    q_resid = torch.empty((bucket, 1536), dtype=torch.bfloat16, device=dev)

    # 1. packed_rank_norm writes past 2 GiB offset cleanly.
    prog_rn = compile_kimi_mla_packed_rank_norm_aot(KimiMlaGeometry(heads=96, kv_cache="fp8"), max_rows=4096, live_rows=True)
    prog_rn.launch(qkv, q_norm, kv_norm, slots, q_resid, pool, d_live, scalars=(bucket,))
    torch.cuda.synchronize()
    assert torch.isfinite(q_resid[:live]).all()
    assert int(pool[high_page, 7].sum().item()) > 0

    # 2. dense_mla reads from high_page past 2 GiB offset cleanly.
    prog_dm = compile_kimi_dense_mla_aot(g_fp8, max_rows=bucket, max_context=4096, mode="decode", live_rows=True)
    query = torch.ones((bucket, 48, 576), dtype=torch.bfloat16, device=dev) * 0.1
    query[live:].fill_(float("nan"))
    pt = torch.full((bucket, 2), high_page, dtype=torch.int32, device=dev)
    pt[live:].fill_(99999999)
    lens = torch.tensor([16, 16] + [99999999] * (bucket - live), dtype=torch.int32, device=dev)
    cu = torch.tensor([0, 1, 2] + [2] * (bucket - 2), dtype=torch.int32, device=dev)
    attn_out = torch.empty((bucket, 48, 512), dtype=torch.bfloat16, device=dev)
    lse_out = torch.empty((bucket, 48), dtype=torch.float32, device=dev)
    sc_dm = torch.empty((max(16, prog_dm.scratch_bytes(bucket)["scratch"]),), dtype=torch.uint8, device=dev)
    prog_dm.launch(query, pool, pt, lens, cu, attn_out, lse_out, sc_dm, d_live,
                   scalars=(bucket, bucket, 2, prog_dm.geometry["num_splits"]))
    torch.cuda.synchronize()
    assert torch.isfinite(attn_out[:live]).all() and torch.isfinite(lse_out[:live]).all()

    # 3. sparse_mla reads physical token high_slot past 2 GiB offset cleanly.
    prog_sm = compile_kimi_sparse_mla_aot(g_k31, max_rows=bucket, row_chunk_size=64, live_rows=True)
    pt_s = torch.full((bucket, 2048), high_slot, dtype=torch.int32, device=dev)
    pt_s[live:].fill_(99999999)
    sc_sm = torch.empty((prog_sm.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)
    prog_sm.launch(query, pool.view(-1, record_bytes), pt_s, lens, cu, attn_out, lse_out, sc_sm, d_live,
                   scalars=(bucket, bucket, 2048, 16))
    torch.cuda.synchronize()
    assert torch.isfinite(attn_out[:live]).all() and torch.isfinite(lse_out[:live]).all()
    del pool
    torch.cuda.empty_cache()

    # 4. index_post writes past 2 GiB offset cleanly (page_bytes=8448).
    idx_page_bytes = 8448
    idx_high_page = (1 << 31) // idx_page_bytes + 4
    idx_high_slot = idx_high_page * 64 + 5
    idx_pool = torch.empty((idx_high_page + 2, idx_page_bytes), dtype=torch.uint8, device=dev)
    idx_pool[idx_high_page].zero_()
    prog_ip = compile_kimi_index_post_aot(KimiDsaGeometry(), max_rows=bucket, live_rows=True)
    iq = torch.ones((bucket, 32, 128), dtype=torch.bfloat16, device=dev) * 0.25
    kw = torch.ones((bucket, 160), dtype=torch.bfloat16, device=dev) * 0.25
    iq[live:].fill_(float("nan"))
    kw[live:].fill_(float("nan"))
    pos = torch.zeros((bucket,), dtype=torch.int64, device=dev)
    islots = torch.tensor([idx_high_slot, idx_high_slot + 1] + [99999999] * (bucket - live), dtype=torch.int64, device=dev)
    cs = torch.zeros((8, 64), dtype=torch.float32, device=dev)
    k_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    k_b = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    qfp8 = torch.empty((bucket, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
    hw = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
    prog_ip.launch(iq, kw, pos, islots, cs, k_w, k_b, qfp8, hw, idx_pool, d_live, scalars=(bucket,))
    torch.cuda.synchronize()
    assert torch.isfinite(hw[:live]).all()
    assert float(idx_pool[idx_high_page, 64 * 128 :].view(torch.float32)[5].item()) > 0.0
    del idx_pool
    torch.cuda.empty_cache()
