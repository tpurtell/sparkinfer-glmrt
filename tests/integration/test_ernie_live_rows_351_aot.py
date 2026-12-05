"""CPU offline AOT + SM12x GPU verification for #351 ERNIE 5.5 Flash *d_live_rows decode kernels.

Covers all 29 ERNIE 5.5 Flash AOT compilers (26 decode-capable + 3 fail-closed):
- ``b12x.integration.cuteafd.ernie55_mhc`` (3 compilers: pre, post_pre, head[split/single])
- ``b12x.integration.cuteafd.ernie55_compressor`` (3 compilers: swa_write, compressor_pool, compressor_commit)
- ``b12x.integration.cuteafd.ernie55_output`` (4 decode compilers + 1 fail-closed load-time phase)
- ``b12x.integration.cuteafd.ernie55_router`` (1 compiler: all 9 proj regimes + 3 select regimes)
- ``b12x.integration.cuteafd.ernie55_hca`` (1 compiler: h32/h64 split-K + direct)
- ``b12x.integration.cuteafd.ernie55_mla_dsa`` (8 decode compilers across all 6 KV formats + 1 fail-closed load-time mla_phase)
- ``b12x.integration.cuteafd.ernie55_context`` (6 decode compilers across all 6 KV formats + 1 fail-closed page-staged context_gather)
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
BASELINE_COMMIT = "1795c8eead0e090b71ecfa6f3c523df1da0e8a99"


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
        timeout=1800,
    )


_CPU_AOT_CASES_SNIPPET = r"""
from b12x.integration.cuteafd.ernie55_compressor import (
    compile_ernie55_compressor_commit_aot,
    compile_ernie55_compressor_pool_aot,
    compile_ernie55_swa_write_aot,
)
from b12x.integration.cuteafd.ernie55_context import (
    compile_ernie55_context_combine_aot,
    compile_ernie55_context_fold_aot,
    compile_ernie55_context_gather_aot,
    compile_ernie55_context_partial_aot,
    compile_ernie55_context_partition_aot,
    compile_ernie55_context_scatter_aot,
    compile_ernie55_context_score_aot,
)
from b12x.integration.cuteafd.ernie55_hca import compile_ernie55_hca_aot
from b12x.integration.cuteafd.ernie55_mhc import (
    compile_ernie55_mhc_head_aot,
    compile_ernie55_mhc_post_pre_aot,
    compile_ernie55_mhc_pre_aot,
)
from b12x.integration.cuteafd.ernie55_mla_dsa import (
    MLA_KV_CACHES,
    compile_ernie55_hca_query_aot,
    compile_ernie55_index_post_aot,
    compile_ernie55_index_project_aot,
    compile_ernie55_index_select_aot,
    compile_ernie55_mla_attention_aot,
    compile_ernie55_mla_phase_aot,
    compile_ernie55_mla_q_absorb_aot,
    compile_ernie55_mla_rank_pack_aot,
    compile_ernie55_mla_uv_aot,
)
from b12x.integration.cuteafd.ernie55_output import (
    compile_ernie55_gate_aot,
    compile_ernie55_multimax_aot,
    compile_ernie55_phase_aot,
    compile_ernie55_vha_apply_aot,
    compile_ernie55_vha_partial_aot,
)
from b12x.integration.cuteafd.ernie55_router import compile_ernie55_router_aot


def build_cases(include_live: bool):
    def kw(live):
        return {"live_rows": live} if include_live else {}

    cases = [
        # ernie55_mhc.py (3 compilers, 4 variants)
        ("ernie55_mhc_pre", lambda live: compile_ernie55_mhc_pre_aot(**kw(live))),
        ("ernie55_mhc_post_pre", lambda live: compile_ernie55_mhc_post_pre_aot(**kw(live))),
        ("ernie55_mhc_head_split", lambda live: compile_ernie55_mhc_head_aot(mode="split", **kw(live))),
        ("ernie55_mhc_head_single", lambda live: compile_ernie55_mhc_head_aot(mode="single", **kw(live))),

        # ernie55_compressor.py (3 compilers)
        ("ernie55_swa_write", lambda live: compile_ernie55_swa_write_aot(**kw(live))),
        ("ernie55_compressor_pool", lambda live: compile_ernie55_compressor_pool_aot(**kw(live))),
        ("ernie55_compressor_commit", lambda live: compile_ernie55_compressor_commit_aot(**kw(live))),

        # ernie55_output.py (4 decode compilers, 12 variants)
        ("ernie55_vha_partial_h32_d256", lambda live: compile_ernie55_vha_partial_aot(heads=32, dim=256, **kw(live))),
        ("ernie55_vha_partial_h64_d256", lambda live: compile_ernie55_vha_partial_aot(heads=64, dim=256, **kw(live))),
        ("ernie55_vha_partial_h32_d512", lambda live: compile_ernie55_vha_partial_aot(heads=32, dim=512, **kw(live))),
        ("ernie55_vha_partial_h64_d512", lambda live: compile_ernie55_vha_partial_aot(heads=64, dim=512, **kw(live))),
        ("ernie55_vha_apply_h32_d256", lambda live: compile_ernie55_vha_apply_aot(heads=32, dim=256, **kw(live))),
        ("ernie55_vha_apply_h64_d256", lambda live: compile_ernie55_vha_apply_aot(heads=64, dim=256, **kw(live))),
        ("ernie55_vha_apply_h32_d512", lambda live: compile_ernie55_vha_apply_aot(heads=32, dim=512, **kw(live))),
        ("ernie55_vha_apply_h64_d512", lambda live: compile_ernie55_vha_apply_aot(heads=64, dim=512, **kw(live))),
        ("ernie55_gate_4096", lambda live: compile_ernie55_gate_aot(width=4096, **kw(live))),
        ("ernie55_gate_8192", lambda live: compile_ernie55_gate_aot(width=8192, **kw(live))),
        ("ernie55_gate_16384", lambda live: compile_ernie55_gate_aot(width=16384, **kw(live))),
        ("ernie55_multimax", lambda live: compile_ernie55_multimax_aot(**kw(live))),

        # ernie55_router.py (1 compiler: all 9 proj + 3 select regimes)
        ("ernie55_router", lambda live: compile_ernie55_router_aot(**kw(live))),

        # ernie55_hca.py (1 compiler, 3 variants)
        ("ernie55_hca_h32", lambda live: compile_ernie55_hca_aot(heads=32, **kw(live))),
        ("ernie55_hca_h64", lambda live: compile_ernie55_hca_aot(heads=64, **kw(live))),
        ("ernie55_hca_h64_direct", lambda live: compile_ernie55_hca_aot(heads=64, _max_splits=1, **kw(live))),

        # ernie55_mla_dsa.py (8 decode compilers)
        ("ernie55_mla_q_absorb", lambda live: compile_ernie55_mla_q_absorb_aot(**kw(live))),
        ("ernie55_index_project", lambda live: compile_ernie55_index_project_aot(**kw(live))),
        ("ernie55_index_post", lambda live: compile_ernie55_index_post_aot(**kw(live))),
        ("ernie55_index_select", lambda live: compile_ernie55_index_select_aot(max_rows=64, max_context=65536, **kw(live))),
        ("ernie55_mla_uv", lambda live: compile_ernie55_mla_uv_aot(**kw(live))),
        ("ernie55_hca_query_h32", lambda live: compile_ernie55_hca_query_aot(heads=32, **kw(live))),
        ("ernie55_hca_query_h64", lambda live: compile_ernie55_hca_query_aot(heads=64, **kw(live))),
        ("ernie55_mla_rank_pack_fp8_s640", lambda live: compile_ernie55_mla_rank_pack_aot(kind="fp8", kv_a_stride=640, **kw(live))),
        ("ernie55_mla_attention_fp8_direct", lambda live: compile_ernie55_mla_attention_aot(kind="fp8", _max_splits=1, **kw(live))),

        # ernie55_context.py (6 decode compilers)
        ("ernie55_context_scatter", lambda live: compile_ernie55_context_scatter_aot(**kw(live))),
        ("ernie55_context_score", lambda live: compile_ernie55_context_score_aot(**kw(live))),
        ("ernie55_context_fold", lambda live: compile_ernie55_context_fold_aot(**kw(live))),
        ("ernie55_context_partition", lambda live: compile_ernie55_context_partition_aot(**kw(live))),
        ("ernie55_context_combine", lambda live: compile_ernie55_context_combine_aot(**kw(live))),
    ]
    for kind in MLA_KV_CACHES:
        tag = kind.replace(":", "_")
        cases.append((f"ernie55_mla_rank_pack_{tag}", lambda live, k=kind: compile_ernie55_mla_rank_pack_aot(kind=k, **kw(live))))
        cases.append((f"ernie55_mla_attention_{tag}", lambda live, k=kind: compile_ernie55_mla_attention_aot(kind=k, **kw(live))))
        cases.append((f"ernie55_context_partial_{tag}", lambda live, k=kind: compile_ernie55_context_partial_aot(kind=k, **kw(live))))
    return cases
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
def test_ernie55_live_rows_aot_export_abi_zero_spill_and_warm_cache(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export for all 26 ERNIE 5.5 Flash live compilers: ABI, STACK=0/LOCAL=0, fail-closed, cold+warm cache."""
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
total_live_fns = 0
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
        if (label in ("ernie55_hca_h32", "ernie55_hca_h64")
                or (label.startswith("ernie55_mla_attention_") and label != "ernie55_mla_attention_fp8_direct")):
            # Live decode/verify MLA & HCA stay unconditionally on split-K decode + merge (2 kernels, no prefill).
            assert len(live_res) == 2 and len(base_res) == 3, (
                f"{{arch}} {{label}}: expected 3->2 kernels (decode+merge only), got {{len(base_res)}}->{{len(live_res)}}"
            )
        if label == "ernie55_index_select":
            # Live index_select stays unconditionally on score_decode + 8K selector + union_sorted (4 kernels, no prefill/2K).
            assert len(live_res) == 4 and len(base_res) == 8, (
                f"{{arch}} {{label}}: expected 8->4 kernels (decode+8k only), got {{len(base_res)}}->{{len(live_res)}}"
            )
        total_live_fns += len(live_res)
        base_max_stack = max(r[2] for r in base_res)
        for tag, res in (("base", base_res), ("live", live_res)):
            for fn, reg, stack, shared, local in res:
                assert local == 0, (
                    f"{{arch}} {{label}} {{tag}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                )
                if label == "ernie55_mla_attention_fp8_direct":
                    # Internal test-only _max_splits=1 variant already has STACK=8, LOCAL=0 in baseline 9bd44432.
                    assert stack <= base_max_stack, (
                        f"{{arch}} {{label}} {{tag}} {{fn}}: STACK regression {{stack}} > base {{base_max_stack}}"
                    )
                else:
                    assert stack == 0, (
                        f"{{arch}} {{label}} {{tag}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                    )

        b_max_reg = max(r[1] for r in base_res)
        l_max_reg = max(r[1] for r in live_res)
        l_max_stack = max(r[2] for r in live_res)
        print(
            f"AUDIT {{arch}} {{label}}: kernels={{len(base_res)}}->{{len(live_res)}} "
            f"reg={{b_max_reg}}->{{l_max_reg}} STACK={{base_max_stack}}->{{l_max_stack}} LOCAL=0"
        )

if {check_fail_closed!r}:
    # Prefill/load-time-only compilers must fail closed when live_rows=True.
    for desc, fn in (
        ("ernie55_phase target", lambda: compile_ernie55_phase_aot(mode="target", live_rows=True)),
        ("ernie55_phase draft", lambda: compile_ernie55_phase_aot(mode="draft", live_rows=True)),
        ("ernie55_mla_phase", lambda: compile_ernie55_mla_phase_aot(live_rows=True)),
        ("ernie55_context_gather", lambda: compile_ernie55_context_gather_aot(live_rows=True)),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{desc}} with live_rows=True did not fail closed")

    # Non-bool live_rows must fail closed across all 29 compilers.
    for bad in (1, 0, "true", None):
        for desc, fn in (
            ("mhc_pre", lambda b=bad: compile_ernie55_mhc_pre_aot(live_rows=b)),
            ("mhc_post_pre", lambda b=bad: compile_ernie55_mhc_post_pre_aot(live_rows=b)),
            ("mhc_head", lambda b=bad: compile_ernie55_mhc_head_aot(live_rows=b)),
            ("swa_write", lambda b=bad: compile_ernie55_swa_write_aot(live_rows=b)),
            ("compressor_pool", lambda b=bad: compile_ernie55_compressor_pool_aot(live_rows=b)),
            ("compressor_commit", lambda b=bad: compile_ernie55_compressor_commit_aot(live_rows=b)),
            ("phase", lambda b=bad: compile_ernie55_phase_aot(mode="target", live_rows=b)),
            ("vha_partial", lambda b=bad: compile_ernie55_vha_partial_aot(heads=64, dim=512, live_rows=b)),
            ("vha_apply", lambda b=bad: compile_ernie55_vha_apply_aot(heads=64, dim=512, live_rows=b)),
            ("gate", lambda b=bad: compile_ernie55_gate_aot(width=4096, live_rows=b)),
            ("multimax", lambda b=bad: compile_ernie55_multimax_aot(live_rows=b)),
            ("router", lambda b=bad: compile_ernie55_router_aot(live_rows=b)),
            ("hca", lambda b=bad: compile_ernie55_hca_aot(heads=64, live_rows=b)),
            ("mla_rank_pack", lambda b=bad: compile_ernie55_mla_rank_pack_aot(kind="fp8", live_rows=b)),
            ("mla_q_absorb", lambda b=bad: compile_ernie55_mla_q_absorb_aot(live_rows=b)),
            ("index_project", lambda b=bad: compile_ernie55_index_project_aot(live_rows=b)),
            ("index_post", lambda b=bad: compile_ernie55_index_post_aot(live_rows=b)),
            ("index_select", lambda b=bad: compile_ernie55_index_select_aot(max_rows=64, max_context=65536, live_rows=b)),
            ("mla_attention", lambda b=bad: compile_ernie55_mla_attention_aot(kind="fp8", live_rows=b)),
            ("mla_uv", lambda b=bad: compile_ernie55_mla_uv_aot(live_rows=b)),
            ("hca_query", lambda b=bad: compile_ernie55_hca_query_aot(heads=64, live_rows=b)),
            ("mla_phase", lambda b=bad: compile_ernie55_mla_phase_aot(live_rows=b)),
            ("context_scatter", lambda b=bad: compile_ernie55_context_scatter_aot(live_rows=b)),
            ("context_gather", lambda b=bad: compile_ernie55_context_gather_aot(live_rows=b)),
            ("context_score", lambda b=bad: compile_ernie55_context_score_aot(live_rows=b)),
            ("context_fold", lambda b=bad: compile_ernie55_context_fold_aot(live_rows=b)),
            ("context_partition", lambda b=bad: compile_ernie55_context_partition_aot(live_rows=b)),
            ("context_partial", lambda b=bad: compile_ernie55_context_partial_aot(kind="fp8", live_rows=b)),
            ("context_combine", lambda b=bad: compile_ernie55_context_combine_aot(live_rows=b)),
        ):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError(f"{{desc}} accepted non-bool live_rows={{bad!r}}")

assert not torch.cuda.is_initialized()
print(f"SUMMARY {{arch}}: cases={{len(cases)}} live_gpu_fns={{total_live_fns}} STACK=0 LOCAL=0")
print("OK")
"""
        )

    cache_env = {
        "B12X_AOT_CACHE_DIR": str(cache_dir),
        "CUTE_DSL_CACHE_DIR": str(cache_dir / "cute_dsl"),
    }
    res_cold = _run_cpu_py(make_code(cold_dir, True), tmp_path, extra_env=cache_env)
    assert res_cold.returncode == 0, f"COLD failed:\nstdout:\n{res_cold.stdout}\nstderr:\n{res_cold.stderr}"
    print(res_cold.stdout)
    assert res_cold.stdout.strip().endswith("OK")

    res_warm = _run_cpu_py(make_code(warm_dir, False), tmp_path, extra_env=cache_env)
    assert res_warm.returncode == 0, f"WARM failed:\nstdout:\n{res_warm.stdout}\nstderr:\n{res_warm.stderr}"
    assert res_warm.stdout.strip().endswith("OK")
    for h_file in sorted(cold_dir.glob("*.h")):
        assert (warm_dir / h_file.name).read_bytes() == h_file.read_bytes(), f"warm/cold header drift: {h_file.name}"


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_non_live_aot_byte_exact_vs_baseline(tmp_path: Path, arch: str):
    """Verify live_rows=False produces byte-identical .h and embedded .cubin vs baseline 1795c8eead0e."""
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
    # Also verify the 3 fail-closed compilers stay byte-identical when non-live.
    for sym, prog in (
        ("ernie55_phase_target_nonlive", compile_ernie55_phase_aot(mode="target")),
        ("ernie55_phase_draft_nonlive", compile_ernie55_phase_aot(mode="draft")),
        ("ernie55_mla_phase_nonlive", compile_ernie55_mla_phase_aot()),
        ("ernie55_context_gather_nonlive", compile_ernie55_context_gather_aot()),
    ):
        prog.export_to_c(str(out_dir), sym, sym)
        cubins = extract_cuda_cubins((out_dir / f"{{sym}}.o").read_bytes())
        assert cubins, sym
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
# SM12x GPU bitwise oracle, CUDA graph replay, and 64-bit addressing tests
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
    vals = [v for v in LIVE_VALUES_ALL if v <= bucket]
    if bucket not in vals:
        vals.append(bucket)
    return vals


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


def _alloc_prog_scratch(prog, rows: int, dev):
    import torch

    spec = getattr(prog, "scratch", None) or {}
    size = max(1, int(spec["scratch"](rows))) if "scratch" in spec else 1
    return torch.empty((size,), dtype=torch.uint8, device=dev)


def _sm_count(dev) -> int:
    import torch

    return int(torch.cuda.get_device_properties(dev).multi_processor_count)


def _yarn_phase_torch(positions: int, dev):
    from b12x.integration.cuteafd.ernie55_output import compile_ernie55_phase_aot
    import torch

    out = torch.empty((positions, 64), dtype=torch.float32, device=dev)
    compile_ernie55_phase_aot(mode="target").launch(out, scalars=(positions,))
    torch.cuda.synchronize(dev)
    return out


def _plain_phase_torch(positions: int, dev):
    from b12x.integration.cuteafd.ernie55_mla_dsa import compile_ernie55_mla_phase_aot
    import torch

    out = torch.empty((positions, 64), dtype=torch.float32, device=dev)
    compile_ernie55_mla_phase_aot().launch(out, scalars=(positions,))
    torch.cuda.synchronize(dev)
    return out


def _pack_hca_records_torch(rows_f32):
    import torch

    blocks = rows_f32[:, :448].reshape(-1, 7, 64)
    power = (blocks.abs().amax(dim=-1).clamp_min(1e-4) / 448.0).log2().ceil()
    scale = power.exp2().unsqueeze(-1)
    fp8 = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    rope = rows_f32[:, 448:].to(torch.bfloat16)
    sc_u8 = torch.nn.functional.pad((power + 127.0).to(torch.uint8), (0, 1))
    return fp8.view(torch.uint8).reshape(-1, 448), rope.view(torch.uint8), sc_u8


def _make_hca_caches(n_comp_toks: int, n_swa: int, dev, gen):
    import torch
    from b12x.integration.cuteafd.ernie55_compressor import main_page_bytes

    comp_raw = (torch.randn((n_comp_toks, 512), device=dev, generator=gen) * 0.3).to(torch.bfloat16).float()
    swa_raw = (torch.randn((n_swa, 512), device=dev, generator=gen) * 0.3).to(torch.bfloat16).float()
    c_fp8, c_rope, c_sc = _pack_hca_records_torch(comp_raw)
    comp_pages_n = n_comp_toks // 2
    comp_cache = torch.empty((comp_pages_n, main_page_bytes(128)), dtype=torch.uint8, device=dev)
    for sub in range(2):
        comp_cache[:, sub * 576 : sub * 576 + 448] = c_fp8[sub::2]
        comp_cache[:, sub * 576 + 448 : (sub + 1) * 576] = c_rope[sub::2]
        comp_cache[:, 1152 + sub * 8 : 1152 + (sub + 1) * 8] = c_sc[sub::2]
    s_fp8, s_rope, s_sc = _pack_hca_records_torch(swa_raw)
    swa_cache = torch.empty((n_swa, 584), dtype=torch.uint8, device=dev)
    swa_cache[:, :448] = s_fp8
    swa_cache[:, 448:576] = s_rope
    swa_cache[:, 576:584] = s_sc
    return comp_cache, swa_cache


def _make_index_records(n_tokens: int, dev, gen):
    import torch

    raw = torch.randn((n_tokens, 128), device=dev, generator=gen) * 0.5
    amax = raw.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = amax / 448.0
    fp8 = (raw / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    rec = torch.empty((n_tokens, 132), dtype=torch.uint8, device=dev)
    rec[:, :128] = fp8.view(torch.uint8)
    rec[:, 128:] = scale.contiguous().view(torch.uint8)
    return rec


def _make_mla_cache_records(kind: str, n_tokens: int, dev, gen):
    import torch
    from b12x.integration.cuteafd.ernie55_mla_dsa import (
        compile_ernie55_mla_rank_pack_aot,
        parse_mla_kv_cache,
    )

    layout = parse_mla_kv_cache(kind)
    prog = compile_ernie55_mla_rank_pack_aot(kind=kind)
    q_a = (torch.randn((n_tokens, 1024), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    kv_a = (torch.randn((n_tokens, 576), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    q_w = (torch.randn((1024,), device=dev, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    kv_w = (torch.randn((512,), device=dev, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    pos = torch.arange(n_tokens, dtype=torch.int32, device=dev) % 256
    slots = torch.arange(n_tokens, dtype=torch.int32, device=dev)
    phase = _plain_phase_torch(256, dev)
    q_c = torch.empty_like(q_a)
    if layout.content_fmt == "bf16":
        cache = torch.empty((n_tokens, 576), dtype=torch.bfloat16, device=dev)
    else:
        cache = torch.empty((n_tokens, layout.record_bytes), dtype=torch.uint8, device=dev)
    prog.launch(q_a, kv_a, q_w, kv_w, pos, slots, phase, q_c, cache, scalars=(n_tokens,))
    torch.cuda.synchronize(dev)
    return cache


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ernie55_mhc_live_rows_gpu():
    """Bitwise parity, multi-chunk row_offset, poisoned tail, clamping, NULL, and frozen graph replay for ernie55_mhc."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ernie55_mhc import (
        compile_ernie55_mhc_head_aot,
        compile_ernie55_mhc_post_pre_aot,
        compile_ernie55_mhc_pre_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(35101)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # Shared ERNIE mHC weights.
    fn24 = torch.randn((16384, 24), dtype=torch.float32, device=dev, generator=gen) * 0.05
    scale3 = torch.tensor([0.1, 0.15, 0.2], dtype=torch.float32, device=dev)
    base24 = torch.randn((24,), dtype=torch.float32, device=dev, generator=gen) * 0.1
    norm = (torch.randn((4096,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    fn4 = torch.randn((16384, 4), dtype=torch.float32, device=dev, generator=gen) * 0.05
    scale1 = torch.tensor([0.12], dtype=torch.float32, device=dev)
    base4 = torch.randn((4,), dtype=torch.float32, device=dev, generator=gen) * 0.1

    res_clean = (torch.randn((64, 4, 4096), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    x_clean = (torch.randn((64, 4096), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    pp_clean = torch.randn((64, 4), dtype=torch.float32, device=dev, generator=gen) * 0.2
    pc_clean = torch.randn((64, 4, 4), dtype=torch.float32, device=dev, generator=gen) * 0.2

    # 1. ernie55_mhc_pre (default + multi-chunk chunk_rows=16 on bucket=40).
    for opts, buckets_test in (({}, BUCKETS), ({"chunk_rows": 16}, (40,))):
        p_exact = compile_ernie55_mhc_pre_aot(live_rows=False, **opts)
        p_live = compile_ernie55_mhc_pre_aot(live_rows=True, **opts)
        for bucket in buckets_test:
            res_in = torch.empty((bucket, 4, 4096), dtype=torch.bfloat16, device=dev)
            post_l = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
            comb_l = torch.empty((bucket, 4, 4), dtype=torch.float32, device=dev)
            y_l = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
            scr_l = torch.empty((bucket, 64, 25), dtype=torch.float32, device=dev)
            post_r = torch.empty_like(post_l)
            comb_r = torch.empty_like(comb_l)
            y_r = torch.empty_like(y_l)
            scr_r = torch.empty_like(scr_l)
            sweep = [0, 1, 16, 17, 23, 40] if bucket == 40 else _live_sweep_for(bucket)
            for live in sweep:
                res_in.copy_(res_clean[:bucket])
                if live < bucket:
                    res_in[live:].fill_(float("nan"))
                for t in (post_l, comb_l, y_l, scr_l):
                    t.fill_(float("nan"))
                d_live.fill_(live)
                p_live.launch(res_in, fn24, scale3, base24, norm, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_exact.launch(res_clean[:live].contiguous(), fn24, scale3, base24, norm,
                                   post_r[:live], comb_r[:live], y_r[:live], scr_r[:live], scalars=(live,))
                    torch.cuda.synchronize(dev)
                    _assert_f32_bitwise_eq(post_l[:live], post_r[:live], f"mhc_pre post b={bucket} l={live}")
                    _assert_f32_bitwise_eq(comb_l[:live], comb_r[:live], f"mhc_pre comb b={bucket} l={live}")
                    _assert_bf16_bitwise_eq(y_l[:live], y_r[:live], f"mhc_pre y b={bucket} l={live}")
                    assert torch.isfinite(y_l[:live]).all() and torch.count_nonzero(y_l[:live]) > 0
                if live < bucket:
                    assert torch.isnan(post_l[live:]).all()
                    assert torch.isnan(comb_l[live:]).all()
                    assert torch.isnan(y_l[live:]).all()
        if not opts:
            bucket = 64
            res_in = res_clean.clone()
            post_l = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
            comb_l = torch.empty((bucket, 4, 4), dtype=torch.float32, device=dev)
            y_l = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
            scr_l = torch.empty((bucket, 64, 25), dtype=torch.float32, device=dev)
            post_r, comb_r, y_r, scr_r = (torch.empty_like(t) for t in (post_l, comb_l, y_l, scr_l))
            p_exact.launch(res_clean, fn24, scale3, base24, norm, post_r, comb_r, y_r, scr_r, scalars=(bucket,))
            # Clamp > bucket, negative 0xFFFFFFFF, NULL pointer
            d_live.fill_(bucket + 13)
            for t in (post_l, comb_l, y_l):
                t.fill_(float("nan"))
            p_live.launch(res_in, fn24, scale3, base24, norm, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            _assert_bf16_bitwise_eq(y_l, y_r)
            d_live.fill_(0xFFFFFFFF)
            for t in (post_l, comb_l, y_l):
                t.fill_(float("nan"))
            p_live.launch(res_in, fn24, scale3, base24, norm, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            assert torch.isnan(y_l).all() and torch.isnan(post_l).all()
            for t in (post_l, comb_l, y_l):
                t.fill_(float("nan"))
            _launch_with_null_live(p_live, res_in, fn24, scale3, base24, norm, post_l, comb_l, y_l, scr_l, None, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            _assert_bf16_bitwise_eq(y_l, y_r)
            with kernel_resolution_guard("ernie55_mhc_pre"):
                d_live.fill_(bucket)
                p_live.launch(res_in, fn24, scale3, base24, norm, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_live.launch(res_in, fn24, scale3, base24, norm, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
                for live in _graph_seq_for(bucket):
                    def _setup():
                        res_in.copy_(res_clean)
                        if live < bucket:
                            res_in[live:].fill_(float("nan"))
                        for t in (post_l, comb_l, y_l):
                            t.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(y_l[:live], y_r[:live])
                        _assert_f32_bitwise_eq(post_l[:live], post_r[:live])
                    if live < bucket:
                        assert torch.isnan(y_l[live:]).all()

    # 2. ernie55_mhc_post_pre (cross-regime U32 <=16 vs V2 >16, plus chunk_rows=16 on bucket=40).
    for opts, buckets_test in (({}, BUCKETS), ({"chunk_rows": 16}, (40,))):
        p_exact = compile_ernie55_mhc_post_pre_aot(live_rows=False, **opts)
        p_live = compile_ernie55_mhc_post_pre_aot(live_rows=True, **opts)
        for bucket in buckets_test:
            x_in = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
            res_in = torch.empty((bucket, 4, 4096), dtype=torch.bfloat16, device=dev)
            pp_in = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
            pc_in = torch.empty((bucket, 4, 4), dtype=torch.float32, device=dev)
            ro_l = torch.empty_like(res_in)
            post_l = torch.empty_like(pp_in)
            comb_l = torch.empty_like(pc_in)
            y_l = torch.empty_like(x_in)
            scr_l = torch.empty((bucket, 64, 25), dtype=torch.float32, device=dev)
            ro_r, post_r, comb_r, y_r, scr_r = (torch.empty_like(t) for t in (ro_l, post_l, comb_l, y_l, scr_l))
            sweep = [0, 1, 16, 17, 23, 40] if bucket == 40 else _live_sweep_for(bucket)
            for live in sweep:
                x_in.copy_(x_clean[:bucket])
                res_in.copy_(res_clean[:bucket])
                pp_in.copy_(pp_clean[:bucket])
                pc_in.copy_(pc_clean[:bucket])
                if live < bucket:
                    for t in (x_in, res_in, pp_in, pc_in):
                        t[live:].fill_(float("nan"))
                for t in (ro_l, post_l, comb_l, y_l, scr_l):
                    t.fill_(float("nan"))
                d_live.fill_(live)
                p_live.launch(x_in, res_in, pp_in, pc_in, fn24, scale3, base24, norm,
                              ro_l, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_exact.launch(x_clean[:live].contiguous(), res_clean[:live].contiguous(),
                                   pp_clean[:live].contiguous(), pc_clean[:live].contiguous(),
                                   fn24, scale3, base24, norm,
                                   ro_r[:live], post_r[:live], comb_r[:live], y_r[:live], scr_r[:live],
                                   scalars=(live,))
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(ro_l[:live], ro_r[:live], f"mhc_post_pre ro b={bucket} l={live}")
                    _assert_f32_bitwise_eq(post_l[:live], post_r[:live], f"mhc_post_pre post b={bucket} l={live}")
                    _assert_f32_bitwise_eq(comb_l[:live], comb_r[:live], f"mhc_post_pre comb b={bucket} l={live}")
                    _assert_bf16_bitwise_eq(y_l[:live], y_r[:live], f"mhc_post_pre y b={bucket} l={live}")
                    assert torch.isfinite(y_l[:live]).all() and torch.count_nonzero(y_l[:live]) > 0
                if live < bucket:
                    assert torch.isnan(ro_l[live:]).all()
                    assert torch.isnan(post_l[live:]).all()
                    assert torch.isnan(comb_l[live:]).all()
                    assert torch.isnan(y_l[live:]).all()
        if not opts:
            # Verify frozen graph replay for BOTH U32 (bucket=16, pre_pdl_fn=True, sparse tile early-exit)
            # and V2 (bucket=64, pre_pdl_fn=True, sparse tile early-exit) regimes.
            for bucket, graph_seq in (
                (16, [0, 1, 4, 7, 8, 9, 16, 0, 3]),
                (64, [0, 1, 7, 15, 16, 17, 31, 64, 0, 1]),
            ):
                x_in = x_clean[:bucket].clone()
                res_in = res_clean[:bucket].clone()
                pp_in = pp_clean[:bucket].clone()
                pc_in = pc_clean[:bucket].clone()
                ro_l, post_l, comb_l, y_l = (torch.empty_like(t) for t in (res_in, pp_in, pc_in, x_in))
                scr_l = torch.empty((bucket, 64, 25), dtype=torch.float32, device=dev)
                ro_r, post_r, comb_r, y_r, scr_r = (torch.empty_like(t) for t in (ro_l, post_l, comb_l, y_l, scr_l))
                p_exact.launch(x_clean[:bucket], res_clean[:bucket], pp_clean[:bucket], pc_clean[:bucket],
                               fn24, scale3, base24, norm, ro_r, post_r, comb_r, y_r, scr_r, scalars=(bucket,))
                with kernel_resolution_guard(f"ernie55_mhc_post_pre_b{bucket}"):
                    d_live.fill_(bucket)
                    p_live.launch(x_in, res_in, pp_in, pc_in, fn24, scale3, base24, norm,
                                  ro_l, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        p_live.launch(x_in, res_in, pp_in, pc_in, fn24, scale3, base24, norm,
                                      ro_l, post_l, comb_l, y_l, scr_l, d_live, scalars=(bucket,))
                    for live in graph_seq:
                        def _setup():
                            x_in.copy_(x_clean[:bucket])
                            res_in.copy_(res_clean[:bucket])
                            pp_in.copy_(pp_clean[:bucket])
                            pc_in.copy_(pc_clean[:bucket])
                            if live < bucket:
                                for t in (x_in, res_in, pp_in, pc_in):
                                    t[live:].fill_(float("nan"))
                            for t in (ro_l, post_l, comb_l, y_l, scr_l):
                                t.fill_(float("nan"))
                            d_live.fill_(live)
                        _assert_captured_replay_no_alloc(graph, _setup)
                        if live > 0:
                            _assert_bf16_bitwise_eq(ro_l[:live], ro_r[:live])
                            _assert_f32_bitwise_eq(post_l[:live], post_r[:live])
                            _assert_f32_bitwise_eq(comb_l[:live], comb_r[:live])
                            _assert_bf16_bitwise_eq(y_l[:live], y_r[:live])
                        if live < bucket:
                            assert torch.isnan(ro_l[live:]).all() and torch.isnan(y_l[live:]).all()
                            assert torch.isnan(post_l[live:]).all() and torch.isnan(comb_l[live:]).all()

    # 3. ernie55_mhc_head (mode="split", mode="split"+chunk_rows=16, mode="single").
    for mode, opts, buckets_test in (
        ("split", {}, (4, 16, 64)),
        ("split", {"chunk_rows": 16}, (40,)),
        ("single", {}, (4, 16, 64)),
    ):
        p_exact = compile_ernie55_mhc_head_aot(mode=mode, live_rows=False, **opts)
        p_live = compile_ernie55_mhc_head_aot(mode=mode, live_rows=True, **opts)
        for bucket in buckets_test:
            res_in = torch.empty((bucket, 4, 4096), dtype=torch.bfloat16, device=dev)
            col_l = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
            out_l = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
            col_r, out_r = torch.empty_like(col_l), torch.empty_like(out_l)
            sweep = [0, 1, 16, 17, 23, 40] if bucket == 40 else _live_sweep_for(bucket)
            for live in sweep:
                res_in.copy_(res_clean[:bucket])
                if live < bucket:
                    res_in[live:].fill_(float("nan"))
                col_l.fill_(float("nan"))
                out_l.fill_(float("nan"))
                d_live.fill_(live)
                p_live.launch(res_in, fn4, scale1, base4, norm, col_l, out_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_exact.launch(res_clean[:live].contiguous(), fn4, scale1, base4, norm,
                                   col_r[:live], out_r[:live], scalars=(live,))
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(col_l[:live], col_r[:live], f"mhc_head {mode} col b={bucket} l={live}")
                    _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"mhc_head {mode} out b={bucket} l={live}")
                    assert torch.isfinite(out_l[:live]).all() and torch.count_nonzero(out_l[:live]) > 0
                if live < bucket:
                    assert torch.isnan(col_l[live:]).all() and torch.isnan(out_l[live:]).all()
        if not opts:
            bucket = 64
            res_in = res_clean.clone()
            col_l, out_l = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev), torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
            col_r, out_r = torch.empty_like(col_l), torch.empty_like(out_l)
            p_exact.launch(res_clean, fn4, scale1, base4, norm, col_r, out_r, scalars=(bucket,))
            for bad_val, expect_full in ((bucket + 9, True), (0xFFFFFFFF, False)):
                d_live.fill_(bad_val)
                col_l.fill_(float("nan"))
                out_l.fill_(float("nan"))
                p_live.launch(res_in, fn4, scale1, base4, norm, col_l, out_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if expect_full:
                    _assert_bf16_bitwise_eq(out_l, out_r)
                else:
                    assert torch.isnan(out_l).all() and torch.isnan(col_l).all()
            col_l.fill_(float("nan"))
            out_l.fill_(float("nan"))
            _launch_with_null_live(p_live, res_in, fn4, scale1, base4, norm, col_l, out_l, None, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            _assert_bf16_bitwise_eq(out_l, out_r)
            with kernel_resolution_guard(f"ernie55_mhc_head_{mode}"):
                d_live.fill_(bucket)
                p_live.launch(res_in, fn4, scale1, base4, norm, col_l, out_l, d_live, scalars=(bucket,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_live.launch(res_in, fn4, scale1, base4, norm, col_l, out_l, d_live, scalars=(bucket,))
                for live in _graph_seq_for(bucket):
                    def _setup():
                        res_in.copy_(res_clean)
                        if live < bucket:
                            res_in[live:].fill_(float("nan"))
                        col_l.fill_(float("nan"))
                        out_l.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(col_l[:live], col_r[:live])
                        _assert_bf16_bitwise_eq(out_l[:live], out_r[:live])
                    if live < bucket:
                        assert torch.isnan(out_l[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ernie55_output_and_router_live_rows_gpu():
    """Bitwise parity, cross-regime invariance, poisoned tail, clamping, NULL, and frozen graph replay for ernie55_output + ernie55_router."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ernie55_output import (
        compile_ernie55_gate_aot,
        compile_ernie55_multimax_aot,
        compile_ernie55_vha_apply_aot,
        compile_ernie55_vha_partial_aot,
    )
    from b12x.integration.cuteafd.ernie55_router import compile_ernie55_router_aot

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(35102)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    phase = _yarn_phase_torch(256, dev)

    # 1. ernie55_vha_partial + ernie55_vha_apply (all 4 head/dim combos, MLA & HCA).
    for heads, dim in ((32, 256), (64, 256), (32, 512), (64, 512)):
        p_part_e = compile_ernie55_vha_partial_aot(heads=heads, dim=dim, live_rows=False)
        p_part_l = compile_ernie55_vha_partial_aot(heads=heads, dim=dim, live_rows=True)
        p_app_e = compile_ernie55_vha_apply_aot(heads=heads, dim=dim, live_rows=False)
        p_app_l = compile_ernie55_vha_apply_aot(heads=heads, dim=dim, live_rows=True)

        o_clean = (torch.randn((64, heads, dim), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
        u_w = (torch.randn((heads, 16), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
        v_w = (torch.randn((heads, 16), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
        pos_clean = torch.randint(0, 200, (64,), dtype=torch.int32, device=dev, generator=gen)

        for bucket in (4, 16, 64):
            o_in = torch.empty((bucket, heads, dim), dtype=torch.bfloat16, device=dev)
            z_l = torch.empty((bucket, 16, dim), dtype=torch.float32, device=dev)
            z_r = torch.empty_like(z_l)
            out_l = torch.empty_like(o_in)
            out_r = torch.empty_like(o_in)
            pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            for live in _live_sweep_for(bucket):
                o_in.copy_(o_clean[:bucket])
                pos_in.copy_(pos_clean[:bucket])
                if live < bucket:
                    o_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(-999999)
                z_l.fill_(float("nan"))
                out_l.fill_(float("nan"))
                d_live.fill_(live)
                p_part_l.launch(o_in, u_w, z_l, d_live, scalars=(bucket,))
                if dim == 512:
                    p_app_l.launch(o_in, v_w, z_l, pos_in, phase, out_l, d_live, scalars=(bucket,))
                else:
                    p_app_l.launch(o_in, v_w, z_l, out_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_part_e.launch(o_clean[:live].contiguous(), u_w, z_r[:live], scalars=(live,))
                    if dim == 512:
                        p_app_e.launch(o_clean[:live].contiguous(), v_w, z_r[:live],
                                       pos_clean[:live].contiguous(), phase, out_r[:live], scalars=(live,))
                    else:
                        p_app_e.launch(o_clean[:live].contiguous(), v_w, z_r[:live], out_r[:live], scalars=(live,))
                    torch.cuda.synchronize(dev)
                    _assert_f32_bitwise_eq(z_l[:live], z_r[:live], f"vha_partial h{heads} d{dim} b={bucket} l={live}")
                    _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"vha_apply h{heads} d{dim} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(z_l[live:]).all()
                    assert torch.isnan(out_l[live:]).all()

        # Frozen graph replay + NULL/clamping on representative (64, 512) and (32, 256).
        if (heads, dim) in ((64, 512), (32, 256)):
            bucket = 64
            o_in = o_clean.clone()
            pos_in = pos_clean.clone()
            z_l = torch.empty((bucket, 16, dim), dtype=torch.float32, device=dev)
            out_l = torch.empty_like(o_in)
            z_r, out_r = torch.empty_like(z_l), torch.empty_like(out_l)
            p_part_e.launch(o_clean, u_w, z_r, scalars=(bucket,))
            if dim == 512:
                p_app_e.launch(o_clean, v_w, z_r, pos_clean, phase, out_r, scalars=(bucket,))
            else:
                p_app_e.launch(o_clean, v_w, z_r, out_r, scalars=(bucket,))
            z_l.fill_(float("nan"))
            out_l.fill_(float("nan"))
            _launch_with_null_live(p_part_l, o_in, u_w, z_l, None, scalars=(bucket,))
            if dim == 512:
                _launch_with_null_live(p_app_l, o_in, v_w, z_l, pos_in, phase, out_l, None, scalars=(bucket,))
            else:
                _launch_with_null_live(p_app_l, o_in, v_w, z_l, out_l, None, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            _assert_bf16_bitwise_eq(out_l, out_r)
            with kernel_resolution_guard(f"ernie55_vha_h{heads}_d{dim}"):
                d_live.fill_(bucket)
                p_part_l.launch(o_in, u_w, z_l, d_live, scalars=(bucket,))
                if dim == 512:
                    p_app_l.launch(o_in, v_w, z_l, pos_in, phase, out_l, d_live, scalars=(bucket,))
                else:
                    p_app_l.launch(o_in, v_w, z_l, out_l, d_live, scalars=(bucket,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_part_l.launch(o_in, u_w, z_l, d_live, scalars=(bucket,))
                    if dim == 512:
                        p_app_l.launch(o_in, v_w, z_l, pos_in, phase, out_l, d_live, scalars=(bucket,))
                    else:
                        p_app_l.launch(o_in, v_w, z_l, out_l, d_live, scalars=(bucket,))
                for live in _graph_seq_for(bucket):
                    def _setup():
                        o_in.copy_(o_clean)
                        pos_in.copy_(pos_clean)
                        if live < bucket:
                            o_in[live:].fill_(float("nan"))
                            pos_in[live:].fill_(-999999)
                        z_l.fill_(float("nan"))
                        out_l.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(out_l[:live], out_r[:live])
                    if live < bucket:
                        assert torch.isnan(out_l[live:]).all()

    # 2. ernie55_gate (4096, 8192, 16384).
    for width in (4096, 8192, 16384):
        p_e = compile_ernie55_gate_aot(width=width, live_rows=False)
        p_l = compile_ernie55_gate_aot(width=width, live_rows=True)
        z_c = (torch.randn((64, width), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
        g_c = (torch.randn((64, width), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
        for bucket in (4, 16, 64):
            z_in, g_in = torch.empty((bucket, width), dtype=torch.bfloat16, device=dev), torch.empty((bucket, width), dtype=torch.bfloat16, device=dev)
            out_l, out_r = torch.empty_like(z_in), torch.empty_like(z_in)
            for live in _live_sweep_for(bucket):
                z_in.copy_(z_c[:bucket])
                g_in.copy_(g_c[:bucket])
                if live < bucket:
                    z_in[live:].fill_(float("nan"))
                    g_in[live:].fill_(float("nan"))
                out_l.fill_(float("nan"))
                d_live.fill_(live)
                p_l.launch(z_in, g_in, out_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_e.launch(z_c[:live].contiguous(), g_c[:live].contiguous(), out_r[:live], scalars=(live,))
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"gate w={width} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(out_l[live:]).all()
        if width == 8192:
            bucket = 64
            z_in, g_in = z_c.clone(), g_c.clone()
            out_l, out_r = torch.empty_like(z_in), torch.empty_like(z_in)
            p_e.launch(z_c, g_c, out_r, scalars=(bucket,))
            with kernel_resolution_guard("ernie55_gate_8192"):
                d_live.fill_(bucket)
                p_l.launch(z_in, g_in, out_l, d_live, scalars=(bucket,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_l.launch(z_in, g_in, out_l, d_live, scalars=(bucket,))
                for live in _graph_seq_for(bucket):
                    def _setup():
                        z_in.copy_(z_c)
                        g_in.copy_(g_c)
                        if live < bucket:
                            z_in[live:].fill_(float("nan"))
                            g_in[live:].fill_(float("nan"))
                        out_l.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(out_l[:live], out_r[:live])
                    if live < bucket:
                        assert torch.isnan(out_l[live:]).all()

    # 3. ernie55_multimax.
    p_mm_e = compile_ernie55_multimax_aot(live_rows=False)
    p_mm_l = compile_ernie55_multimax_aot(live_rows=True)
    logits_c = torch.randn((16, 201216), dtype=torch.float32, device=dev, generator=gen) * 3.0
    ranges = torch.tensor([-8.0, -2.0, 2.0, 8.0], dtype=torch.bfloat16, device=dev)
    ts = torch.tensor([1.0, 0.8, 1.2, 0.9], dtype=torch.bfloat16, device=dev)
    for bucket in (4, 16):
        lg_in = torch.empty((bucket, 201216), dtype=torch.float32, device=dev)
        out_l, out_r = torch.empty_like(lg_in), torch.empty_like(lg_in)
        for live in _live_sweep_for(bucket):
            lg_in.copy_(logits_c[:bucket])
            if live < bucket:
                lg_in[live:].fill_(float("nan"))
            out_l.fill_(float("nan"))
            d_live.fill_(live)
            p_mm_l.launch(lg_in, ranges, ts, out_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_mm_e.launch(logits_c[:live].contiguous(), ranges, ts, out_r[:live], scalars=(live,))
                torch.cuda.synchronize(dev)
                _assert_f32_bitwise_eq(out_l[:live], out_r[:live], f"multimax b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(out_l[live:]).all()
    lg_in = logits_c.clone()
    out_l, out_r = torch.empty_like(lg_in), torch.empty_like(lg_in)
    p_mm_e.launch(logits_c, ranges, ts, out_r, scalars=(16,))
    for bad_val, expect_full in ((30, True), (0xFFFFFFFF, False)):
        d_live.fill_(bad_val)
        out_l.fill_(float("nan"))
        p_mm_l.launch(lg_in, ranges, ts, out_l, d_live, scalars=(16,))
        torch.cuda.synchronize(dev)
        if expect_full:
            _assert_f32_bitwise_eq(out_l, out_r)
        else:
            assert torch.isnan(out_l).all()
    out_l.fill_(float("nan"))
    _launch_with_null_live(p_mm_l, lg_in, ranges, ts, out_l, None, scalars=(16,))
    torch.cuda.synchronize(dev)
    _assert_f32_bitwise_eq(out_l, out_r)
    with kernel_resolution_guard("ernie55_multimax"):
        d_live.fill_(16)
        p_mm_l.launch(lg_in, ranges, ts, out_l, d_live, scalars=(16,))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            p_mm_l.launch(lg_in, ranges, ts, out_l, d_live, scalars=(16,))
        for live in (0, 1, 3, 16, 7):
            def _setup():
                lg_in.copy_(logits_c)
                if live < 16:
                    lg_in[live:].fill_(float("nan"))
                out_l.fill_(float("nan"))
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            if live > 0:
                _assert_f32_bitwise_eq(out_l[:live], out_r[:live])
            if live < 16:
                assert torch.isnan(out_l[live:]).all()

    # 4. ernie55_router (cross-regime: small_8, small_16, small_32, small_64, small_80, ws_128 + select_16w, select_8w).
    p_rt_e = compile_ernie55_router_aot(live_rows=False)
    p_rt_l = compile_ernie55_router_aot(live_rows=True)
    x_rt_c = (torch.randn((112, 4096), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    w0 = torch.randn((512, 4096), dtype=torch.float32, device=dev, generator=gen) * 0.03
    w1 = torch.randn((512, 4096), dtype=torch.float32, device=dev, generator=gen) * 0.03
    bias = torch.randn((512,), dtype=torch.float32, device=dev, generator=gen) * 0.05
    scale = torch.randn((512,), dtype=torch.float32, device=dev, generator=gen).abs() * 0.5 + 0.5

    for bucket in (8, 16, 32, 64, 80, 112):
        x_in = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
        ids_l = torch.empty((bucket, 10), dtype=torch.int32, device=dev)
        wts_l = torch.empty((bucket, 10), dtype=torch.float32, device=dev)
        scr_l = torch.empty((2, bucket, 512), dtype=torch.float32, device=dev)
        ids_r, wts_r, scr_r = torch.empty_like(ids_l), torch.empty_like(wts_l), torch.empty_like(scr_l)
        sweep = [0, 1, 3, 16, 65, 112] if bucket == 112 else ([0, 1, 7, 65, 80] if bucket == 80 else _live_sweep_for(bucket))
        for live in sweep:
            x_in.copy_(x_rt_c[:bucket])
            if live < bucket:
                x_in[live:].fill_(float("nan"))
            ids_l.fill_(-123)
            wts_l.fill_(float("nan"))
            scr_l.fill_(float("nan"))
            d_live.fill_(live)
            p_rt_l.launch(x_in, w0, w1, bias, scale, ids_l, wts_l, scr_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_rt_e.launch(x_rt_c[:live].contiguous(), w0, w1, bias, scale,
                              ids_r[:live], wts_r[:live], scr_r[:, :live, :].contiguous(), scalars=(live,))
                torch.cuda.synchronize(dev)
                assert torch.equal(ids_l[:live], ids_r[:live]), f"router ids mismatch b={bucket} l={live}"
                _assert_f32_bitwise_eq(wts_l[:live], wts_r[:live], f"router wts mismatch b={bucket} l={live}")
                assert torch.isfinite(wts_l[:live]).all() and torch.count_nonzero(wts_l[:live]) > 0
            if live < bucket:
                assert torch.all(ids_l[live:] == -123), f"router ids tail touched b={bucket} l={live}"
                assert torch.isnan(wts_l[live:]).all(), f"router wts tail touched b={bucket} l={live}"
        if bucket in (64, 112):
            x_in.copy_(x_rt_c[:bucket])
            p_rt_e.launch(x_rt_c[:bucket].contiguous(), w0, w1, bias, scale, ids_r, wts_r, scr_r, scalars=(bucket,))
            for bad_val, expect_full in ((bucket + 7, True), (0xFFFFFFFF, False)):
                d_live.fill_(bad_val)
                ids_l.fill_(-123)
                wts_l.fill_(float("nan"))
                p_rt_l.launch(x_in, w0, w1, bias, scale, ids_l, wts_l, scr_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if expect_full:
                    assert torch.equal(ids_l, ids_r)
                    _assert_f32_bitwise_eq(wts_l, wts_r)
                else:
                    assert torch.all(ids_l == -123) and torch.isnan(wts_l).all()
            ids_l.fill_(-123)
            wts_l.fill_(float("nan"))
            _launch_with_null_live(p_rt_l, x_in, w0, w1, bias, scale, ids_l, wts_l, scr_l, None, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            assert torch.equal(ids_l, ids_r)
            _assert_f32_bitwise_eq(wts_l, wts_r)
            with kernel_resolution_guard(f"ernie55_router_b{bucket}"):
                d_live.fill_(bucket)
                p_rt_l.launch(x_in, w0, w1, bias, scale, ids_l, wts_l, scr_l, d_live, scalars=(bucket,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_rt_l.launch(x_in, w0, w1, bias, scale, ids_l, wts_l, scr_l, d_live, scalars=(bucket,))
                for live in (0, 1, 7, 31, bucket):
                    def _setup():
                        x_in.copy_(x_rt_c[:bucket])
                        if live < bucket:
                            x_in[live:].fill_(float("nan"))
                        ids_l.fill_(-123)
                        wts_l.fill_(float("nan"))
                        scr_l.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        assert torch.equal(ids_l[:live], ids_r[:live])
                        _assert_f32_bitwise_eq(wts_l[:live], wts_r[:live])
                    if live < bucket:
                        assert torch.all(ids_l[live:] == -123) and torch.isnan(wts_l[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ernie55_compressor_and_hca_live_rows_gpu():
    """Bitwise parity, -1 slot/empty-row semantics, split-count invariance, poisoned tail, and frozen graph replay for compressor + HCA."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ernie55_compressor import (
        compile_ernie55_compressor_commit_aot,
        compile_ernie55_compressor_pool_aot,
        compile_ernie55_swa_write_aot,
        main_page_bytes,
    )
    from b12x.integration.cuteafd.ernie55_hca import compile_ernie55_hca_aot

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(35103)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    phase = _yarn_phase_torch(512, dev)
    sm = _sm_count(dev)

    # 1. ernie55_swa_write (includes live -1 slot + OOB tail slots/positions).
    p_swa_e = compile_ernie55_swa_write_aot(live_rows=False)
    p_swa_l = compile_ernie55_swa_write_aot(live_rows=True)
    kv_c = (torch.randn((64, 512), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
    norm = (torch.randn((512,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    pos_c = torch.randint(0, 400, (64,), dtype=torch.int32, device=dev, generator=gen)
    slots_c = torch.arange(2, 66, dtype=torch.int32, device=dev)
    slots_c[2] = -1  # live sentinel skip

    for bucket in (4, 16, 64):
        kv_in = torch.empty((bucket, 512), dtype=torch.bfloat16, device=dev)
        pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        sl_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        rec_l = torch.empty((72, 584), dtype=torch.uint8, device=dev)
        rec_r = torch.empty_like(rec_l)
        for live in _live_sweep_for(bucket):
            kv_in.copy_(kv_c[:bucket])
            pos_in.copy_(pos_c[:bucket])
            sl_in.copy_(slots_c[:bucket])
            if live < bucket:
                kv_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(-999999)
                sl_in[live:].fill_(99999999)
            rec_l.fill_(0xA5)
            rec_r.fill_(0xA5)
            d_live.fill_(live)
            p_swa_l.launch(kv_in, norm, phase, pos_in, sl_in, rec_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_swa_e.launch(kv_c[:live].contiguous(), norm, phase,
                               pos_c[:live].contiguous(), slots_c[:live].contiguous(), rec_r, scalars=(live,))
                torch.cuda.synchronize(dev)
            _assert_u8_bitwise_eq(rec_l, rec_r, f"swa_write b={bucket} l={live}")
    # Clamping, NULL, frozen graph replay for swa_write.
    rec_l = torch.full((72, 584), 0xA5, dtype=torch.uint8, device=dev)
    rec_r = torch.full((72, 584), 0xA5, dtype=torch.uint8, device=dev)
    p_swa_e.launch(kv_c, norm, phase, pos_c, slots_c, rec_r, scalars=(64,))
    _launch_with_null_live(p_swa_l, kv_c, norm, phase, pos_c, slots_c, rec_l, None, scalars=(64,))
    torch.cuda.synchronize(dev)
    _assert_u8_bitwise_eq(rec_l, rec_r)
    with kernel_resolution_guard("ernie55_swa_write"):
        kv_in, pos_in, sl_in = kv_c.clone(), pos_c.clone(), slots_c.clone()
        d_live.fill_(64)
        p_swa_l.launch(kv_in, norm, phase, pos_in, sl_in, rec_l, d_live, scalars=(64,))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            p_swa_l.launch(kv_in, norm, phase, pos_in, sl_in, rec_l, d_live, scalars=(64,))
        for live in _graph_seq_for(64):
            def _setup():
                kv_in.copy_(kv_c)
                pos_in.copy_(pos_c)
                sl_in.copy_(slots_c)
                if live < 64:
                    kv_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(-999999)
                    sl_in[live:].fill_(99999999)
                rec_l.fill_(0xA5)
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            rec_r.fill_(0xA5)
            if live > 0:
                p_swa_e.launch(kv_c[:live].contiguous(), norm, phase,
                               pos_c[:live].contiguous(), slots_c[:live].contiguous(), rec_r, scalars=(live,))
                torch.cuda.synchronize(dev)
            _assert_u8_bitwise_eq(rec_l, rec_r)

    # 2. ernie55_compressor_pool & ernie55_compressor_commit.
    p_pool_e = compile_ernie55_compressor_pool_aot(live_rows=False)
    p_pool_l = compile_ernie55_compressor_pool_aot(live_rows=True)
    p_com_e = compile_ernie55_compressor_commit_aot(live_rows=False)
    p_com_l = compile_ernie55_compressor_commit_aot(live_rows=True)

    ape = torch.randn((128, 512), dtype=torch.float32, device=dev, generator=gen) * 0.2
    kv_state0 = torch.randn((16, 256, 512), dtype=torch.float32, device=dev, generator=gen) * 0.3
    sc_state0 = torch.randn((16, 256, 512), dtype=torch.float32, device=dev, generator=gen) * 0.3
    kv_cp_c = (torch.randn((64, 512), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
    gate_cp_c = (torch.randn((64, 512), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
    # Build per-sequence decode-step meta with unique (state, pos % 256) and unique output slots.
    meta_c = torch.zeros((64, 5), dtype=torch.int32, device=dev)
    pos_choices = (127, 255, 20, 45)
    next_comp_slot = 2
    for r in range(64):
        seq_slot = r // 4
        k_in_seq = r % 4
        pos_v = pos_choices[k_in_seq]
        is_boundary = (pos_v % 128 == 127)
        meta_c[r, 0] = pos_v
        meta_c[r, 1] = seq_slot
        meta_c[r, 2] = r
        meta_c[r, 3] = r + 1
        if is_boundary:
            meta_c[r, 4] = next_comp_slot
            next_comp_slot += 1
        else:
            meta_c[r, 4] = -1

    for bucket in (4, 16, 64):
        kv_in = torch.empty((bucket, 512), dtype=torch.bfloat16, device=dev)
        g_in = torch.empty_like(kv_in)
        m_in = torch.empty((bucket, 5), dtype=torch.int32, device=dev)
        rec_l = torch.empty((20, main_page_bytes(128)), dtype=torch.uint8, device=dev)
        rec_r = torch.empty_like(rec_l)
        ks_l, ss_l = torch.empty_like(kv_state0), torch.empty_like(sc_state0)
        ks_r, ss_r = torch.empty_like(kv_state0), torch.empty_like(sc_state0)
        for live in _live_sweep_for(bucket):
            kv_in.copy_(kv_cp_c[:bucket])
            g_in.copy_(gate_cp_c[:bucket])
            m_in.copy_(meta_c[:bucket])
            if live < bucket:
                kv_in[live:].fill_(float("nan"))
                g_in[live:].fill_(float("nan"))
                m_in[live:, 1] = 99999999
                m_in[live:, 3] = 99999999
                m_in[live:, 4] = 99999999
            rec_l.fill_(0xA5)
            rec_r.fill_(0xA5)
            ks_l.copy_(kv_state0)
            ss_l.copy_(sc_state0)
            ks_r.copy_(kv_state0)
            ss_r.copy_(sc_state0)
            d_live.fill_(live)
            p_pool_l.launch(kv_in, g_in, ape, norm, phase, m_in, kv_state0, sc_state0, rec_l, d_live, scalars=(bucket,))
            p_com_l.launch(kv_in, g_in, ape, m_in, ks_l, ss_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_pool_e.launch(kv_cp_c[:live].contiguous(), gate_cp_c[:live].contiguous(), ape, norm, phase,
                                meta_c[:live].contiguous(), kv_state0, sc_state0, rec_r, scalars=(live,))
                p_com_e.launch(kv_cp_c[:live].contiguous(), gate_cp_c[:live].contiguous(), ape,
                               meta_c[:live].contiguous(), ks_r, ss_r, scalars=(live,))
                torch.cuda.synchronize(dev)
            _assert_u8_bitwise_eq(rec_l, rec_r, f"compressor_pool b={bucket} l={live}")
            _assert_f32_bitwise_eq(ks_l, ks_r, f"compressor_commit ks b={bucket} l={live}")
            _assert_f32_bitwise_eq(ss_l, ss_r, f"compressor_commit ss b={bucket} l={live}")

    # Frozen graph replay for compressor_pool + compressor_commit.
    kv_in, g_in, m_in = kv_cp_c.clone(), gate_cp_c.clone(), meta_c.clone()
    rec_l = torch.empty((20, main_page_bytes(128)), dtype=torch.uint8, device=dev)
    rec_r = torch.empty_like(rec_l)
    ks_l, ss_l = kv_state0.clone(), sc_state0.clone()
    ks_r, ss_r = kv_state0.clone(), sc_state0.clone()
    with kernel_resolution_guard("ernie55_compressor_pool_commit"):
        d_live.fill_(64)
        p_pool_l.launch(kv_in, g_in, ape, norm, phase, m_in, kv_state0, sc_state0, rec_l, d_live, scalars=(64,))
        p_com_l.launch(kv_in, g_in, ape, m_in, ks_l, ss_l, d_live, scalars=(64,))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            p_pool_l.launch(kv_in, g_in, ape, norm, phase, m_in, kv_state0, sc_state0, rec_l, d_live, scalars=(64,))
            p_com_l.launch(kv_in, g_in, ape, m_in, ks_l, ss_l, d_live, scalars=(64,))
        for live in _graph_seq_for(64):
            def _setup():
                kv_in.copy_(kv_cp_c)
                g_in.copy_(gate_cp_c)
                m_in.copy_(meta_c)
                if live < 64:
                    kv_in[live:].fill_(float("nan"))
                    g_in[live:].fill_(float("nan"))
                    m_in[live:, 1] = 99999999
                    m_in[live:, 4] = 99999999
                rec_l.fill_(0xA5)
                ks_l.copy_(kv_state0)
                ss_l.copy_(sc_state0)
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            rec_r.fill_(0xA5)
            ks_r.copy_(kv_state0)
            ss_r.copy_(sc_state0)
            if live > 0:
                p_pool_e.launch(kv_cp_c[:live].contiguous(), gate_cp_c[:live].contiguous(), ape, norm, phase,
                                meta_c[:live].contiguous(), kv_state0, sc_state0, rec_r, scalars=(live,))
                p_com_e.launch(kv_cp_c[:live].contiguous(), gate_cp_c[:live].contiguous(), ape,
                               meta_c[:live].contiguous(), ks_r, ss_r, scalars=(live,))
                torch.cuda.synchronize(dev)
            _assert_u8_bitwise_eq(rec_l, rec_r)
            _assert_f32_bitwise_eq(ks_l, ks_r)
            _assert_f32_bitwise_eq(ss_l, ss_r)

    # 3. ernie55_hca (heads=32 split-K, heads=64 split-K, heads=64 direct _max_splits=1;
    #    including bucket=96 > 64 to prove split-decode invariance vs exact-row decode!).
    comp_cache, swa_cache = _make_hca_caches(1024, 160, dev, gen)
    comp_pages_n = comp_cache.shape[0]
    page_table = torch.randperm(comp_pages_n, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    # Mix of multi-split long context, short context, pos=0, and live pos=-1 empty row!
    pos_pattern = [131071, 2047, -1, 127, 0, 511, 8191, 255]
    pos_hca_c = torch.tensor([pos_pattern[i % len(pos_pattern)] for i in range(96)], dtype=torch.int32, device=dev)
    seq_hca_c = torch.zeros((96,), dtype=torch.int32, device=dev)
    swa_slots_c = torch.full((96, 128), -1, dtype=torch.int32, device=dev)
    for r in range(96):
        p_val = int(pos_hca_c[r].item())
        if p_val >= 0:
            n_w = min(128, p_val + 1)
            swa_slots_c[r, :n_w] = (torch.arange(n_w, dtype=torch.int32, device=dev) + r) % 160

    for heads, max_splits_opt in ((32, None), (64, None), (64, 1)):
        p_e = compile_ernie55_hca_aot(heads=heads, _max_splits=max_splits_opt, live_rows=False)
        p_l = compile_ernie55_hca_aot(heads=heads, _max_splits=max_splits_opt, live_rows=True)
        q_c = (torch.randn((96, heads, 512), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        sink = torch.randn((heads,), dtype=torch.float32, device=dev, generator=gen) * 0.3
        buckets_hca = (4, 16, 64) if max_splits_opt == 1 else (*BUCKETS, 96)
        for bucket in buckets_hca:
            q_in = torch.empty((bucket, heads, 512), dtype=torch.bfloat16, device=dev)
            pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            seq_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            sw_in = torch.empty((bucket, 128), dtype=torch.int32, device=dev)
            out_l = torch.empty_like(q_in)
            lse_l = torch.empty((bucket, heads), dtype=torch.float32, device=dev)
            out_r, lse_r = torch.empty_like(out_l), torch.empty_like(lse_l)
            scr_l = _alloc_prog_scratch(p_l, bucket, dev)
            scr_r = _alloc_prog_scratch(p_e, min(bucket, 64), dev)
            sweep = [0, 1, 7, 16, 64, 65, 96] if bucket == 96 else _live_sweep_for(bucket)
            for live in sweep:
                q_in.copy_(q_c[:bucket])
                pos_in.copy_(pos_hca_c[:bucket])
                seq_in.copy_(seq_hca_c[:bucket])
                sw_in.copy_(swa_slots_c[:bucket])
                if live < bucket:
                    q_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(-1)  # Must NOT trigger write_empty_row_and_exit for padded rows!
                    seq_in[live:].fill_(99999999)
                    sw_in[live:].fill_(99999999)
                out_l.fill_(float("nan"))
                lse_l.fill_(float("nan"))
                scr_l.fill_(0xFF)
                d_live.fill_(live)
                if max_splits_opt == 1:
                    p_l.launch(q_in, pos_in, seq_in, page_table, comp_cache, sw_in, swa_cache, sink,
                               out_l, lse_l, d_live, scalars=(bucket, comp_pages_n))
                else:
                    p_l.launch(q_in, pos_in, seq_in, page_table, comp_cache, sw_in, swa_cache, sink,
                               out_l, lse_l, scr_l, d_live, scalars=(bucket, comp_pages_n, sm))
                torch.cuda.synchronize(dev)
                if live > 0:
                    if max_splits_opt == 1:
                        p_e.launch(q_c[:live].contiguous(), pos_hca_c[:live].contiguous(), seq_hca_c[:live].contiguous(),
                                   page_table, comp_cache, swa_slots_c[:live].contiguous(), swa_cache, sink,
                                   out_r[:live], lse_r[:live], scalars=(live, comp_pages_n))
                    else:
                        # Reference is ALWAYS exact-row split-K decode (chunks of <=64 rows),
                        # proving bucket=96 with live=1/7/16/64/65/96 matches exact decode bitwise!
                        for start in range(0, live, 64):
                            end = min(live, start + 64)
                            n_sub = end - start
                            p_e.launch(
                                q_c[start:end].contiguous(),
                                pos_hca_c[start:end].contiguous(),
                                seq_hca_c[start:end].contiguous(),
                                page_table, comp_cache,
                                swa_slots_c[start:end].contiguous(),
                                swa_cache, sink,
                                out_r[start:end], lse_r[start:end], scr_r,
                                scalars=(n_sub, comp_pages_n, sm),
                            )
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"hca h{heads} ms={max_splits_opt} out b={bucket} l={live}")
                    _assert_f32_bitwise_eq(lse_l[:live], lse_r[:live], f"hca h{heads} ms={max_splits_opt} lse b={bucket} l={live}")
                    assert torch.isfinite(out_l[:live]).all()
                if live < bucket:
                    assert torch.isnan(out_l[live:]).all(), f"hca padded row overwritten b={bucket} l={live}"
                    assert torch.isnan(lse_l[live:]).all(), f"hca padded lse overwritten b={bucket} l={live}"

        # Clamping, NULL, frozen graph replay on bucket=64 for split-K HCA.
        if max_splits_opt is None:
            bucket = 64
            q_in, pos_in, seq_in, sw_in = q_c[:bucket].clone(), pos_hca_c[:bucket].clone(), seq_hca_c[:bucket].clone(), swa_slots_c[:bucket].clone()
            out_l, lse_l = torch.empty_like(q_in), torch.empty((bucket, heads), dtype=torch.float32, device=dev)
            out_r, lse_r = torch.empty_like(out_l), torch.empty_like(lse_l)
            scr_l = _alloc_prog_scratch(p_l, bucket, dev)
            scr_r = _alloc_prog_scratch(p_e, bucket, dev)
            p_e.launch(q_c[:bucket], pos_hca_c[:bucket], seq_hca_c[:bucket], page_table, comp_cache, swa_slots_c[:bucket], swa_cache, sink,
                       out_r, lse_r, scr_r, scalars=(bucket, comp_pages_n, sm))
            for bad_val, expect_full in ((bucket + 5, True), (0xFFFFFFFF, False)):
                d_live.fill_(bad_val)
                out_l.fill_(float("nan"))
                lse_l.fill_(float("nan"))
                p_l.launch(q_in, pos_in, seq_in, page_table, comp_cache, sw_in, swa_cache, sink,
                           out_l, lse_l, scr_l, d_live, scalars=(bucket, comp_pages_n, sm))
                torch.cuda.synchronize(dev)
                if expect_full:
                    _assert_bf16_bitwise_eq(out_l, out_r)
                    _assert_f32_bitwise_eq(lse_l, lse_r)
                else:
                    assert torch.isnan(out_l).all() and torch.isnan(lse_l).all()
            out_l.fill_(float("nan"))
            lse_l.fill_(float("nan"))
            _launch_with_null_live(p_l, q_in, pos_in, seq_in, page_table, comp_cache, sw_in, swa_cache, sink,
                                   out_l, lse_l, scr_l, None, scalars=(bucket, comp_pages_n, sm))
            torch.cuda.synchronize(dev)
            _assert_bf16_bitwise_eq(out_l, out_r)
            with kernel_resolution_guard(f"ernie55_hca_h{heads}"):
                d_live.fill_(bucket)
                p_l.launch(q_in, pos_in, seq_in, page_table, comp_cache, sw_in, swa_cache, sink,
                           out_l, lse_l, scr_l, d_live, scalars=(bucket, comp_pages_n, sm))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_l.launch(q_in, pos_in, seq_in, page_table, comp_cache, sw_in, swa_cache, sink,
                               out_l, lse_l, scr_l, d_live, scalars=(bucket, comp_pages_n, sm))
                for live in _graph_seq_for(bucket):
                    def _setup():
                        q_in.copy_(q_c[:bucket])
                        pos_in.copy_(pos_hca_c[:bucket])
                        seq_in.copy_(seq_hca_c[:bucket])
                        sw_in.copy_(swa_slots_c[:bucket])
                        if live < bucket:
                            q_in[live:].fill_(float("nan"))
                            pos_in[live:].fill_(-1)
                            seq_in[live:].fill_(99999999)
                            sw_in[live:].fill_(99999999)
                        out_l.fill_(float("nan"))
                        lse_l.fill_(float("nan"))
                        scr_l.fill_(0xFF)
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(out_l[:live], out_r[:live])
                        _assert_f32_bitwise_eq(lse_l[:live], lse_r[:live])
                    if live < bucket:
                        assert torch.isnan(out_l[live:]).all() and torch.isnan(lse_l[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ernie55_mla_dsa_live_rows_gpu():
    """Bitwise parity, all 6 KV formats, split-K + prefill paths, poisoned tail, and frozen graph replay for all 8 ernie55_mla_dsa compilers."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.ernie55_mla_dsa import (
        MLA_KV_CACHES,
        PAGE,
        SELECT_CHUNK,
        TOPK,
        UNION,
        compile_ernie55_hca_query_aot,
        compile_ernie55_index_post_aot,
        compile_ernie55_index_project_aot,
        compile_ernie55_index_select_aot,
        compile_ernie55_mla_attention_aot,
        compile_ernie55_mla_q_absorb_aot,
        compile_ernie55_mla_rank_pack_aot,
        compile_ernie55_mla_uv_aot,
        parse_mla_kv_cache,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(35104)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    phase_plain = _plain_phase_torch(512, dev)
    phase_yarn = _yarn_phase_torch(512, dev)
    sm = _sm_count(dev)

    # 1. ernie55_mla_rank_pack (all 6 KV formats + fp8 kv_a_stride=640).
    q_a_c = (torch.randn((64, 1024), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    kv_a_640_c = (torch.randn((64, 640), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    q_w = (torch.randn((1024,), device=dev, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    kv_w = (torch.randn((512,), device=dev, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    pos_c = torch.randint(0, 400, (64,), dtype=torch.int32, device=dev, generator=gen)
    slots_c = torch.arange(2, 66, dtype=torch.int32, device=dev)
    slots_c[2] = -1  # live sentinel skip

    rp_variants = [(k, 576) for k in MLA_KV_CACHES] + [("fp8", 640)]
    for kind, stride in rp_variants:
        layout = parse_mla_kv_cache(kind)
        p_e = compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=stride, live_rows=False)
        p_l = compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=stride, live_rows=True)
        kv_src = kv_a_640_c[:, :stride].contiguous()
        for bucket in (4, 16, 64):
            qa_in = torch.empty((bucket, 1024), dtype=torch.bfloat16, device=dev)
            kva_in = torch.empty((bucket, stride), dtype=torch.bfloat16, device=dev)
            pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            sl_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            qc_l, qc_r = torch.empty_like(qa_in), torch.empty_like(qa_in)
            if layout.content_fmt == "bf16":
                cache_l = torch.empty((72, 576), dtype=torch.bfloat16, device=dev)
            else:
                cache_l = torch.empty((72, layout.record_bytes), dtype=torch.uint8, device=dev)
            cache_r = torch.empty_like(cache_l)
            sweep = [0, 1, 3, bucket] if kind != "fp8" else _live_sweep_for(bucket)
            for live in sweep:
                qa_in.copy_(q_a_c[:bucket])
                kva_in.copy_(kv_src[:bucket])
                pos_in.copy_(pos_c[:bucket])
                sl_in.copy_(slots_c[:bucket])
                if live < bucket:
                    qa_in[live:].fill_(float("nan"))
                    kva_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(-999999)
                    sl_in[live:].fill_(99999999)
                qc_l.fill_(float("nan"))
                cache_l.view(torch.uint8).fill_(0xA5)
                cache_r.view(torch.uint8).fill_(0xA5)
                d_live.fill_(live)
                p_l.launch(qa_in, kva_in, q_w, kv_w, pos_in, sl_in, phase_plain, qc_l, cache_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_e.launch(q_a_c[:live].contiguous(), kv_src[:live].contiguous(), q_w, kv_w,
                               pos_c[:live].contiguous(), slots_c[:live].contiguous(), phase_plain,
                               qc_r[:live], cache_r, scalars=(live,))
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(qc_l[:live], qc_r[:live], f"rank_pack {kind} s{stride} qc b={bucket} l={live}")
                _assert_u8_bitwise_eq(cache_l, cache_r, f"rank_pack {kind} s{stride} cache b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(qc_l[live:]).all()
        if kind == "fp8" and stride == 576:
            with kernel_resolution_guard("ernie55_mla_rank_pack_fp8"):
                qa_in, kva_in, pos_in, sl_in = q_a_c.clone(), kv_src.clone(), pos_c.clone(), slots_c.clone()
                qc_l, qc_r = torch.empty_like(qa_in), torch.empty_like(qa_in)
                cache_l = torch.empty((72, layout.record_bytes), dtype=torch.uint8, device=dev)
                cache_r = torch.empty_like(cache_l)
                p_e.launch(q_a_c, kv_src, q_w, kv_w, pos_c, slots_c, phase_plain, qc_r, cache_r, scalars=(64,))
                d_live.fill_(64)
                p_l.launch(qa_in, kva_in, q_w, kv_w, pos_in, sl_in, phase_plain, qc_l, cache_l, d_live, scalars=(64,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_l.launch(qa_in, kva_in, q_w, kv_w, pos_in, sl_in, phase_plain, qc_l, cache_l, d_live, scalars=(64,))
                for live in _graph_seq_for(64):
                    def _setup():
                        qa_in.copy_(q_a_c)
                        kva_in.copy_(kv_src)
                        pos_in.copy_(pos_c)
                        sl_in.copy_(slots_c)
                        if live < 64:
                            qa_in[live:].fill_(float("nan"))
                            kva_in[live:].fill_(float("nan"))
                            pos_in[live:].fill_(-999999)
                            sl_in[live:].fill_(99999999)
                        qc_l.fill_(float("nan"))
                        cache_l.fill_(0xA5)
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(qc_l[:live], qc_r[:live])
                    if live < 64:
                        assert torch.isnan(qc_l[live:]).all()

    # 2. ernie55_mla_q_absorb (buckets 8, 16, 32, 64 -> tail_1h & tail_8h).
    p_qa_e = compile_ernie55_mla_q_absorb_aot(live_rows=False)
    p_qa_l = compile_ernie55_mla_q_absorb_aot(live_rows=True)
    q_raw_c = (torch.randn((64, 64, 256), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    w_uk = (torch.randn((64, 512, 192), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
    for bucket in (8, 16, 32, 64):
        q_in = torch.empty((bucket, 64, 256), dtype=torch.bfloat16, device=dev)
        pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        out_l = torch.empty((bucket, 64, 576), dtype=torch.bfloat16, device=dev)
        out_r = torch.empty_like(out_l)
        for live in _live_sweep_for(bucket):
            q_in.copy_(q_raw_c[:bucket])
            pos_in.copy_(pos_c[:bucket])
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(-999999)
            out_l.fill_(float("nan"))
            d_live.fill_(live)
            p_qa_l.launch(q_in, w_uk, pos_in, phase_plain, out_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_qa_e.launch(q_raw_c[:live].contiguous(), w_uk, pos_c[:live].contiguous(), phase_plain,
                              out_r[:live], scalars=(live,))
                torch.cuda.synchronize(dev)
                _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"mla_q_absorb b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(out_l[live:]).all()
    with kernel_resolution_guard("ernie55_mla_q_absorb"):
        q_in, pos_in = q_raw_c.clone(), pos_c.clone()
        out_l = torch.empty((64, 64, 576), dtype=torch.bfloat16, device=dev)
        out_r = torch.empty_like(out_l)
        p_qa_e.launch(q_raw_c, w_uk, pos_c, phase_plain, out_r, scalars=(64,))
        d_live.fill_(64)
        p_qa_l.launch(q_in, w_uk, pos_in, phase_plain, out_l, d_live, scalars=(64,))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            p_qa_l.launch(q_in, w_uk, pos_in, phase_plain, out_l, d_live, scalars=(64,))
        for live in _graph_seq_for(64):
            def _setup():
                q_in.copy_(q_raw_c)
                pos_in.copy_(pos_c)
                if live < 64:
                    q_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(-999999)
                out_l.fill_(float("nan"))
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            if live > 0:
                _assert_bf16_bitwise_eq(out_l[:live], out_r[:live])
            if live < 64:
                assert torch.isnan(out_l[live:]).all()

    # 3. ernie55_index_project (decode <=64 + prefill 96).
    p_ip_e = compile_ernie55_index_project_aot(live_rows=False)
    p_ip_l = compile_ernie55_index_project_aot(live_rows=True)
    x_ip_c = (torch.randn((96, 4096), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    qc_ip_c = (torch.randn((96, 1024), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    w_iq = (torch.randn((8192, 1024), device=dev, generator=gen) * 0.03).to(torch.bfloat16)
    w_ik = (torch.randn((128, 4096), device=dev, generator=gen) * 0.03).to(torch.bfloat16)
    w_iw = (torch.randn((64, 4096), device=dev, generator=gen) * 0.03).to(torch.bfloat16)
    for bucket in (4, 16, 64, 96):
        x_in = torch.empty((bucket, 4096), dtype=torch.bfloat16, device=dev)
        qc_in = torch.empty((bucket, 1024), dtype=torch.bfloat16, device=dev)
        iq_l = torch.empty((bucket, 64, 128), dtype=torch.bfloat16, device=dev)
        ik_l = torch.empty((bucket, 128), dtype=torch.bfloat16, device=dev)
        iw_l = torch.empty((bucket, 64), dtype=torch.bfloat16, device=dev)
        iq_r, ik_r, iw_r = torch.empty_like(iq_l), torch.empty_like(ik_l), torch.empty_like(iw_l)
        if bucket > 64:
            p_ip_e.launch(x_ip_c[:bucket], qc_ip_c[:bucket], w_iq, w_ik, w_iw, iq_r, ik_r, iw_r, scalars=(bucket,))
            torch.cuda.synchronize(dev)
        sweep = [0, 1, 7, 65, 96] if bucket == 96 else _live_sweep_for(bucket)
        for live in sweep:
            x_in.copy_(x_ip_c[:bucket])
            qc_in.copy_(qc_ip_c[:bucket])
            if live < bucket:
                x_in[live:].fill_(float("nan"))
                qc_in[live:].fill_(float("nan"))
            iq_l.fill_(float("nan"))
            ik_l.fill_(float("nan"))
            iw_l.fill_(float("nan"))
            d_live.fill_(live)
            p_ip_l.launch(x_in, qc_in, w_iq, w_ik, w_iw, iq_l, ik_l, iw_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                if bucket <= 64:
                    p_ip_e.launch(x_ip_c[:live].contiguous(), qc_ip_c[:live].contiguous(), w_iq, w_ik, w_iw,
                                  iq_r[:live], ik_r[:live], iw_r[:live], scalars=(live,))
                    torch.cuda.synchronize(dev)
                _assert_bf16_bitwise_eq(iq_l[:live], iq_r[:live], f"index_project iq b={bucket} l={live}")
                _assert_bf16_bitwise_eq(ik_l[:live], ik_r[:live], f"index_project ik b={bucket} l={live}")
                _assert_bf16_bitwise_eq(iw_l[:live], iw_r[:live], f"index_project iw b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(iq_l[live:]).all() and torch.isnan(ik_l[live:]).all() and torch.isnan(iw_l[live:]).all()

    # 4. ernie55_index_post (buckets 8, 64, 96 -> kernel_1h & kernel_8h).
    p_ipo_e = compile_ernie55_index_post_aot(live_rows=False)
    p_ipo_l = compile_ernie55_index_post_aot(live_rows=True)
    iq_c = (torch.randn((96, 64, 128), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    ik_c = (torch.randn((96, 128), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    iw_c = (torch.randn((96, 64), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    kw_b = (torch.randn((128,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    kb_b = (torch.randn((128,), device=dev, generator=gen) * 0.1).to(torch.bfloat16)
    pos96_c = torch.randint(0, 400, (96,), dtype=torch.int32, device=dev, generator=gen)
    sl96_c = torch.arange(2, 98, dtype=torch.int32, device=dev)
    sl96_c[2] = -1
    for bucket in (8, 64, 96):
        iq_in, ik_in, iw_in = iq_c[:bucket].clone(), ik_c[:bucket].clone(), iw_c[:bucket].clone()
        pos_in, sl_in = pos96_c[:bucket].clone(), sl96_c[:bucket].clone()
        q_l = torch.empty_like(iq_in)
        w_l = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
        c_l = torch.empty((104, 132), dtype=torch.uint8, device=dev)
        q_r, w_r, c_r = torch.empty_like(q_l), torch.empty_like(w_l), torch.empty_like(c_l)
        sweep = [0, 1, 7, 65, 96] if bucket == 96 else [0, 1, 3, bucket]
        for live in sweep:
            iq_in.copy_(iq_c[:bucket])
            ik_in.copy_(ik_c[:bucket])
            iw_in.copy_(iw_c[:bucket])
            pos_in.copy_(pos96_c[:bucket])
            sl_in.copy_(sl96_c[:bucket])
            if live < bucket:
                iq_in[live:].fill_(float("nan"))
                ik_in[live:].fill_(float("nan"))
                iw_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(-999999)
                sl_in[live:].fill_(99999999)
            q_l.fill_(float("nan"))
            w_l.fill_(float("nan"))
            c_l.fill_(0xA5)
            c_r.fill_(0xA5)
            d_live.fill_(live)
            p_ipo_l.launch(iq_in, ik_in, iw_in, kw_b, kb_b, pos_in, sl_in, phase_plain, q_l, w_l, c_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_ipo_e.launch(iq_c[:live].contiguous(), ik_c[:live].contiguous(), iw_c[:live].contiguous(),
                               kw_b, kb_b, pos96_c[:live].contiguous(), sl96_c[:live].contiguous(), phase_plain,
                               q_r[:live], w_r[:live], c_r, scalars=(live,))
                torch.cuda.synchronize(dev)
                _assert_bf16_bitwise_eq(q_l[:live], q_r[:live], f"index_post q b={bucket} l={live}")
                _assert_f32_bitwise_eq(w_l[:live], w_r[:live], f"index_post w b={bucket} l={live}")
            _assert_u8_bitwise_eq(c_l, c_r, f"index_post cache b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(q_l[live:]).all() and torch.isnan(w_l[live:]).all()

    # 5. ernie55_index_select (multi-chunk > 8192 + decode <=64 + wide-bucket 96 exact-row & FP64 oracle).
    from b12x.integration.cuteafd.ernie55_mla_dsa import WINDOW

    n_pages_sel = 36  # 36 * 256 = 9216 tokens (> 8192 super-chunk!)
    n_tok_sel = n_pages_sel * PAGE
    idx_cache = _make_index_records(n_tok_sel, dev, gen)
    pages_sel = torch.randperm(n_pages_sel, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    sel_width = n_tok_sel - 128  # 9088 > 8192 so BOTH seed_select_8k AND fold_chunk_8k run!
    pos_sel_pat = [n_tok_sel - 1, 2175, 0, -1, 8500, 3000]
    pos_sel_c = torch.tensor([pos_sel_pat[i % len(pos_sel_pat)] for i in range(96)], dtype=torch.int32, device=dev)
    seq_sel_c = torch.zeros((96,), dtype=torch.int32, device=dev)
    q_sel_c = (torch.randn((96, 64, 128), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    w_sel_c = torch.randn((96, 64), dtype=torch.float32, device=dev, generator=gen) * 0.2

    ord_sel = torch.arange(n_tok_sel, device=dev)
    slots_sel = pages_sel[0, ord_sel // PAGE].long() * PAGE + (ord_sel % PAGE)
    exact_keys_sel = (
        idx_cache[slots_sel, :128].contiguous().view(torch.float8_e4m3fn).double()
        * idx_cache[slots_sel, 128:].contiguous().view(torch.float32).double()
    )

    p_sel_e = compile_ernie55_index_select_aot(max_rows=96, max_context=16384, live_rows=False)
    p_sel_l = compile_ernie55_index_select_aot(max_rows=96, max_context=16384, live_rows=True)

    def _alloc_sel_scratch(rows_n):
        return [
            torch.full((rows_n, SELECT_CHUNK), -123.0, dtype=torch.float32, device=dev),
            torch.full((rows_n,), -123, dtype=torch.int32, device=dev),
            torch.full((rows_n, TOPK), -123.0, dtype=torch.float32, device=dev),
            torch.full((rows_n, TOPK), -123, dtype=torch.int32, device=dev),
            torch.full((rows_n, TOPK), -123.0, dtype=torch.float32, device=dev),
            torch.full((rows_n, TOPK), -123, dtype=torch.int32, device=dev),
            torch.full((rows_n, UNION), -123, dtype=torch.int32, device=dev),
            torch.full((rows_n,), -123, dtype=torch.int32, device=dev),
        ]

    for bucket in (4, 16, 64, 96):
        q_in = torch.empty((bucket, 64, 128), dtype=torch.bfloat16, device=dev)
        w_in = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
        pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        seq_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        sweep = [0, 1, 7, 16, 64, 65, 96] if bucket == 96 else [0, 1, 3, bucket]
        for live in sweep:
            q_in.copy_(q_sel_c[:bucket])
            w_in.copy_(w_sel_c[:bucket])
            pos_in.copy_(pos_sel_c[:bucket])
            seq_in.copy_(seq_sel_c[:bucket])
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                w_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999999)
                seq_in[live:].fill_(999999)
            buf_l = _alloc_sel_scratch(bucket)
            d_live.fill_(live)
            p_sel_l.launch(q_in, w_in, idx_cache, pos_in, seq_in, pages_sel, *buf_l, d_live,
                           scalars=(bucket, sel_width, n_pages_sel))
            torch.cuda.synchronize(dev)
            if live > 0:
                if live <= 64:
                    # Exact-row non-live oracle (rows = live <= 64 -> score_decode + 8K selector).
                    buf_r = _alloc_sel_scratch(live)
                    p_sel_e.launch(q_sel_c[:live].contiguous(), w_sel_c[:live].contiguous(), idx_cache,
                                   pos_sel_c[:live].contiguous(), seq_sel_c[:live].contiguous(), pages_sel,
                                   *buf_r, scalars=(live, sel_width, n_pages_sel))
                    torch.cuda.synchronize(dev)
                    ref_sel, ref_len = buf_r[-2], buf_r[-1]
                else:
                    # Reference for live > 64 is exact-row decode chunks of <= 64 rows.
                    ref_sel = torch.empty((live, UNION), dtype=torch.int32, device=dev)
                    ref_len = torch.empty((live,), dtype=torch.int32, device=dev)
                    for start in range(0, live, 64):
                        end = min(live, start + 64)
                        n_sub = end - start
                        buf_r = _alloc_sel_scratch(n_sub)
                        p_sel_e.launch(
                            q_sel_c[start:end].contiguous(), w_sel_c[start:end].contiguous(), idx_cache,
                            pos_sel_c[start:end].contiguous(), seq_sel_c[start:end].contiguous(), pages_sel,
                            *buf_r, scalars=(n_sub, sel_width, n_pages_sel),
                        )
                        torch.cuda.synchronize(dev)
                        ref_sel[start:end].copy_(buf_r[-2])
                        ref_len[start:end].copy_(buf_r[-1])
                assert torch.equal(buf_l[-2][:live], ref_sel), f"index_select selected b={bucket} l={live}"
                assert torch.equal(buf_l[-1][:live], ref_len), f"index_select lengths b={bucket} l={live}"
                if bucket == 96 and live == 7:
                    # Independent FP64 oracle on wide-bucket live=7 (covers >8192 top-k, 2175, 0, -1, 8500, 3000).
                    for r in range(live):
                        n_tot = int(pos_sel_c[r].item()) + 1
                        if n_tot <= 0:
                            exp_len = 0
                            exp_sel = torch.full((UNION,), -1, dtype=torch.int32, device=dev)
                        elif n_tot <= UNION:
                            exp_len = n_tot
                            exp_sel = torch.full((UNION,), -1, dtype=torch.int32, device=dev)
                            exp_sel[:n_tot] = slots_sel[:n_tot].int()
                        else:
                            exp_len = UNION
                            eff_pref = min(n_tot - WINDOW, sel_width)
                            dots = exact_keys_sel[:eff_pref] @ q_sel_c[r].double().T
                            sc64 = (dots.relu() * w_sel_c[r].double()).sum(dim=-1)
                            win = torch.argsort(sc64, descending=True, stable=True)[:TOPK].sort().values
                            exp_sel = torch.cat((slots_sel[win], slots_sel[n_tot - WINDOW : n_tot])).int()
                        assert int(buf_l[-1][r].item()) == exp_len, f"index_select FP64 len mismatch b={bucket} r={r}"
                        assert torch.equal(buf_l[-2][r], exp_sel), f"index_select FP64 sel mismatch b={bucket} r={r}"
            if live < bucket:
                assert torch.all(buf_l[-2][live:] == -123), f"index_select selected tail touched b={bucket} l={live}"
                assert torch.all(buf_l[-1][live:] == -123), f"index_select lengths tail touched b={bucket} l={live}"

    # Frozen graph replay + NULL/clamp for index_select on bucket=64 and bucket=96.
    for bucket in (64, 96):
        q_in, w_in, pos_in, seq_in = (
            q_sel_c[:bucket].clone(),
            w_sel_c[:bucket].clone(),
            pos_sel_c[:bucket].clone(),
            seq_sel_c[:bucket].clone(),
        )
        buf_l = _alloc_sel_scratch(bucket)
        ref_sel = torch.empty((bucket, UNION), dtype=torch.int32, device=dev)
        ref_len = torch.empty((bucket,), dtype=torch.int32, device=dev)
        for start in range(0, bucket, 64):
            end = min(bucket, start + 64)
            n_sub = end - start
            buf_r = _alloc_sel_scratch(n_sub)
            p_sel_e.launch(
                q_sel_c[start:end].contiguous(), w_sel_c[start:end].contiguous(), idx_cache,
                pos_sel_c[start:end].contiguous(), seq_sel_c[start:end].contiguous(), pages_sel,
                *buf_r, scalars=(n_sub, sel_width, n_pages_sel),
            )
            torch.cuda.synchronize(dev)
            ref_sel[start:end].copy_(buf_r[-2])
            ref_len[start:end].copy_(buf_r[-1])
        with kernel_resolution_guard(f"ernie55_index_select_b{bucket}"):
            d_live.fill_(bucket)
            p_sel_l.launch(q_in, w_in, idx_cache, pos_in, seq_in, pages_sel, *buf_l, d_live,
                           scalars=(bucket, sel_width, n_pages_sel))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                p_sel_l.launch(q_in, w_in, idx_cache, pos_in, seq_in, pages_sel, *buf_l, d_live,
                               scalars=(bucket, sel_width, n_pages_sel))
            graph_sweep = (0, 1, 7, 16, 64, 65, 96) if bucket == 96 else (0, 1, 7, 31, 64)
            for live in graph_sweep:
                def _setup():
                    q_in.copy_(q_sel_c[:bucket])
                    w_in.copy_(w_sel_c[:bucket])
                    pos_in.copy_(pos_sel_c[:bucket])
                    seq_in.copy_(seq_sel_c[:bucket])
                    if live < bucket:
                        q_in[live:].fill_(float("nan"))
                        w_in[live:].fill_(float("nan"))
                        pos_in[live:].fill_(999999)
                        seq_in[live:].fill_(999999)
                    buf_l[-2].fill_(-123)
                    buf_l[-1].fill_(-123)
                    d_live.fill_(live)
                _assert_captured_replay_no_alloc(graph, _setup)
                if live > 0:
                    assert torch.equal(buf_l[-2][:live], ref_sel[:live])
                    assert torch.equal(buf_l[-1][:live], ref_len[:live])
                if live < bucket:
                    assert torch.all(buf_l[-2][live:] == -123) and torch.all(buf_l[-1][live:] == -123)

    # 6. ernie55_mla_attention (all 6 KV formats + fp8 direct _max_splits=1;
    #    including bucket=96 > 64 to prove split-decode invariance vs exact-row decode!).
    n_kv_pool = 2560
    q_mla_c = (torch.randn((96, 64, 576), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    sink_mla = (torch.randn((64,), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    len_pat = [2176, 513, 0, 1, 1024, 33]
    lens_mla_c = torch.tensor([len_pat[i % len(len_pat)] for i in range(96)], dtype=torch.int32, device=dev)
    sel_mla_c = torch.full((96, UNION), -1, dtype=torch.int32, device=dev)
    for r in range(96):
        ln = int(lens_mla_c[r].item())
        if ln > 0:
            sel_mla_c[r, :ln] = (torch.arange(ln, dtype=torch.int32, device=dev) + r * 7) % n_kv_pool

    attn_variants = [(k, None) for k in MLA_KV_CACHES] + [("fp8", 1)]
    for kind, ms_opt in attn_variants:
        cache = _make_mla_cache_records(kind, n_kv_pool, dev, gen)
        p_e = compile_ernie55_mla_attention_aot(kind=kind, _max_splits=ms_opt, live_rows=False)
        p_l = compile_ernie55_mla_attention_aot(kind=kind, _max_splits=ms_opt, live_rows=True)
        buckets_a = (4, 16, 64) if ms_opt == 1 else (4, 16, 64, 96)
        for bucket in buckets_a:
            q_in = torch.empty((bucket, 64, 576), dtype=torch.bfloat16, device=dev)
            sel_in = torch.empty((bucket, UNION), dtype=torch.int32, device=dev)
            len_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            lat_l = torch.empty((bucket, 64, 512), dtype=torch.bfloat16, device=dev)
            lse_l = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
            lat_r, lse_r = torch.empty_like(lat_l), torch.empty_like(lse_l)
            scr_l = _alloc_prog_scratch(p_l, bucket, dev)
            scr_r = _alloc_prog_scratch(p_e, min(bucket, 64), dev)
            sweep = [0, 1, 7, 16, 64, 65, 96] if bucket == 96 else ([0, 1, 3, bucket] if kind != "fp8" else _live_sweep_for(bucket))
            for live in sweep:
                q_in.copy_(q_mla_c[:bucket])
                sel_in.copy_(sel_mla_c[:bucket])
                len_in.copy_(lens_mla_c[:bucket])
                if live < bucket:
                    q_in[live:].fill_(float("nan"))
                    sel_in[live:].fill_(99999999)
                    len_in[live:].fill_(0)  # Must NOT trigger write_empty_row_and_exit for padded rows!
                lat_l.fill_(float("nan"))
                lse_l.fill_(float("nan"))
                scr_l.fill_(0xFF)
                d_live.fill_(live)
                if ms_opt == 1:
                    p_l.launch(q_in, cache, sel_in, len_in, sink_mla, lat_l, lse_l, d_live, scalars=(bucket,))
                else:
                    p_l.launch(q_in, cache, sel_in, len_in, sink_mla, lat_l, lse_l, scr_l, d_live, scalars=(bucket, sm))
                torch.cuda.synchronize(dev)
                if live > 0:
                    if ms_opt == 1:
                        p_e.launch(q_mla_c[:live].contiguous(), cache, sel_mla_c[:live].contiguous(),
                                   lens_mla_c[:live].contiguous(), sink_mla, lat_r[:live], lse_r[:live], scalars=(live,))
                    else:
                        # Reference is ALWAYS exact-row split-K decode (chunks of <=64 rows),
                        # proving bucket=96 with live=1/7/16/64/65/96 matches exact decode bitwise!
                        for start in range(0, live, 64):
                            end = min(live, start + 64)
                            n_sub = end - start
                            p_e.launch(
                                q_mla_c[start:end].contiguous(),
                                cache,
                                sel_mla_c[start:end].contiguous(),
                                lens_mla_c[start:end].contiguous(),
                                sink_mla,
                                lat_r[start:end], lse_r[start:end], scr_r,
                                scalars=(n_sub, sm),
                            )
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(lat_l[:live], lat_r[:live], f"mla_attn {kind} ms={ms_opt} lat b={bucket} l={live}")
                    _assert_f32_bitwise_eq(lse_l[:live], lse_r[:live], f"mla_attn {kind} ms={ms_opt} lse b={bucket} l={live}")
                    assert torch.isfinite(lat_l[:live]).all()
                if live < bucket:
                    assert torch.isnan(lat_l[live:]).all(), f"mla_attn {kind} padded row overwritten b={bucket} l={live}"
                    assert torch.isnan(lse_l[live:]).all()
        if kind == "fp8" and ms_opt is None:
            bucket = 64
            q_in, sel_in, len_in = q_mla_c[:bucket].clone(), sel_mla_c[:bucket].clone(), lens_mla_c[:bucket].clone()
            lat_l = torch.empty((bucket, 64, 512), dtype=torch.bfloat16, device=dev)
            lse_l = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
            lat_r, lse_r = torch.empty_like(lat_l), torch.empty_like(lse_l)
            scr_l, scr_r = _alloc_prog_scratch(p_l, bucket, dev), _alloc_prog_scratch(p_e, bucket, dev)
            p_e.launch(q_mla_c[:bucket], cache, sel_mla_c[:bucket], lens_mla_c[:bucket], sink_mla,
                       lat_r, lse_r, scr_r, scalars=(bucket, sm))
            for bad_val, expect_full in ((bucket + 11, True), (0xFFFFFFFF, False)):
                d_live.fill_(bad_val)
                lat_l.fill_(float("nan"))
                lse_l.fill_(float("nan"))
                p_l.launch(q_in, cache, sel_in, len_in, sink_mla, lat_l, lse_l, scr_l, d_live, scalars=(bucket, sm))
                torch.cuda.synchronize(dev)
                if expect_full:
                    _assert_bf16_bitwise_eq(lat_l, lat_r)
                else:
                    assert torch.isnan(lat_l).all() and torch.isnan(lse_l).all()
            lat_l.fill_(float("nan"))
            lse_l.fill_(float("nan"))
            _launch_with_null_live(p_l, q_in, cache, sel_in, len_in, sink_mla, lat_l, lse_l, scr_l, None, scalars=(bucket, sm))
            torch.cuda.synchronize(dev)
            _assert_bf16_bitwise_eq(lat_l, lat_r)
            with kernel_resolution_guard("ernie55_mla_attention_fp8"):
                d_live.fill_(bucket)
                p_l.launch(q_in, cache, sel_in, len_in, sink_mla, lat_l, lse_l, scr_l, d_live, scalars=(bucket, sm))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_l.launch(q_in, cache, sel_in, len_in, sink_mla, lat_l, lse_l, scr_l, d_live, scalars=(bucket, sm))
                for live in _graph_seq_for(bucket):
                    def _setup():
                        q_in.copy_(q_mla_c[:bucket])
                        sel_in.copy_(sel_mla_c[:bucket])
                        len_in.copy_(lens_mla_c[:bucket])
                        if live < bucket:
                            q_in[live:].fill_(float("nan"))
                            sel_in[live:].fill_(99999999)
                            len_in[live:].fill_(0)
                        lat_l.fill_(float("nan"))
                        lse_l.fill_(float("nan"))
                        scr_l.fill_(0xFF)
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(lat_l[:live], lat_r[:live])
                        _assert_f32_bitwise_eq(lse_l[:live], lse_r[:live])
                    if live < bucket:
                        assert torch.isnan(lat_l[live:]).all() and torch.isnan(lse_l[live:]).all()

    # 7. ernie55_mla_uv (decode <=64 + prefill 96).
    p_uv_e = compile_ernie55_mla_uv_aot(live_rows=False)
    p_uv_l = compile_ernie55_mla_uv_aot(live_rows=True)
    lat_uv_c = (torch.randn((96, 64, 512), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    w_uv = (torch.randn((64, 256, 512), device=dev, generator=gen) * 0.04).to(torch.bfloat16)
    for bucket in (4, 16, 64, 96):
        lat_in = torch.empty((bucket, 64, 512), dtype=torch.bfloat16, device=dev)
        out_l = torch.empty((bucket, 64, 256), dtype=torch.bfloat16, device=dev)
        out_r = torch.empty_like(out_l)
        if bucket > 64:
            p_uv_e.launch(lat_uv_c[:bucket], w_uv, out_r, scalars=(bucket,))
            torch.cuda.synchronize(dev)
        sweep = [0, 1, 7, 65, 96] if bucket == 96 else [0, 1, 3, bucket]
        for live in sweep:
            lat_in.copy_(lat_uv_c[:bucket])
            if live < bucket:
                lat_in[live:].fill_(float("nan"))
            out_l.fill_(float("nan"))
            d_live.fill_(live)
            p_uv_l.launch(lat_in, w_uv, out_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                if bucket <= 64:
                    p_uv_e.launch(lat_uv_c[:live].contiguous(), w_uv, out_r[:live], scalars=(live,))
                    torch.cuda.synchronize(dev)
                _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"mla_uv b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(out_l[live:]).all()

    # 8. ernie55_hca_query (heads=32, 64; buckets 8, 64, 96 -> kernel_1h & kernel_8h).
    for heads in (32, 64):
        p_hq_e = compile_ernie55_hca_query_aot(heads=heads, live_rows=False)
        p_hq_l = compile_ernie55_hca_query_aot(heads=heads, live_rows=True)
        raw_c = (torch.randn((96, heads, 512), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
        for bucket in (8, 64, 96):
            raw_in = torch.empty((bucket, heads, 512), dtype=torch.bfloat16, device=dev)
            pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            out_l, out_r = torch.empty_like(raw_in), torch.empty_like(raw_in)
            sweep = [0, 1, 7, 65, 96] if bucket == 96 else [0, 1, 3, bucket]
            for live in sweep:
                raw_in.copy_(raw_c[:bucket])
                pos_in.copy_(pos96_c[:bucket])
                if live < bucket:
                    raw_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(-999999)
                out_l.fill_(float("nan"))
                d_live.fill_(live)
                p_hq_l.launch(raw_in, pos_in, phase_yarn, out_l, d_live, scalars=(bucket,))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_hq_e.launch(raw_c[:live].contiguous(), pos96_c[:live].contiguous(), phase_yarn,
                                  out_r[:live], scalars=(live,))
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"hca_query h{heads} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(out_l[live:]).all()
        if heads == 64:
            with kernel_resolution_guard("ernie55_hca_query_h64"):
                raw_in, pos_in = raw_c[:64].clone(), pos96_c[:64].clone()
                out_l, out_r = torch.empty_like(raw_in), torch.empty_like(raw_in)
                p_hq_e.launch(raw_c[:64], pos96_c[:64], phase_yarn, out_r, scalars=(64,))
                d_live.fill_(64)
                p_hq_l.launch(raw_in, pos_in, phase_yarn, out_l, d_live, scalars=(64,))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    p_hq_l.launch(raw_in, pos_in, phase_yarn, out_l, d_live, scalars=(64,))
                for live in _graph_seq_for(64):
                    def _setup():
                        raw_in.copy_(raw_c[:64])
                        pos_in.copy_(pos96_c[:64])
                        if live < 64:
                            raw_in[live:].fill_(float("nan"))
                            pos_in[live:].fill_(-999999)
                        out_l.fill_(float("nan"))
                        d_live.fill_(live)
                    _assert_captured_replay_no_alloc(graph, _setup)
                    if live > 0:
                        _assert_bf16_bitwise_eq(out_l[:live], out_r[:live])
                    if live < 64:
                        assert torch.isnan(out_l[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ernie55_context_live_rows_gpu():
    """Bitwise parity, multi-chunk (>8192) score+fold+partition, all 6 KV partial formats, combine, and frozen graph replay for ernie55_context."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import ernie55_context as ctx
    from b12x.integration.cuteafd.ernie55_mla_dsa import (
        MLA_KV_CACHES,
        PAGE,
        SELECT_CHUNK,
        TOPK,
        UNION,
        parse_mla_kv_cache,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(35105)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    sm = _sm_count(dev)

    # 1. ernie55_context_scatter.
    p_sc_e = ctx.compile_ernie55_context_scatter_aot(live_rows=False)
    p_sc_l = ctx.compile_ernie55_context_scatter_aot(live_rows=True)
    rec_bytes = 656
    packed_mla_c = torch.randint(0, 255, (64, rec_bytes), dtype=torch.uint8, device=dev, generator=gen)
    packed_idx_c = torch.randint(0, 255, (64, 132), dtype=torch.uint8, device=dev, generator=gen)
    # Mix even-page (rank 0) and odd-page (rank 1) slots + live -1 sentinel!
    slots_sc_c = torch.tensor(
        [((r % 4) * PAGE + (r * 3) % PAGE) for r in range(64)],
        dtype=torch.int32, device=dev,
    )
    slots_sc_c[2] = -1
    for bucket in (4, 16, 64):
        pm_in = torch.empty((bucket, rec_bytes), dtype=torch.uint8, device=dev)
        pi_in = torch.empty((bucket, 132), dtype=torch.uint8, device=dev)
        sl_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        mla_l = [torch.empty((2 * PAGE, rec_bytes), dtype=torch.uint8, device=dev) for _ in range(2)]
        idx_l = [torch.empty((2 * PAGE, 132), dtype=torch.uint8, device=dev) for _ in range(2)]
        mla_r = [torch.empty_like(t) for t in mla_l]
        idx_r = [torch.empty_like(t) for t in idx_l]
        for live in _live_sweep_for(bucket):
            pm_in.copy_(packed_mla_c[:bucket])
            pi_in.copy_(packed_idx_c[:bucket])
            sl_in.copy_(slots_sc_c[:bucket])
            if live < bucket:
                pm_in[live:].fill_(0xFF)
                pi_in[live:].fill_(0xFF)
                sl_in[live:].fill_(99999999)
            for t in (*mla_l, *idx_l, *mla_r, *idx_r):
                t.fill_(0xA5)
            d_live.fill_(live)
            p_sc_l.launch(pm_in, pi_in, sl_in, *mla_l, *idx_l, d_live, scalars=(bucket, rec_bytes))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_sc_e.launch(packed_mla_c[:live].contiguous(), packed_idx_c[:live].contiguous(),
                              slots_sc_c[:live].contiguous(), *mla_r, *idx_r, scalars=(live, rec_bytes))
                torch.cuda.synchronize(dev)
            for a, b in zip((*mla_l, *idx_l), (*mla_r, *idx_r)):
                _assert_u8_bitwise_eq(a, b, f"context_scatter b={bucket} l={live}")

    # 2. ernie55_context_score + ernie55_context_fold + ernie55_context_partition (multi-chunk > 8192).
    n_pages = 36  # 36 * 256 = 9216 tokens (> 8192 so seed_select_8k, update_bound, fold_chunk_8k, union_sorted all execute!)
    n_tok = n_pages * PAGE
    pages = torch.randperm(n_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    full_idx = _make_index_records(n_tok, dev, gen)
    bank_tok = ((n_pages + 1) // 2) * PAGE
    banks = [torch.empty((bank_tok, 132), dtype=torch.uint8, device=dev) for _ in range(2)]
    all_slots = (pages[0].repeat_interleave(PAGE) * PAGE + torch.arange(PAGE, device=dev).repeat(n_pages)).long()
    loc = (all_slots // (2 * PAGE)) * PAGE + (all_slots % PAGE)
    for rk in range(2):
        mask = (all_slots // PAGE) % 2 == rk
        banks[rk][loc[mask]] = full_idx[mask]

    width = n_tok - 128
    pos_pat = [n_tok - 1, 2175, 0, -1, 8500, 3000]
    pos_ctx_c = torch.tensor([pos_pat[i % len(pos_pat)] for i in range(64)], dtype=torch.int32, device=dev)
    seq_ctx_c = torch.zeros((64,), dtype=torch.int32, device=dev)
    q_ctx_c = (torch.randn((64, 64, 128), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
    w_ctx_c = torch.randn((64, 64), dtype=torch.float32, device=dev, generator=gen) * 0.2

    p_score_e = ctx.compile_ernie55_context_score_aot(live_rows=False)
    p_score_l = ctx.compile_ernie55_context_score_aot(live_rows=True)
    p_fold_e = ctx.compile_ernie55_context_fold_aot(live_rows=False)
    p_fold_l = ctx.compile_ernie55_context_fold_aot(live_rows=True)
    p_part_e = ctx.compile_ernie55_context_partition_aot(live_rows=False)
    p_part_l = ctx.compile_ernie55_context_partition_aot(live_rows=True)

    def _alloc_ctx_bufs(rows_n):
        return (
            torch.full((rows_n, SELECT_CHUNK), -123.0, dtype=torch.float32, device=dev),  # logits
            torch.full((rows_n, 128), -123.0, dtype=torch.float32, device=dev),           # tile_bounds
            torch.full((rows_n,), -123, dtype=torch.int32, device=dev),                   # prefix
            torch.full((rows_n, TOPK), -123.0, dtype=torch.float32, device=dev),          # values
            torch.full((rows_n, TOPK), -123, dtype=torch.int32, device=dev),              # indices
            torch.full((rows_n, TOPK), -123.0, dtype=torch.float32, device=dev),          # values_alt
            torch.full((rows_n, TOPK), -123, dtype=torch.int32, device=dev),              # indices_alt
            torch.full((rows_n, UNION), -123, dtype=torch.int32, device=dev),             # selected
            torch.full((rows_n,), -123, dtype=torch.int32, device=dev),                   # lengths
            torch.full((rows_n, UNION), -123, dtype=torch.int32, device=dev),             # sel0
            torch.full((rows_n,), -123, dtype=torch.int32, device=dev),                   # len0
            torch.full((rows_n, UNION), -123, dtype=torch.int32, device=dev),             # sel1
            torch.full((rows_n,), -123, dtype=torch.int32, device=dev),                   # len1
        )

    def _run_ctx_chain(use_live, q_t, w_t, pos_t, seq_t, bufs, rows_n):
        logits, tb, pref, vals, idxs, valt, ialt, sel, lens, s0, l0, s1, l1 = bufs
        for off in range(0, width, 8192):
            for rk in (1, 0):
                if use_live:
                    p_score_l.launch(q_t, w_t, banks[rk], pos_t, seq_t, pages, logits, tb, valt, ialt, sel, pref,
                                     d_live, scalars=(rows_n, width, n_pages, off, rk))
                else:
                    p_score_e.launch(q_t, w_t, banks[rk], pos_t, seq_t, pages, logits, tb, valt, ialt, sel, pref,
                                     scalars=(rows_n, width, n_pages, off, rk))
            if use_live:
                p_fold_l.launch(q_t, w_t, *banks, pos_t, seq_t, pages, logits, tb, pref,
                                vals, idxs, valt, ialt, sel, lens, d_live, scalars=(rows_n, width, n_pages, off))
            else:
                p_fold_e.launch(q_t, w_t, *banks, pos_t, seq_t, pages, logits, tb, pref,
                                vals, idxs, valt, ialt, sel, lens, scalars=(rows_n, width, n_pages, off))
        if use_live:
            p_part_l.launch(sel, lens, s0, l0, s1, l1, d_live, scalars=(rows_n,))
        else:
            p_part_e.launch(sel, lens, s0, l0, s1, l1, scalars=(rows_n,))

    for bucket in (4, 16, 64):
        q_in = torch.empty((bucket, 64, 128), dtype=torch.bfloat16, device=dev)
        w_in = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
        pos_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        seq_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
        for live in [0, 1, 3, bucket]:
            q_in.copy_(q_ctx_c[:bucket])
            w_in.copy_(w_ctx_c[:bucket])
            pos_in.copy_(pos_ctx_c[:bucket])
            seq_in.copy_(seq_ctx_c[:bucket])
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                w_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999999)
                seq_in[live:].fill_(999999)
            bufs_l = _alloc_ctx_bufs(bucket)
            d_live.fill_(live)
            _run_ctx_chain(True, q_in, w_in, pos_in, seq_in, bufs_l, bucket)
            torch.cuda.synchronize(dev)
            if live > 0:
                bufs_r = _alloc_ctx_bufs(live)
                _run_ctx_chain(False, q_ctx_c[:live].contiguous(), w_ctx_c[:live].contiguous(),
                               pos_ctx_c[:live].contiguous(), seq_ctx_c[:live].contiguous(), bufs_r, live)
                torch.cuda.synchronize(dev)
                for idx_out in (7, 8, 9, 10, 11, 12):
                    assert torch.equal(bufs_l[idx_out][:live], bufs_r[idx_out]), f"ctx chain out {idx_out} b={bucket} l={live}"
            if live < bucket:
                for idx_out in (7, 8, 9, 10, 11, 12):
                    assert torch.all(bufs_l[idx_out][live:] == -123), f"ctx chain tail {idx_out} touched b={bucket} l={live}"

    # Frozen graph replay for score+fold+partition on bucket=64.
    bucket = 64
    q_in, w_in, pos_in, seq_in = q_ctx_c.clone(), w_ctx_c.clone(), pos_ctx_c.clone(), seq_ctx_c.clone()
    bufs_l, bufs_r = _alloc_ctx_bufs(bucket), _alloc_ctx_bufs(bucket)
    _run_ctx_chain(False, q_ctx_c, w_ctx_c, pos_ctx_c, seq_ctx_c, bufs_r, bucket)
    torch.cuda.synchronize(dev)
    with kernel_resolution_guard("ernie55_context_score_fold_partition"):
        d_live.fill_(bucket)
        _run_ctx_chain(True, q_in, w_in, pos_in, seq_in, bufs_l, bucket)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_ctx_chain(True, q_in, w_in, pos_in, seq_in, bufs_l, bucket)
        for live in (0, 1, 7, 31, 64):
            def _setup():
                q_in.copy_(q_ctx_c)
                w_in.copy_(w_ctx_c)
                pos_in.copy_(pos_ctx_c)
                seq_in.copy_(seq_ctx_c)
                if live < bucket:
                    q_in[live:].fill_(float("nan"))
                    pos_in[live:].fill_(999999)
                    seq_in[live:].fill_(999999)
                for idx_out in (7, 8, 9, 10, 11, 12):
                    bufs_l[idx_out].fill_(-123)
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            if live > 0:
                for idx_out in (7, 8, 9, 10, 11, 12):
                    assert torch.equal(bufs_l[idx_out][:live], bufs_r[idx_out][:live])
            if live < bucket:
                for idx_out in (7, 8, 9, 10, 11, 12):
                    assert torch.all(bufs_l[idx_out][live:] == -123)

    # 3. ernie55_context_partial (all 6 KV formats) + ernie55_context_combine.
    n_kv_ctx = 1024
    q_cp_c = (torch.randn((64, 64, 576), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    len_cp_pat = [451, 1, 0, 128, 700, 33]
    lens_cp_c = torch.tensor([len_cp_pat[i % len(len_cp_pat)] for i in range(64)], dtype=torch.int32, device=dev)
    sel_cp_c = torch.full((64, UNION), -1, dtype=torch.int32, device=dev)
    for r in range(64):
        ln = int(lens_cp_c[r].item())
        if ln > 0:
            sel_cp_c[r, :ln] = (torch.arange(ln, dtype=torch.int32, device=dev) + r * 5) % n_kv_ctx

    for kind in MLA_KV_CACHES:
        cache = _make_mla_cache_records(kind, n_kv_ctx, dev, gen)
        p_e = ctx.compile_ernie55_context_partial_aot(kind=kind, live_rows=False)
        p_l = ctx.compile_ernie55_context_partial_aot(kind=kind, live_rows=True)
        for bucket in (4, 16, 64):
            q_in = torch.empty((bucket, 64, 576), dtype=torch.bfloat16, device=dev)
            sel_in = torch.empty((bucket, UNION), dtype=torch.int32, device=dev)
            len_in = torch.empty((bucket,), dtype=torch.int32, device=dev)
            lat_l = torch.empty((bucket, 64, 512), dtype=torch.bfloat16, device=dev)
            lse_l = torch.empty((bucket, 64), dtype=torch.float32, device=dev)
            lat_r, lse_r = torch.empty_like(lat_l), torch.empty_like(lse_l)
            scr_l, scr_r = _alloc_prog_scratch(p_l, bucket, dev), _alloc_prog_scratch(p_e, bucket, dev)
            for live in [0, 1, 3, bucket]:
                q_in.copy_(q_cp_c[:bucket])
                sel_in.copy_(sel_cp_c[:bucket])
                len_in.copy_(lens_cp_c[:bucket])
                if live < bucket:
                    q_in[live:].fill_(float("nan"))
                    sel_in[live:].fill_(99999999)
                    len_in[live:].fill_(0)
                lat_l.fill_(float("nan"))
                lse_l.fill_(float("nan"))
                scr_l.fill_(0xFF)
                d_live.fill_(live)
                p_l.launch(q_in, cache, sel_in, len_in, lat_l, lse_l, scr_l, d_live, scalars=(bucket, sm))
                torch.cuda.synchronize(dev)
                if live > 0:
                    p_e.launch(q_cp_c[:live].contiguous(), cache, sel_cp_c[:live].contiguous(),
                               lens_cp_c[:live].contiguous(), lat_r[:live], lse_r[:live], scr_r, scalars=(live, sm))
                    torch.cuda.synchronize(dev)
                    _assert_bf16_bitwise_eq(lat_l[:live], lat_r[:live], f"ctx_partial {kind} lat b={bucket} l={live}")
                    _assert_f32_bitwise_eq(lse_l[:live], lse_r[:live], f"ctx_partial {kind} lse b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(lat_l[live:]).all() and torch.isnan(lse_l[live:]).all()

    p_cb_e = ctx.compile_ernie55_context_combine_aot(live_rows=False)
    p_cb_l = ctx.compile_ernie55_context_combine_aot(live_rows=True)
    o0_c = (torch.randn((64, 64, 512), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    o1_c = (torch.randn((64, 64, 512), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    l0_c = torch.randn((64, 64), dtype=torch.float32, device=dev, generator=gen) * 2.0
    l1_c = torch.randn((64, 64), dtype=torch.float32, device=dev, generator=gen) * 2.0
    l0_c[2].fill_(float("-inf"))
    l1_c[2].fill_(float("-inf"))
    sink_cb = torch.randn((64,), dtype=torch.float32, device=dev, generator=gen) * 0.3
    for bucket in (4, 16, 64):
        o0_in, o1_in = o0_c[:bucket].clone(), o1_c[:bucket].clone()
        l0_in, l1_in = l0_c[:bucket].clone(), l1_c[:bucket].clone()
        out_l, out_r = torch.empty_like(o0_in), torch.empty_like(o0_in)
        for live in _live_sweep_for(bucket):
            o0_in.copy_(o0_c[:bucket])
            o1_in.copy_(o1_c[:bucket])
            l0_in.copy_(l0_c[:bucket])
            l1_in.copy_(l1_c[:bucket])
            if live < bucket:
                for t in (o0_in, o1_in, l0_in, l1_in):
                    t[live:].fill_(float("nan"))
            out_l.fill_(float("nan"))
            d_live.fill_(live)
            p_cb_l.launch(o0_in, l0_in, o1_in, l1_in, sink_cb, out_l, d_live, scalars=(bucket,))
            torch.cuda.synchronize(dev)
            if live > 0:
                p_cb_e.launch(o0_c[:live].contiguous(), l0_c[:live].contiguous(),
                              o1_c[:live].contiguous(), l1_c[:live].contiguous(), sink_cb, out_r[:live], scalars=(live,))
                torch.cuda.synchronize(dev)
                _assert_bf16_bitwise_eq(out_l[:live], out_r[:live], f"ctx_combine b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(out_l[live:]).all()
    with kernel_resolution_guard("ernie55_context_combine"):
        o0_in, o1_in, l0_in, l1_in = o0_c.clone(), o1_c.clone(), l0_c.clone(), l1_c.clone()
        out_l, out_r = torch.empty_like(o0_in), torch.empty_like(o0_in)
        p_cb_e.launch(o0_c, l0_c, o1_c, l1_c, sink_cb, out_r, scalars=(64,))
        d_live.fill_(64)
        p_cb_l.launch(o0_in, l0_in, o1_in, l1_in, sink_cb, out_l, d_live, scalars=(64,))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            p_cb_l.launch(o0_in, l0_in, o1_in, l1_in, sink_cb, out_l, d_live, scalars=(64,))
        for live in _graph_seq_for(64):
            def _setup():
                o0_in.copy_(o0_c)
                o1_in.copy_(o1_c)
                l0_in.copy_(l0_c)
                l1_in.copy_(l1_c)
                if live < 64:
                    for t in (o0_in, o1_in, l0_in, l1_in):
                        t[live:].fill_(float("nan"))
                out_l.fill_(float("nan"))
                d_live.fill_(live)
            _assert_captured_replay_no_alloc(graph, _setup)
            if live > 0:
                _assert_bf16_bitwise_eq(out_l[:live], out_r[:live])
            if live < 64:
                assert torch.isnan(out_l[live:]).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ernie55_live_rows_big_pid_past_2gib_gpu():
    """64-bit addressing (> 2 GiB pool offsets) for every paged-pool ERNIE *_live kernel."""
    import torch
    from b12x.integration.cuteafd import ernie55_context as ctx
    from b12x.integration.cuteafd.ernie55_compressor import (
        compile_ernie55_compressor_pool_aot,
        compile_ernie55_swa_write_aot,
        main_page_bytes,
    )
    from b12x.integration.cuteafd.ernie55_hca import compile_ernie55_hca_aot
    from b12x.integration.cuteafd.ernie55_mla_dsa import (
        PAGE,
        SELECT_CHUNK,
        TOPK,
        UNION,
        compile_ernie55_index_post_aot,
        compile_ernie55_index_select_aot,
        compile_ernie55_mla_attention_aot,
        compile_ernie55_mla_rank_pack_aot,
        parse_mla_kv_cache,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(35106)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    phase_yarn = _yarn_phase_torch(512, dev)
    phase_plain = _plain_phase_torch(512, dev)
    sm = _sm_count(dev)

    # A. swa_write + compressor_pool + hca with BOTH swa_cache (> 2 GiB) AND compressed_cache (> 2 GiB).
    swa_first = (2**31 // 584) + 16
    swa_live_n = 16
    swa_pool = torch.empty((swa_first + swa_live_n, 584), dtype=torch.uint8, device=dev)
    comp_page_bytes = main_page_bytes(128)  # 1728
    comp_first_page = (2**31 // comp_page_bytes) + 8
    comp_live_pages = 8
    comp_pool = torch.empty((comp_first_page + comp_live_pages, comp_page_bytes), dtype=torch.uint8, device=dev)
    try:
        swa_pool[:4].fill_(0xEE)
        swa_pool[swa_first:].fill_(0xA5)
        comp_pool[:4].fill_(0xEE)
        comp_pool[comp_first_page:].fill_(0xA5)

        bucket, live = 8, 5
        kv_in = (torch.randn((bucket, 512), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
        gate_in = (torch.randn((bucket, 512), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
        norm = (torch.randn((512,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
        ape = torch.randn((128, 512), dtype=torch.float32, device=dev, generator=gen) * 0.2
        pos_in = torch.arange(bucket, dtype=torch.int32, device=dev)
        slots_big = torch.arange(swa_first, swa_first + bucket, dtype=torch.int32, device=dev)
        kv_in[live:].fill_(float("nan"))
        gate_in[live:].fill_(float("nan"))
        pos_in[live:].fill_(-999999)
        slots_big[live:].fill_(999999999)

        # 1) swa_write past 2 GiB
        p_swa_l = compile_ernie55_swa_write_aot(live_rows=True)
        p_swa_e = compile_ernie55_swa_write_aot(live_rows=False)
        d_live.fill_(live)
        p_swa_l.launch(kv_in, norm, phase_yarn, pos_in, slots_big, swa_pool, d_live, scalars=(bucket,))
        torch.cuda.synchronize(dev)
        assert torch.all(swa_pool[:4] == 0xEE), "swa_write 32-bit wraparound into low canary!"
        assert torch.all(swa_pool[swa_first + live :] == 0xA5), "swa_write touched padded slots!"
        small_swa_ref = torch.full((live, 584), 0xA5, dtype=torch.uint8, device=dev)
        p_swa_e.launch(kv_in[:live].contiguous(), norm, phase_yarn, pos_in[:live].contiguous(),
                       torch.arange(live, dtype=torch.int32, device=dev), small_swa_ref, scalars=(live,))
        torch.cuda.synchronize(dev)
        _assert_u8_bitwise_eq(swa_pool[swa_first : swa_first + live], small_swa_ref, "swa_write big-pid mismatch")

        # 2) compressor_pool past 2 GiB
        kv_state = torch.randn((2, 256, 512), dtype=torch.float32, device=dev, generator=gen) * 0.3
        sc_state = torch.randn((2, 256, 512), dtype=torch.float32, device=dev, generator=gen) * 0.3
        meta = torch.zeros((bucket, 5), dtype=torch.int32, device=dev)
        for r in range(live):
            meta[r, 0] = 127
            meta[r, 1] = r % 2
            meta[r, 2] = r
            meta[r, 3] = r + 1
            meta[r, 4] = comp_first_page * 2 + r
        meta[live:, 1] = 99999999
        meta[live:, 4] = 999999999
        p_cp_l = compile_ernie55_compressor_pool_aot(live_rows=True)
        p_cp_e = compile_ernie55_compressor_pool_aot(live_rows=False)
        d_live.fill_(live)
        p_cp_l.launch(kv_in, gate_in, ape, norm, phase_yarn, meta, kv_state, sc_state, comp_pool, d_live, scalars=(bucket,))
        torch.cuda.synchronize(dev)
        assert torch.all(comp_pool[:4] == 0xEE), "compressor_pool 32-bit wraparound!"
        small_comp_ref = torch.full((comp_live_pages, comp_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
        meta_small = meta[:live].clone()
        meta_small[:, 4] = torch.arange(live, dtype=torch.int32, device=dev)
        p_cp_e.launch(kv_in[:live].contiguous(), gate_in[:live].contiguous(), ape, norm, phase_yarn,
                      meta_small, kv_state, sc_state, small_comp_ref, scalars=(live,))
        torch.cuda.synchronize(dev)
        _assert_u8_bitwise_eq(comp_pool[comp_first_page : comp_first_page + comp_live_pages], small_comp_ref,
                              "compressor_pool big-pid mismatch")

        # 3) hca reading BOTH compressed_pool (> 2 GiB) AND swa_pool (> 2 GiB)!
        p_hca_l = compile_ernie55_hca_aot(heads=64, live_rows=True)
        p_hca_e = compile_ernie55_hca_aot(heads=64, live_rows=False)
        q_hca = (torch.randn((bucket, 64, 512), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        q_hca[live:].fill_(float("nan"))
        sink_hca = torch.randn((64,), dtype=torch.float32, device=dev, generator=gen) * 0.2
        pos_hca = torch.tensor([255, 511, 127, 3, 511, -1, -1, -1], dtype=torch.int32, device=dev)
        seq_hca = torch.zeros((bucket,), dtype=torch.int32, device=dev)
        seq_hca[live:].fill_(99999999)
        pt_big = torch.arange(comp_first_page, comp_first_page + 4, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        pt_small = torch.arange(0, 4, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        swa_sl_big = torch.full((bucket, 128), -1, dtype=torch.int32, device=dev)
        swa_sl_small = torch.full((live, 128), -1, dtype=torch.int32, device=dev)
        for r in range(live):
            n_w = min(128, int(pos_hca[r].item()) + 1)
            swa_sl_big[r, :n_w] = swa_first + (torch.arange(n_w, dtype=torch.int32, device=dev) % live)
            swa_sl_small[r, :n_w] = torch.arange(n_w, dtype=torch.int32, device=dev) % live
        swa_sl_big[live:].fill_(999999999)
        out_l = torch.full((bucket, 64, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse_l = torch.full((bucket, 64), float("nan"), dtype=torch.float32, device=dev)
        out_r = torch.empty((live, 64, 512), dtype=torch.bfloat16, device=dev)
        lse_r = torch.empty((live, 64), dtype=torch.float32, device=dev)
        scr_l, scr_r = _alloc_prog_scratch(p_hca_l, bucket, dev), _alloc_prog_scratch(p_hca_e, live, dev)
        d_live.fill_(live)
        p_hca_l.launch(q_hca, pos_hca, seq_hca, pt_big, comp_pool, swa_sl_big, swa_pool, sink_hca,
                       out_l, lse_l, scr_l, d_live, scalars=(bucket, 4, sm))
        p_hca_e.launch(q_hca[:live].contiguous(), pos_hca[:live].contiguous(), seq_hca[:live].contiguous(),
                       pt_small, small_comp_ref, swa_sl_small, small_swa_ref, sink_hca,
                       out_r, lse_r, scr_r, scalars=(live, 4, sm))
        torch.cuda.synchronize(dev)
        _assert_bf16_bitwise_eq(out_l[:live], out_r, "hca big-pid out mismatch")
        _assert_f32_bitwise_eq(lse_l[:live], lse_r, "hca big-pid lse mismatch")
        assert torch.isnan(out_l[live:]).all() and torch.isnan(lse_l[live:]).all()
    finally:
        del swa_pool, comp_pool
        torch.cuda.empty_cache()

    # B. mla_rank_pack + mla_attention + context_partial past 2 GiB (fp8, bf16, i8:bf16, i4:bf16).
    bucket, live = 8, 5
    q_a_in = (torch.randn((bucket, 1024), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    kv_a_in = (torch.randn((bucket, 576), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
    q_a_in[live:].fill_(float("nan"))
    kv_a_in[live:].fill_(float("nan"))
    q_w = (torch.randn((1024,), device=dev, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    kv_w = (torch.randn((512,), device=dev, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    pos_mla = torch.arange(bucket, dtype=torch.int32, device=dev)
    pos_mla[live:].fill_(-999999)
    q_mla = (torch.randn((bucket, 64, 576), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    q_mla[live:].fill_(float("nan"))
    sink_mla = (torch.randn((64,), device=dev, generator=gen) * 0.2).to(torch.bfloat16)

    for kind in ("fp8", "bf16", "i8:bf16", "i4:bf16"):
        layout = parse_mla_kv_cache(kind)
        first_tok = (2**31 // layout.record_bytes) + 64
        n_tail = 16
        if layout.content_fmt == "bf16":
            big_cache = torch.empty((first_tok + n_tail, 576), dtype=torch.bfloat16, device=dev)
            small_cache = torch.empty((n_tail, 576), dtype=torch.bfloat16, device=dev)
        else:
            big_cache = torch.empty((first_tok + n_tail, layout.record_bytes), dtype=torch.uint8, device=dev)
            small_cache = torch.empty((n_tail, layout.record_bytes), dtype=torch.uint8, device=dev)
        try:
            big_cache[:4].view(torch.uint8).fill_(0xEE)
            big_cache[first_tok:].view(torch.uint8).fill_(0xA5)
            small_cache.view(torch.uint8).fill_(0xA5)
            sl_big = torch.arange(first_tok, first_tok + bucket, dtype=torch.int32, device=dev)
            sl_big[live:].fill_(999999999)
            sl_small = torch.arange(0, live, dtype=torch.int32, device=dev)
            qc_l = torch.full((bucket, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
            qc_r = torch.empty((live, 1024), dtype=torch.bfloat16, device=dev)

            p_rp_l = compile_ernie55_mla_rank_pack_aot(kind=kind, live_rows=True)
            p_rp_e = compile_ernie55_mla_rank_pack_aot(kind=kind, live_rows=False)
            d_live.fill_(live)
            p_rp_l.launch(q_a_in, kv_a_in, q_w, kv_w, pos_mla, sl_big, phase_plain, qc_l, big_cache, d_live, scalars=(bucket,))
            p_rp_e.launch(q_a_in[:live].contiguous(), kv_a_in[:live].contiguous(), q_w, kv_w,
                          pos_mla[:live].contiguous(), sl_small, phase_plain, qc_r, small_cache, scalars=(live,))
            torch.cuda.synchronize(dev)
            assert torch.all(big_cache[:4].view(torch.uint8) == 0xEE), f"mla_rank_pack {kind} 32-bit wraparound!"
            assert torch.all(big_cache[first_tok + live :].view(torch.uint8) == 0xA5)
            _assert_bf16_bitwise_eq(qc_l[:live], qc_r)
            assert torch.isnan(qc_l[live:]).all()
            _assert_u8_bitwise_eq(big_cache[first_tok : first_tok + live], small_cache[:live])

            # Read those exact > 2 GiB slots with mla_attention_live and context_partial_live!
            sel_big = torch.full((bucket, UNION), -1, dtype=torch.int32, device=dev)
            sel_small = torch.full((live, UNION), -1, dtype=torch.int32, device=dev)
            lens_b = torch.full((bucket,), live, dtype=torch.int32, device=dev)
            lens_b[live:].fill_(0)
            for r in range(live):
                sel_big[r, :live] = torch.arange(first_tok, first_tok + live, dtype=torch.int32, device=dev)
                sel_small[r, :live] = torch.arange(0, live, dtype=torch.int32, device=dev)
            sel_big[live:].fill_(999999999)

            p_at_l = compile_ernie55_mla_attention_aot(kind=kind, live_rows=True)
            p_at_e = compile_ernie55_mla_attention_aot(kind=kind, live_rows=False)
            lat_l = torch.full((bucket, 64, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            lse_l = torch.full((bucket, 64), float("nan"), dtype=torch.float32, device=dev)
            lat_r = torch.empty((live, 64, 512), dtype=torch.bfloat16, device=dev)
            lse_r = torch.empty((live, 64), dtype=torch.float32, device=dev)
            scr_l, scr_r = _alloc_prog_scratch(p_at_l, bucket, dev), _alloc_prog_scratch(p_at_e, live, dev)
            d_live.fill_(live)
            p_at_l.launch(q_mla, big_cache, sel_big, lens_b, sink_mla, lat_l, lse_l, scr_l, d_live, scalars=(bucket, sm))
            p_at_e.launch(q_mla[:live].contiguous(), small_cache, sel_small, lens_b[:live].contiguous(),
                          sink_mla, lat_r, lse_r, scr_r, scalars=(live, sm))
            torch.cuda.synchronize(dev)
            _assert_bf16_bitwise_eq(lat_l[:live], lat_r, f"mla_attention {kind} big-pid lat")
            _assert_f32_bitwise_eq(lse_l[:live], lse_r, f"mla_attention {kind} big-pid lse")
            assert torch.isnan(lat_l[live:]).all() and torch.isnan(lse_l[live:]).all()

            if kind in ("fp8", "i8:bf16"):
                p_cp_l = ctx.compile_ernie55_context_partial_aot(kind=kind, live_rows=True)
                p_cp_e = ctx.compile_ernie55_context_partial_aot(kind=kind, live_rows=False)
                lat_l.fill_(float("nan"))
                lse_l.fill_(float("nan"))
                scr_l, scr_r = _alloc_prog_scratch(p_cp_l, bucket, dev), _alloc_prog_scratch(p_cp_e, live, dev)
                p_cp_l.launch(q_mla, big_cache, sel_big, lens_b, lat_l, lse_l, scr_l, d_live, scalars=(bucket, sm))
                p_cp_e.launch(q_mla[:live].contiguous(), small_cache, sel_small, lens_b[:live].contiguous(),
                              lat_r, lse_r, scr_r, scalars=(live, sm))
                torch.cuda.synchronize(dev)
                _assert_bf16_bitwise_eq(lat_l[:live], lat_r, f"ctx_partial {kind} big-pid lat")
                _assert_f32_bitwise_eq(lse_l[:live], lse_r, f"ctx_partial {kind} big-pid lse")
                assert torch.isnan(lat_l[live:]).all() and torch.isnan(lse_l[live:]).all()
        finally:
            del big_cache, small_cache
            torch.cuda.empty_cache()

    # C. index_post + index_select + context_scatter + context_score + context_fold past 2 GiB!
    # Page size = 256 tokens * 132 bytes = 33792 bytes -> first_page > 2^31 // 33792 = 63550.
    idx_page_bytes = PAGE * 132
    first_idx_page = (2**31 // idx_page_bytes) + 4  # even page so parity aligns!
    if first_idx_page % 2 != 0:
        first_idx_page += 1
    n_idx_pages = 10  # 2560 tokens (> UNION=2176 so top-k select + fold run!)
    big_idx = torch.empty(((first_idx_page + n_idx_pages) * PAGE, 132), dtype=torch.uint8, device=dev)
    try:
        big_idx[:16].fill_(0xEE)
        start_tok = first_idx_page * PAGE
        tail_tok = n_idx_pages * PAGE
        records_tail = _make_index_records(tail_tok, dev, gen)
        big_idx[start_tok : start_tok + tail_tok] = records_tail

        # 1) index_post writing into slots past 2 GiB
        iq_p = (torch.randn((bucket, 64, 128), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
        ik_p = (torch.randn((bucket, 128), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
        iw_p = (torch.randn((bucket, 64), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
        kw_b = (torch.randn((128,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
        kb_b = (torch.randn((128,), device=dev, generator=gen) * 0.1).to(torch.bfloat16)
        sl_ip_big = torch.arange(start_tok, start_tok + bucket, dtype=torch.int32, device=dev)
        iq_p[live:].fill_(float("nan"))
        ik_p[live:].fill_(float("nan"))
        iw_p[live:].fill_(float("nan"))
        sl_ip_big[live:].fill_(999999999)
        q_ip_l = torch.full((bucket, 64, 128), float("nan"), dtype=torch.bfloat16, device=dev)
        w_ip_l = torch.full((bucket, 64), float("nan"), dtype=torch.float32, device=dev)
        p_ipo_l = compile_ernie55_index_post_aot(live_rows=True)
        p_ipo_e = compile_ernie55_index_post_aot(live_rows=False)
        d_live.fill_(live)
        p_ipo_l.launch(iq_p, ik_p, iw_p, kw_b, kb_b, pos_mla, sl_ip_big, phase_plain, q_ip_l, w_ip_l, big_idx, d_live, scalars=(bucket,))
        small_idx = records_tail.clone()
        q_ip_r = torch.empty((live, 64, 128), dtype=torch.bfloat16, device=dev)
        w_ip_r = torch.empty((live, 64), dtype=torch.float32, device=dev)
        p_ipo_e.launch(iq_p[:live].contiguous(), ik_p[:live].contiguous(), iw_p[:live].contiguous(), kw_b, kb_b,
                       pos_mla[:live].contiguous(), torch.arange(live, dtype=torch.int32, device=dev), phase_plain,
                       q_ip_r, w_ip_r, small_idx, scalars=(live,))
        torch.cuda.synchronize(dev)
        assert torch.all(big_idx[:16] == 0xEE), "index_post 32-bit wraparound!"
        _assert_bf16_bitwise_eq(q_ip_l[:live], q_ip_r)
        _assert_f32_bitwise_eq(w_ip_l[:live], w_ip_r)
        assert torch.isnan(q_ip_l[live:]).all() and torch.isnan(w_ip_l[live:]).all()
        _assert_u8_bitwise_eq(big_idx[start_tok : start_tok + tail_tok], small_idx)

        # 2) index_select reading pages past 2 GiB!
        p_sel_l = compile_ernie55_index_select_aot(max_rows=bucket, max_context=tail_tok, live_rows=True)
        p_sel_e = compile_ernie55_index_select_aot(max_rows=bucket, max_context=tail_tok, live_rows=False)
        pt_big = torch.arange(first_idx_page, first_idx_page + n_idx_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        pt_small = torch.arange(0, n_idx_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        pos_sel = torch.full((bucket,), tail_tok - 1, dtype=torch.int32, device=dev)
        pos_sel[live:].fill_(999999)
        seq_sel = torch.zeros((bucket,), dtype=torch.int32, device=dev)
        seq_sel[live:].fill_(999999)
        q_sel = (torch.randn((bucket, 64, 128), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        w_sel = torch.randn((bucket, 64), dtype=torch.float32, device=dev, generator=gen) * 0.2
        q_sel[live:].fill_(float("nan"))
        w_sel[live:].fill_(float("nan"))

        def _sel_bufs(rn):
            return [
                torch.full((rn, SELECT_CHUNK), -123.0, dtype=torch.float32, device=dev),
                torch.full((rn,), -123, dtype=torch.int32, device=dev),
                torch.full((rn, TOPK), -123.0, dtype=torch.float32, device=dev),
                torch.full((rn, TOPK), -123, dtype=torch.int32, device=dev),
                torch.full((rn, TOPK), -123.0, dtype=torch.float32, device=dev),
                torch.full((rn, TOPK), -123, dtype=torch.int32, device=dev),
                torch.full((rn, UNION), -123, dtype=torch.int32, device=dev),
                torch.full((rn,), -123, dtype=torch.int32, device=dev),
            ]

        bl, br = _sel_bufs(bucket), _sel_bufs(live)
        sel_w = tail_tok - 128
        d_live.fill_(live)
        p_sel_l.launch(q_sel, w_sel, big_idx, pos_sel, seq_sel, pt_big, *bl, d_live, scalars=(bucket, sel_w, n_idx_pages))
        p_sel_e.launch(q_sel[:live].contiguous(), w_sel[:live].contiguous(), small_idx,
                       pos_sel[:live].contiguous(), seq_sel[:live].contiguous(), pt_small, *br, scalars=(live, sel_w, n_idx_pages))
        torch.cuda.synchronize(dev)
        assert torch.equal(bl[-1][:live], br[-1]), "index_select big-pid lengths mismatch"
        assert torch.equal(bl[-2][:live], br[-2] + start_tok), "index_select big-pid selected slot offset mismatch"
        assert torch.all(bl[-2][live:] == -123) and torch.all(bl[-1][live:] == -123)
    finally:
        del big_idx
        torch.cuda.empty_cache()

    # 3) context_scatter + context_score + context_fold with bank0/bank1 past 2 GiB!
    # Bank local page = page // 2 -> make local_page * PAGE * 132 > 2 GiB!
    first_local_page = (2**31 // idx_page_bytes) + 4
    first_global_page = first_local_page * 2
    n_ctx_pages = 10  # 5 local pages per bank (2560 total tokens > UNION)
    bank_pages = first_local_page + (n_ctx_pages // 2)
    bank_idx0 = torch.empty((bank_pages * PAGE, 132), dtype=torch.uint8, device=dev)
    bank_idx1 = torch.empty((bank_pages * PAGE, 132), dtype=torch.uint8, device=dev)
    mla_rb = 656
    first_mla_local_page = (2**31 // (PAGE * mla_rb)) + 4
    bank_mla0 = torch.empty(((first_mla_local_page + 2) * PAGE, mla_rb), dtype=torch.uint8, device=dev)
    bank_mla1 = torch.empty(((first_mla_local_page + 2) * PAGE, mla_rb), dtype=torch.uint8, device=dev)
    try:
        bank_idx0[:16].fill_(0xEE)
        bank_idx1[:16].fill_(0xEE)
        bank_mla0[:16].fill_(0xEE)
        bank_mla1[:16].fill_(0xEE)
        tail_start = first_local_page * PAGE
        tail_per_bank = (n_ctx_pages // 2) * PAGE
        r0 = _make_index_records(tail_per_bank, dev, gen)
        r1 = _make_index_records(tail_per_bank, dev, gen)
        bank_idx0[tail_start : tail_start + tail_per_bank] = r0
        bank_idx1[tail_start : tail_start + tail_per_bank] = r1

        # context_scatter writing past 2 GiB in bank_mla0/1 and bank_idx0/1!
        sc_first_global = first_mla_local_page * 2
        sl_sc_big = torch.tensor(
            [sc_first_global * PAGE, (sc_first_global + 1) * PAGE, sc_first_global * PAGE + 1,
             (sc_first_global + 1) * PAGE + 1, sc_first_global * PAGE + 2, 999999999, 999999999, 999999999],
            dtype=torch.int32, device=dev,
        )
        pm_in = torch.randint(0, 255, (bucket, mla_rb), dtype=torch.uint8, device=dev, generator=gen)
        pi_in = torch.randint(0, 255, (bucket, 132), dtype=torch.uint8, device=dev, generator=gen)
        # Note: idx banks have >= bank_pages * PAGE > first_mla_local_page * PAGE? Wait:
        # idx_page_bytes = 33792 < mla_page_bytes = 167936, so first_local_page (63554) > first_mla_local_page (12792)!
        # Both bank_idx0/1 and bank_mla0/1 easily accommodate sc_first_global // 2 = first_mla_local_page (12792)!
        d_live.fill_(live)
        ctx.compile_ernie55_context_scatter_aot(live_rows=True).launch(
            pm_in, pi_in, sl_sc_big, bank_mla0, bank_mla1, bank_idx0, bank_idx1, d_live, scalars=(bucket, mla_rb)
        )
        torch.cuda.synchronize(dev)
        assert torch.all(bank_mla0[:16] == 0xEE) and torch.all(bank_mla1[:16] == 0xEE)
        assert torch.all(bank_idx0[:16] == 0xEE) and torch.all(bank_idx1[:16] == 0xEE)
        _assert_u8_bitwise_eq(bank_mla0[first_mla_local_page * PAGE], pm_in[0])
        _assert_u8_bitwise_eq(bank_mla1[first_mla_local_page * PAGE], pm_in[1])
        _assert_u8_bitwise_eq(bank_idx0[first_mla_local_page * PAGE], pi_in[0])
        _assert_u8_bitwise_eq(bank_idx1[first_mla_local_page * PAGE], pi_in[1])

        # context_score + context_fold reading bank_idx0/bank_idx1 past 2 GiB!
        p_sc_l = ctx.compile_ernie55_context_score_aot(live_rows=True)
        p_sc_e = ctx.compile_ernie55_context_score_aot(live_rows=False)
        p_fl_l = ctx.compile_ernie55_context_fold_aot(live_rows=True)
        p_fl_e = ctx.compile_ernie55_context_fold_aot(live_rows=False)
        pt_big = torch.arange(first_global_page, first_global_page + n_ctx_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        pt_small = torch.arange(0, n_ctx_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        tot_tok = n_ctx_pages * PAGE
        w_ctx = tot_tok - 128
        pos_c2 = torch.full((bucket,), tot_tok - 1, dtype=torch.int32, device=dev)
        pos_c2[live:].fill_(999999)
        seq_c2 = torch.zeros((bucket,), dtype=torch.int32, device=dev)
        seq_c2[live:].fill_(999999)
        q_c2 = (torch.randn((bucket, 64, 128), device=dev, generator=gen) * 0.25).to(torch.bfloat16)
        wt_c2 = torch.randn((bucket, 64), dtype=torch.float32, device=dev, generator=gen) * 0.2
        q_c2[live:].fill_(float("nan"))
        wt_c2[live:].fill_(float("nan"))

        def _cf_bufs(rn):
            return (
                torch.full((rn, SELECT_CHUNK), -123.0, dtype=torch.float32, device=dev),
                torch.full((rn, 128), -123.0, dtype=torch.float32, device=dev),
                torch.full((rn,), -123, dtype=torch.int32, device=dev),
                torch.full((rn, TOPK), -123.0, dtype=torch.float32, device=dev),
                torch.full((rn, TOPK), -123, dtype=torch.int32, device=dev),
                torch.full((rn, TOPK), -123.0, dtype=torch.float32, device=dev),
                torch.full((rn, TOPK), -123, dtype=torch.int32, device=dev),
                torch.full((rn, UNION), -123, dtype=torch.int32, device=dev),
                torch.full((rn,), -123, dtype=torch.int32, device=dev),
            )

        bl, br = _cf_bufs(bucket), _cf_bufs(live)
        d_live.fill_(live)
        for rk, bk in ((1, bank_idx1), (0, bank_idx0)):
            p_sc_l.launch(q_c2, wt_c2, bk, pos_c2, seq_c2, pt_big, bl[0], bl[1], bl[5], bl[6], bl[7], bl[2],
                          d_live, scalars=(bucket, w_ctx, n_ctx_pages, 0, rk))
        p_fl_l.launch(q_c2, wt_c2, bank_idx0, bank_idx1, pos_c2, seq_c2, pt_big, bl[0], bl[1], bl[2],
                      bl[3], bl[4], bl[5], bl[6], bl[7], bl[8], d_live, scalars=(bucket, w_ctx, n_ctx_pages, 0))
        for rk, bk in ((1, r1), (0, r0)):
            p_sc_e.launch(q_c2[:live].contiguous(), wt_c2[:live].contiguous(), bk, pos_c2[:live].contiguous(),
                          seq_c2[:live].contiguous(), pt_small, br[0], br[1], br[5], br[6], br[7], br[2],
                          scalars=(live, w_ctx, n_ctx_pages, 0, rk))
        p_fl_e.launch(q_c2[:live].contiguous(), wt_c2[:live].contiguous(), r0, r1, pos_c2[:live].contiguous(),
                      seq_c2[:live].contiguous(), pt_small, br[0], br[1], br[2],
                      br[3], br[4], br[5], br[6], br[7], br[8], scalars=(live, w_ctx, n_ctx_pages, 0))
        torch.cuda.synchronize(dev)
        assert torch.equal(bl[8][:live], br[8]), "context_fold big-pid lengths mismatch"
        assert torch.equal(bl[7][:live], br[7] + first_global_page * PAGE), "context_fold big-pid selected mismatch"
        assert torch.all(bl[7][live:] == -123) and torch.all(bl[8][live:] == -123)
    finally:
        del bank_idx0, bank_idx1, bank_mla0, bank_mla1
        torch.cuda.empty_cache()
