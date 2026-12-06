"""CPU offline AOT + SM12x GPU verification for #371 MiniMax M3 *d_live_rows decode kernels.

Covers all 10 MiniMax M3 & dense MXFP8 AOT compilers:
- ``b12x.integration.cuteafd.minimax`` (3 compilers: norm, router_scores, kv_pack[fp8/bf16/i8/i8:i4/i4])
- ``b12x.integration.cuteafd.minimax_router`` (backing router_scores across all 3 tile shapes)
- ``b12x.integration.cuteafd.minimax_producer`` (3 compilers: norm_rope, index_producer, oai_split)
- ``b12x.integration.cuteafd.minimax_indexer`` (1 compiler: decode live + prefill fail-closed)
- ``b12x.integration.cuteafd.minimax_attention`` (1 compiler: decode live[fp8/bf16/i8/i8:i4/i4] + extend fail-closed)
- ``b12x.integration.cuteafd.dense_mxfp8`` + ``b12x.gemm.dense_mxfp8`` (2 compilers: quant + dense_mxfp8[auto/True/False, mxfp8/trellis])
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from ..conftest import require_b12x

torch = pytest.importorskip("torch")
cutlass = pytest.importorskip("cutlass")
import cuda.bindings.driver as cuda_drv
import cutlass.cute as cute
from cutlass import Int32

ROOT = Path(__file__).resolve().parents[2]
BASELINE_COMMIT = "040305836dc105c22fb69b4b91861d2bd4b42bc8"


def _run_cpu_py(
    code: str,
    tmp_path: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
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
from b12x.integration.cuteafd.dense_mxfp8 import (
    compile_dense_mxfp8_aot,
    compile_dense_mxfp8_quant_aot,
)
from b12x.integration.cuteafd.minimax import (
    compile_minimax_kv_pack_aot,
    compile_minimax_norm_aot,
    compile_minimax_router_scores_aot,
)
from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot
from b12x.integration.cuteafd.minimax_indexer import compile_minimax_index_aot
from b12x.integration.cuteafd.minimax_producer import (
    compile_minimax_index_producer_aot,
    compile_minimax_norm_rope_aot,
    compile_minimax_oai_split_aot,
)

KV_FORMATS = ("fp8", "bf16", "i8", "i8:i4", "i4")


def build_cases(include_live: bool):
    def kw(live):
        return {"live_rows": live} if include_live else {}

    cases = [
        # minimax.py (norm + router_scores)
        ("minimax_norm", lambda live: compile_minimax_norm_aot(**kw(live))),
        ("minimax_router_scores", lambda live: compile_minimax_router_scores_aot(**kw(live))),

        # minimax_producer.py (norm_rope, index_producer, oai_split)
        ("minimax_norm_rope_h64", lambda live: compile_minimax_norm_rope_aot(heads=64, **kw(live))),
        ("minimax_norm_rope_h32", lambda live: compile_minimax_norm_rope_aot(heads=32, **kw(live))),
        ("minimax_norm_rope_h4", lambda live: compile_minimax_norm_rope_aot(heads=4, **kw(live))),
        ("minimax_norm_rope_h2", lambda live: compile_minimax_norm_rope_aot(heads=2, **kw(live))),
        ("minimax_index_producer_h4", lambda live: compile_minimax_index_producer_aot(heads=4, **kw(live))),
        ("minimax_index_producer_h2", lambda live: compile_minimax_index_producer_aot(heads=2, **kw(live))),
        ("minimax_oai_split_i1536", lambda live: compile_minimax_oai_split_aot(width=1536, **kw(live))),
        ("minimax_oai_split_i3072", lambda live: compile_minimax_oai_split_aot(width=3072, **kw(live))),
        ("minimax_oai_split_i6144", lambda live: compile_minimax_oai_split_aot(width=6144, **kw(live))),
        ("minimax_oai_split_i12288", lambda live: compile_minimax_oai_split_aot(width=12288, **kw(live))),

        # minimax_indexer.py (decode: h4, h2, m128, reference)
        ("minimax_index_decode_h4_m64", lambda live: compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="decode", heads=4, **kw(live))),
        ("minimax_index_decode_h2_m64", lambda live: compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="decode", heads=2, **kw(live))),
        ("minimax_index_decode_h4_m128", lambda live: compile_minimax_index_aot(max_rows=128, max_pages=1024, mode="decode", heads=4, **kw(live))),
        ("minimax_index_decode_h4_ref", lambda live: compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="decode", reference=True, heads=4, **kw(live))),

        # dense_mxfp8.py (quant: MiniMax bf16 + EXLR8 f16)
        ("dense_mxfp8_quant_k6144_bf16", lambda live: compile_dense_mxfp8_quant_aot(input_features=6144, input_dtype="bf16", rotation_count=1, **kw(live))),
        ("dense_mxfp8_quant_k3072_bf16", lambda live: compile_dense_mxfp8_quant_aot(input_features=3072, input_dtype="bf16", rotation_count=1, **kw(live))),
        ("dense_mxfp8_quant_k8192_bf16", lambda live: compile_dense_mxfp8_quant_aot(input_features=8192, input_dtype="bf16", rotation_count=1, **kw(live))),
        ("dense_mxfp8_quant_k12288_bf16", lambda live: compile_dense_mxfp8_quant_aot(input_features=12288, input_dtype="bf16", rotation_count=1, **kw(live))),
        ("dense_mxfp8_quant_k6144_f16", lambda live: compile_dense_mxfp8_quant_aot(input_features=6144, input_dtype="f16", rotation_count=4, **kw(live))),

        # dense_mxfp8.py (GEMM: auto/True/False across MiniMax shapes + trellis)
        ("dense_mxfp8_k6144_n8192_auto", lambda live: compile_dense_mxfp8_aot(input_features=6144, output_features=8192, encoding="mxfp8", sharded_side=1, input_dtype="bf16", rotation_count=1, decode="auto", **kw(live))),
        ("dense_mxfp8_k6144_n512_auto", lambda live: compile_dense_mxfp8_aot(input_features=6144, output_features=512, encoding="mxfp8", sharded_side=1, input_dtype="bf16", rotation_count=1, decode="auto", **kw(live))),
        ("dense_mxfp8_k6144_n128_auto", lambda live: compile_dense_mxfp8_aot(input_features=6144, output_features=128, encoding="mxfp8", sharded_side=1, input_dtype="bf16", rotation_count=1, decode="auto", **kw(live))),
        ("dense_mxfp8_k3072_n6144_s2_decode", lambda live: compile_dense_mxfp8_aot(input_features=3072, output_features=6144, encoding="mxfp8", sharded_side=2, input_dtype="bf16", rotation_count=1, decode=True, **kw(live))),
        ("dense_mxfp8_k3072_n6144_s2_prefill", lambda live: compile_dense_mxfp8_aot(input_features=3072, output_features=6144, encoding="mxfp8", sharded_side=2, input_dtype="bf16", rotation_count=1, decode=False, **kw(live))),
        ("dense_mxfp8_trellis_k6144_n12288", lambda live: compile_dense_mxfp8_aot(input_features=6144, output_features=12288, encoding="trellis", sharded_side=1, input_dtype="f16", rotation_count=4, decode=False, **kw(live))),
    ]

    # minimax.py kv_pack: all 2 head configs x 5 KV formats = 10 variants
    for heads in (4, 2):
        for fmt in KV_FORMATS:
            tag = fmt.replace(":", "_")
            cases.append((
                f"minimax_kv_pack_h{heads}_{tag}",
                lambda live, h=heads, f=fmt: compile_minimax_kv_pack_aot(heads=h, kv_format=f, **kw(live)),
            ))

    # minimax_attention.py decode: all 2 head configs x 5 KV formats = 10 variants + m128 representative
    for qh, kvh in ((64, 4), (32, 2)):
        for fmt in KV_FORMATS:
            tag = fmt.replace(":", "_")
            cases.append((
                f"minimax_attention_decode_h{qh}_{tag}",
                lambda live, q=qh, k=kvh, f=fmt: compile_minimax_attention_aot(
                    max_rows=64, max_batch=64, mode="decode", query_heads=q, kv_heads=k, kv_format=f, **kw(live)
                ),
            ))
    cases.append((
        "minimax_attention_decode_h64_fp8_m128",
        lambda live: compile_minimax_attention_aot(
            max_rows=128, max_batch=128, mode="decode", query_heads=64, kv_heads=4, kv_format="fp8", **kw(live)
        ),
    ))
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
def test_minimax_live_rows_aot_export_abi_zero_spill_and_warm_cache(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export for all 10 MiniMax M3 + MXFP8 compilers: ABI, STACK=0/LOCAL=0, fail-closed, cold+warm cache."""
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
        total_live_fns += len(live_res)
        base_max_stack = max(r[2] for r in base_res)
        base_max_local = max(r[4] for r in base_res)
        for tag, res in (("base", base_res), ("live", live_res)):
            for fn, reg, stack, shared, local in res:
                assert local <= base_max_local, (
                    f"{{arch}} {{label}} {{tag}} {{fn}}: LOCAL regression {{local}} > base {{base_max_local}}"
                )
                assert stack <= base_max_stack, (
                    f"{{arch}} {{label}} {{tag}} {{fn}}: STACK regression {{stack}} > base {{base_max_stack}}"
                )
                if base_max_local == 0:
                    assert local == 0, (
                        f"{{arch}} {{label}} {{tag}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                    )
                if base_max_stack == 0:
                    assert stack == 0, (
                        f"{{arch}} {{label}} {{tag}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                    )

        b_max_reg = max(r[1] for r in base_res)
        l_max_reg = max(r[1] for r in live_res)
        l_max_stack = max(r[2] for r in live_res)
        l_max_local = max(r[4] for r in live_res)
        print(
            f"AUDIT {{arch}} {{label}}: kernels={{len(base_res)}}->{{len(live_res)}} "
            f"reg={{b_max_reg}}->{{l_max_reg}} STACK={{base_max_stack}}->{{l_max_stack}} "
            f"LOCAL={{base_max_local}}->{{l_max_local}}"
        )

if {check_fail_closed!r}:
    # Prefill/extend-only modes must fail closed when live_rows=True.
    for desc, fn in (
        ("minimax_index prefill h4", lambda: compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="prefill", heads=4, live_rows=True)),
        ("minimax_index prefill h2", lambda: compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="prefill", heads=2, live_rows=True)),
        ("minimax_attention extend h64 fp8", lambda: compile_minimax_attention_aot(max_rows=64, max_batch=64, mode="extend", query_heads=64, kv_heads=4, kv_format="fp8", live_rows=True)),
        ("minimax_attention extend h32 bf16", lambda: compile_minimax_attention_aot(max_rows=64, max_batch=64, mode="extend", query_heads=32, kv_heads=2, kv_format="bf16", live_rows=True)),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{desc}} with live_rows=True did not fail closed")

    # Non-bool live_rows must fail closed across all 10 compilers.
    for bad in (1, 0, "true", None):
        for desc, fn in (
            ("minimax_norm", lambda b=bad: compile_minimax_norm_aot(live_rows=b)),
            ("minimax_router_scores", lambda b=bad: compile_minimax_router_scores_aot(live_rows=b)),
            ("minimax_kv_pack", lambda b=bad: compile_minimax_kv_pack_aot(heads=4, kv_format="fp8", live_rows=b)),
            ("minimax_norm_rope", lambda b=bad: compile_minimax_norm_rope_aot(heads=64, live_rows=b)),
            ("minimax_index_producer", lambda b=bad: compile_minimax_index_producer_aot(heads=4, live_rows=b)),
            ("minimax_oai_split", lambda b=bad: compile_minimax_oai_split_aot(width=3072, live_rows=b)),
            ("minimax_index", lambda b=bad: compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="decode", live_rows=b)),
            ("minimax_attention", lambda b=bad: compile_minimax_attention_aot(max_rows=64, max_batch=64, mode="decode", live_rows=b)),
            ("dense_mxfp8_quant", lambda b=bad: compile_dense_mxfp8_quant_aot(input_features=6144, input_dtype="bf16", rotation_count=1, live_rows=b)),
            ("dense_mxfp8", lambda b=bad: compile_dense_mxfp8_aot(input_features=6144, output_features=512, encoding="mxfp8", input_dtype="bf16", rotation_count=1, decode="auto", live_rows=b)),
        ):
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError(f"{{desc}} accepted non-bool live_rows={{bad!r}}")

assert not torch.cuda.is_initialized()
print(f"SUMMARY {{arch}}: cases={{len(cases)}} live_gpu_fns={{total_live_fns}}")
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
    """Verify live_rows=False produces byte-identical .h and embedded .cubin vs baseline 040305836dc1."""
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
    # Also verify prefill/extend non-live modes stay byte-identical.
    for sym, prog in (
        ("minimax_index_prefill_h4_nonlive", compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="prefill", heads=4)),
        ("minimax_index_prefill_h2_nonlive", compile_minimax_index_aot(max_rows=64, max_pages=1024, mode="prefill", heads=2)),
        ("minimax_attention_extend_h64_fp8_nonlive", compile_minimax_attention_aot(max_rows=64, max_batch=16, mode="extend", query_heads=64, kv_heads=4, kv_format="fp8")),
        ("minimax_attention_extend_h32_i8_nonlive", compile_minimax_attention_aot(max_rows=64, max_batch=16, mode="extend", query_heads=32, kv_heads=2, kv_format="i8")),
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

    base_res = _run_cpu_py(
        export_code(base_out),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(base_repo),
            "B12X_AOT_CACHE_DIR": str(tmp_path / f"base_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"base_cute_{arch}"),
        },
    )
    assert base_res.returncode == 0, f"BASELINE failed:\nstdout:\n{base_res.stdout}\nstderr:\n{base_res.stderr}"

    head_res = _run_cpu_py(
        export_code(head_out),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(ROOT),
            "B12X_AOT_CACHE_DIR": str(tmp_path / f"head_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"head_cute_{arch}"),
        },
    )
    assert head_res.returncode == 0, f"HEAD failed:\nstdout:\n{head_res.stdout}\nstderr:\n{head_res.stderr}"

    base_headers = sorted(p.name for p in base_out.glob("*.h"))
    head_headers = sorted(p.name for p in head_out.glob("*.h"))
    assert base_headers == head_headers and len(base_headers) >= 50
    for name in base_headers:
        assert (head_out / name).read_bytes() == (base_out / name).read_bytes(), f"{arch} header drift: {name}"

    base_cubins = sorted(p.name for p in base_out.glob("*.cubin"))
    head_cubins = sorted(p.name for p in head_out.glob("*.cubin"))
    assert base_cubins == head_cubins and len(base_cubins) >= 50
    for name in base_cubins:
        assert (head_out / name).read_bytes() == (base_out / name).read_bytes(), f"{arch} cubin drift: {name}"
    print(f"BYTE_EXACT {arch}: headers={len(base_headers)} cubins={len(base_cubins)}")


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_minimax_index_live_clear_grid_bounds_cpu(tmp_path: Path, arch: str):
    """Regression for Review #921 R1 #2: clear_pages_live uses flat 1D grid.x so all _layout capacities fit CUDA grid limits."""
    code = (
        "import subprocess\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from b12x._lib.aot_target import describe_target\n"
        "from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header\n"
        "from b12x.integration.cuteafd.minimax_indexer import _layout, compile_minimax_index_aot\n"
        + _CUBIN_HELPERS_SNIPPET
        + f"""
arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()
out_dir = Path({str(tmp_path / f"idx_grid_{arch}")!r})
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

# Every capacity below is accepted by _layout():
# - (1, 8_388_481, 2): exact Review #921 repro where old grid.z = 65_536 exceeded CUDA's 65_535 limit
# - (2, 8_388_481, 2): multi-row bucket with >65_535 page tiles
# - (1, 2_147_483_646, 2): absolute _layout() max_pages ceiling (heads * max_rows * blocks == 2^31 - 1)
# - (70_000, 1, 2): max_rows > 65_535 so grid.y/z cannot hold rows either
capacities = [
    ("r1_p8388481_h2", 1, 8_388_481, 2),
    ("r2_p8388481_h2", 2, 8_388_481, 2),
    ("r1_pmax_h2", 1, 2_147_483_646, 2),
    ("r70000_p1_h2", 70_000, 1, 2),
]
with exportable_compilation():
    for tag, max_rows, max_pages, heads in capacities:
        _layout(max_rows, max_pages, "decode", heads)
        clear_blocks = (max_rows * heads * max_pages + 127) // 128
        assert 1 <= clear_blocks <= (2**31 - 1), (tag, clear_blocks)
        prog = compile_minimax_index_aot(
            max_rows=max_rows, max_pages=max_pages, mode="decode", heads=heads, live_rows=True
        )
        sym = f"idx_{{tag}}_live"
        prog.export_to_c(str(out_dir), sym, sym)
        validate_exported_header(prog, out_dir / f"{{sym}}.h", sym)
        res, cubins = audit_object_res_usage(out_dir / f"{{sym}}.o", cubin_dir)
        for fn, reg, stack, shared, local in res:
            assert local == 0, f"{{arch}} {{tag}} {{fn}}: LOCAL={{local}}"
            assert stack == 0, f"{{arch}} {{tag}} {{fn}}: STACK={{stack}}"
        # Confirm clear_pages_live uses only CTAID.X (never CTAID.Y or CTAID.Z).
        found_clear = False
        for idx, cubin in enumerate(cubins):
            cubin_path = cubin_dir / f"{{sym}}_{{idx}}_sass.cubin"
            cubin_path.write_bytes(cubin)
            sass = subprocess.check_output(["cuobjdump", "-sass", str(cubin_path)], text=True)
            cur_fn = None
            cur_lines = []
            for line in sass.splitlines():
                if "Function :" in line:
                    if cur_fn and "clear_pages_live" in cur_fn:
                        body = "\\n".join(cur_lines)
                        assert "SR_CTAID.Y" not in body and "SR_CTAID.Z" not in body, (tag, cur_fn)
                        found_clear = True
                    cur_fn = line.split("Function :", 1)[1].strip()
                    cur_lines = []
                else:
                    cur_lines.append(line)
            if cur_fn and "clear_pages_live" in cur_fn:
                body = "\\n".join(cur_lines)
                assert "SR_CTAID.Y" not in body and "SR_CTAID.Z" not in body, (tag, cur_fn)
                found_clear = True
        assert found_clear, f"{{arch}} {{tag}}: clear_pages_live kernel not found in cubin"
        print(f"GRID_OK {{arch}} {{tag}}: clear_blocks={{clear_blocks}} kernels={{len(res)}}")
assert not torch.cuda.is_initialized()
print("OK")
"""
    )
    res = _run_cpu_py(
        code,
        tmp_path,
        extra_env={
            "B12X_AOT_CACHE_DIR": str(tmp_path / f"idx_grid_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"idx_grid_cute_{arch}"),
        },
    )
    assert res.returncode == 0, f"FAILED:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_dense_mxfp8_auto_live_active_row_routing_aot_cpu(tmp_path: Path, arch: str):
    """Regression for Review #921 R1 #1: live decode='auto' preserves SM120 split_decode+prefill routing without duplicate kernels."""
    code = (
        "from pathlib import Path\n"
        "import torch\n"
        "from b12x._lib.aot_target import describe_target\n"
        "from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header\n"
        "from b12x.integration.cuteafd.dense_mxfp8 import NATIVE_DECODE_ROWS, compile_dense_mxfp8_aot\n"
        + _CUBIN_HELPERS_SNIPPET
        + f"""
arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()
out_dir = Path({str(tmp_path / f"mxfp8_auto_{arch}")!r})
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

shapes = [
    ("k6144_n8192_s1", 6144, 8192, 1),
    ("k6144_n512_s1", 6144, 512, 1),
    ("k3072_n6144_s2", 3072, 6144, 2),
    ("k128_n32_unmeasured", 128, 32, 1),
]
with exportable_compilation():
    for tag, k, n, side in shapes:
        cutoff = NATIVE_DECODE_ROWS.get((k, n), 0) if arch == "sm120" else 0
        prog_base = compile_dense_mxfp8_aot(
            input_features=k, output_features=n, encoding="mxfp8",
            sharded_side=side, input_dtype="bf16", rotation_count=1,
            decode="auto", live_rows=False,
        )
        prog_live = compile_dense_mxfp8_aot(
            input_features=k, output_features=n, encoding="mxfp8",
            sharded_side=side, input_dtype="bf16", rotation_count=1,
            decode="auto", live_rows=True,
        )
        sym_b = f"auto_{{tag}}_base"
        sym_l = f"auto_{{tag}}_live"
        prog_base.export_to_c(str(out_dir), sym_b, sym_b)
        prog_live.export_to_c(str(out_dir), sym_l, sym_l)
        validate_exported_header(prog_base, out_dir / f"{{sym_b}}.h", sym_b)
        validate_exported_header(prog_live, out_dir / f"{{sym_l}}.h", sym_l)
        base_res, _ = audit_object_res_usage(out_dir / f"{{sym_b}}.o", cubin_dir)
        live_res, _ = audit_object_res_usage(out_dir / f"{{sym_l}}.o", cubin_dir)
        fn_names = [r[0] for r in live_res]
        if cutoff > 0:
            # SM120 measured shape: exactly 2 live kernels (split_decode + prefill), zero duplicates.
            assert len(live_res) == 2, (arch, tag, fn_names)
            assert any("split_decode" in name for name in fn_names), (arch, tag, fn_names)
            assert any("prefill" in name for name in fn_names), (arch, tag, fn_names)
        else:
            # SM121 or unmeasured shape: decode_rows == 0 folds to prefill-only (1 kernel).
            assert len(live_res) == 1, (arch, tag, fn_names)
            assert any("prefill" in name for name in fn_names), (arch, tag, fn_names)
        base_by_kind = {{}}
        for fn, reg, stack, shared, local in base_res:
            kind = "split_decode" if "split_decode" in fn else "prefill"
            base_by_kind[kind] = (reg, stack, shared, local)
        for fn, reg, stack, shared, local in live_res:
            kind = "split_decode" if "split_decode" in fn else "prefill"
            b_reg, b_stack, b_shared, b_local = base_by_kind[kind]
            assert local == 0, f"{{arch}} {{tag}} {{fn}}: LOCAL={{local}}"
            assert stack <= b_stack, f"{{arch}} {{tag}} {{fn}}: STACK regression {{stack}} > base {{b_stack}}"
        print(
            f"AUTO_ROUTING {{arch}} {{tag}}: cutoff={{cutoff}} kernels={{len(base_res)}}->{{len(live_res)}} "
            f"res={{[(('split_decode' if 'split_decode' in r[0] else 'prefill'), r[1], r[2], r[4]) for r in live_res]}}"
        )
assert not torch.cuda.is_initialized()
print("OK")
"""
    )
    res = _run_cpu_py(
        code,
        tmp_path,
        extra_env={
            "B12X_AOT_CACHE_DIR": str(tmp_path / f"mxfp8_auto_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"mxfp8_auto_cute_{arch}"),
        },
    )
    assert res.returncode == 0, f"FAILED:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def _null_i32_ptr(device):
    return torch.empty(0, dtype=torch.int32, device=device)


def _live_scalar(value: int, device) -> torch.Tensor:
    return torch.tensor([int(value)], dtype=torch.int32, device=device)


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype == torch.bfloat16:
        return torch.equal(a.view(torch.uint16), b.view(torch.uint16))
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    if a.dtype == torch.float8_e4m3fn:
        return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    return torch.equal(a, b)


def _cos_sin_table(device, positions: int = 257) -> torch.Tensor:
    frequency = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, device=device).float() / 64))
    phase = torch.arange(positions, device=device).float()[:, None] * frequency
    return torch.cat((phase.cos(), phase.sin()), -1).contiguous()


# ---------------------------------------------------------------------------
# GPU Test 1: minimax_norm, minimax_router_scores, minimax_oai_split
# ---------------------------------------------------------------------------

def test_minimax_norm_router_oai_live_rows_gpu():
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax import (
        compile_minimax_norm_aot,
        compile_minimax_router_scores_aot,
    )
    from b12x.integration.cuteafd.minimax_producer import compile_minimax_oai_split_aot

    gen = torch.Generator(device=device).manual_seed(37101)
    max_bucket = 128

    # 1a. minimax_norm (FP32 residual -> BF16 Gemma RMSNorm)
    norm_base = compile_minimax_norm_aot(live_rows=False)
    norm_live = compile_minimax_norm_aot(live_rows=True)
    x_clean = torch.randn((max_bucket, 6144), generator=gen, device=device, dtype=torch.float32)
    x_clean[0].zero_()
    weight = (torch.randn(6144, generator=gen, device=device) * 0.1).bfloat16()
    unused = torch.empty(1, device=device, dtype=torch.bfloat16)
    positions = torch.zeros(max_bucket, device=device, dtype=torch.int64)
    out_ref = torch.empty((max_bucket, 6144), device=device, dtype=torch.bfloat16)
    out_live = torch.empty((max_bucket, 6144), device=device, dtype=torch.bfloat16)
    d_live = _live_scalar(1, device)
    x_work = x_clean.clone()

    # Warmup before guard
    norm_base.launch(x_clean, weight, unused, unused, unused, positions, out_ref, scalars=(max_bucket,))
    norm_live.launch(x_work, weight, unused, unused, unused, positions, out_live, d_live, scalars=(max_bucket,))
    torch.cuda.synchronize()

    with kernel_resolution_guard("minimax_norm_live"):
        for bucket in (1, 4, 16, 64, 96, 128):
            test_lives = [0, 1, min(3, bucket), min(7, bucket), min(16, bucket), min(64, bucket), bucket, -5, bucket + 17]
            for raw_live in dict.fromkeys(test_lives):
                clamped = max(0, min(raw_live, bucket))
                x_work.copy_(x_clean)
                if clamped < bucket:
                    x_work[clamped:bucket].fill_(float("nan"))
                out_live.fill_(float("nan"))
                d_live.fill_(raw_live)
                norm_live.launch(x_work, weight, unused, unused, unused, positions, out_live, d_live, scalars=(bucket,))
                if clamped > 0:
                    out_ref.fill_(float("nan"))
                    norm_base.launch(x_clean, weight, unused, unused, unused, positions, out_ref, scalars=(clamped,))
                    torch.cuda.synchronize()
                    assert _bit_equal(out_live[:clamped], out_ref[:clamped]), (bucket, raw_live)
                else:
                    torch.cuda.synchronize()
                assert torch.isnan(out_live[clamped:]).all(), (bucket, raw_live)

        # NULL live_rows_ptr falls back to bucket capacity
        x_work.copy_(x_clean)
        out_live.fill_(float("nan"))
        out_ref.fill_(float("nan"))
        norm_live.launch(x_work, weight, unused, unused, unused, positions, out_live, _null_i32_ptr(device), scalars=(19,))
        norm_base.launch(x_clean, weight, unused, unused, unused, positions, out_ref, scalars=(19,))
        torch.cuda.synchronize()
        assert _bit_equal(out_live[:19], out_ref[:19])
        assert torch.isnan(out_live[19:]).all()

        # Frozen CUDA graph capture & replay at bucket=128
        graph = torch.cuda.CUDAGraph()
        d_live.fill_(16)
        x_work.copy_(x_clean)
        with torch.cuda.graph(graph):
            norm_live.launch(x_work, weight, unused, unused, unused, positions, out_live, d_live, scalars=(128,))
        alloc_before = torch.cuda.memory_allocated()
        for raw_live in (0, 1, 7, 16, 33, 64, 96, 128, -3, 200):
            clamped = max(0, min(raw_live, 128))
            x_work.copy_(x_clean)
            if clamped < 128:
                x_work[clamped:].fill_(float("nan"))
            out_live.fill_(float("nan"))
            d_live.fill_(raw_live)
            graph.replay()
            if clamped > 0:
                norm_base.launch(x_clean, weight, unused, unused, unused, positions, out_ref, scalars=(clamped,))
                torch.cuda.synchronize()
                assert _bit_equal(out_live[:clamped], out_ref[:clamped]), raw_live
            else:
                torch.cuda.synchronize()
            assert torch.isnan(out_live[clamped:]).all(), raw_live
        assert torch.cuda.memory_allocated() == alloc_before

    # 1b. minimax_router_scores (covers all 3 tile shapes: <=16, 17..64, 65..128)
    rtr_base = compile_minimax_router_scores_aot(live_rows=False)
    rtr_live = compile_minimax_router_scores_aot(live_rows=True)
    rx_clean = torch.randn((max_bucket, 6144), generator=gen, device=device).bfloat16()
    rw = torch.randn((128, 6144), generator=gen, device=device, dtype=torch.float32) * 0.01
    rx_work = rx_clean.clone()
    rout_ref = torch.empty((max_bucket, 128), device=device, dtype=torch.float32)
    rout_live = torch.empty((max_bucket, 128), device=device, dtype=torch.float32)

    rtr_base.launch(rx_clean, rw, rout_ref, scalars=(max_bucket,))
    rtr_live.launch(rx_work, rw, rout_live, d_live, scalars=(max_bucket,))
    torch.cuda.synchronize()

    with kernel_resolution_guard("minimax_router_scores_live"):
        # Exercise every tile-regime bucket (16 -> 2x8, 64 -> 4x8, 96/128 -> 8x16) and every partial-tail branch (1,2,3,4,5,7,8,9,11,15,16,17,64,bucket)
        for bucket in (1, 4, 16, 64, 96, 128):
            lives = [0, 1, 2, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 33, 64, bucket, -7, bucket + 11]
            for raw_live in dict.fromkeys(v for v in lives if v <= bucket or v < 0 or v > bucket):
                clamped = max(0, min(raw_live, bucket))
                rx_work.copy_(rx_clean)
                if clamped < bucket:
                    rx_work[clamped:bucket].fill_(float("nan"))
                rout_live.fill_(float("nan"))
                d_live.fill_(raw_live)
                rtr_live.launch(rx_work, rw, rout_live, d_live, scalars=(bucket,))
                if clamped > 0:
                    rout_ref.fill_(float("nan"))
                    rtr_base.launch(rx_clean, rw, rout_ref, scalars=(clamped,))
                    torch.cuda.synchronize()
                    assert _bit_equal(rout_live[:clamped], rout_ref[:clamped]), (bucket, raw_live)
                else:
                    torch.cuda.synchronize()
                assert torch.isnan(rout_live[clamped:]).all(), (bucket, raw_live)

        # NULL fallback
        rx_work.copy_(rx_clean)
        rout_live.fill_(float("nan"))
        rtr_live.launch(rx_work, rw, rout_live, _null_i32_ptr(device), scalars=(23,))
        rtr_base.launch(rx_clean, rw, rout_ref, scalars=(23,))
        torch.cuda.synchronize()
        assert _bit_equal(rout_live[:23], rout_ref[:23])
        assert torch.isnan(rout_live[23:]).all()

        # Frozen graph replay at bucket=128 (8x16 tile) matching exact-row non-live (2x8, 4x8, 8x16) bitwise 0.0
        rgraph = torch.cuda.CUDAGraph()
        d_live.fill_(8)
        rx_work.copy_(rx_clean)
        with torch.cuda.graph(rgraph):
            rtr_live.launch(rx_work, rw, rout_live, d_live, scalars=(128,))
        alloc_before = torch.cuda.memory_allocated()
        for raw_live in (0, 1, 3, 7, 16, 17, 45, 64, 96, 128, -2, 199):
            clamped = max(0, min(raw_live, 128))
            rx_work.copy_(rx_clean)
            if clamped < 128:
                rx_work[clamped:].fill_(float("nan"))
            rout_live.fill_(float("nan"))
            d_live.fill_(raw_live)
            rgraph.replay()
            if clamped > 0:
                rtr_base.launch(rx_clean, rw, rout_ref, scalars=(clamped,))
                torch.cuda.synchronize()
                assert _bit_equal(rout_live[:clamped], rout_ref[:clamped]), raw_live
            else:
                torch.cuda.synchronize()
            assert torch.isnan(rout_live[clamped:]).all(), raw_live
        assert torch.cuda.memory_allocated() == alloc_before

    # 1c. minimax_oai_split across all 4 production widths
    for width in (1536, 3072, 6144, 12288):
        oai_base = compile_minimax_oai_split_aot(width=width, live_rows=False)
        oai_live = compile_minimax_oai_split_aot(width=width, live_rows=True)
        gate_clean = (torch.randn((max_bucket, width), generator=gen, device=device) * 4.0).bfloat16()
        up_clean = (torch.randn((max_bucket, width), generator=gen, device=device) * 4.0).bfloat16()
        gate_work, up_work = gate_clean.clone(), up_clean.clone()
        oout_ref = torch.empty_like(gate_clean)
        oout_live = torch.empty_like(gate_clean)

        oai_base.launch(gate_clean, up_clean, oout_ref, scalars=(max_bucket,))
        oai_live.launch(gate_work, up_work, oout_live, d_live, scalars=(max_bucket,))
        torch.cuda.synchronize()

        with kernel_resolution_guard(f"minimax_oai_split_{width}_live"):
            for bucket in (16, 96, 128):
                for raw_live in (0, 1, 7, 16, min(64, bucket), bucket, -4, bucket + 9):
                    clamped = max(0, min(raw_live, bucket))
                    gate_work.copy_(gate_clean)
                    up_work.copy_(up_clean)
                    if clamped < bucket:
                        gate_work[clamped:bucket].fill_(float("nan"))
                        up_work[clamped:bucket].fill_(float("nan"))
                    oout_live.fill_(float("nan"))
                    d_live.fill_(raw_live)
                    oai_live.launch(gate_work, up_work, oout_live, d_live, scalars=(bucket,))
                    if clamped > 0:
                        oai_base.launch(gate_clean, up_clean, oout_ref, scalars=(clamped,))
                        torch.cuda.synchronize()
                        assert _bit_equal(oout_live[:clamped], oout_ref[:clamped]), (width, bucket, raw_live)
                    else:
                        torch.cuda.synchronize()
                    assert torch.isnan(oout_live[clamped:]).all(), (width, bucket, raw_live)

            if width == 3072:
                # NULL fallback + frozen graph replay
                gate_work.copy_(gate_clean)
                up_work.copy_(up_clean)
                oout_live.fill_(float("nan"))
                oai_live.launch(gate_work, up_work, oout_live, _null_i32_ptr(device), scalars=(13,))
                oai_base.launch(gate_clean, up_clean, oout_ref, scalars=(13,))
                torch.cuda.synchronize()
                assert _bit_equal(oout_live[:13], oout_ref[:13])
                assert torch.isnan(oout_live[13:]).all()

                ograph = torch.cuda.CUDAGraph()
                d_live.fill_(7)
                with torch.cuda.graph(ograph):
                    oai_live.launch(gate_work, up_work, oout_live, d_live, scalars=(128,))
                alloc_before = torch.cuda.memory_allocated()
                for raw_live in (0, 1, 7, 16, 64, 96, 128):
                    gate_work.copy_(gate_clean)
                    up_work.copy_(up_clean)
                    if raw_live < 128:
                        gate_work[raw_live:].fill_(float("nan"))
                        up_work[raw_live:].fill_(float("nan"))
                    oout_live.fill_(float("nan"))
                    d_live.fill_(raw_live)
                    ograph.replay()
                    if raw_live > 0:
                        oai_base.launch(gate_clean, up_clean, oout_ref, scalars=(raw_live,))
                        torch.cuda.synchronize()
                        assert _bit_equal(oout_live[:raw_live], oout_ref[:raw_live]), raw_live
                    else:
                        torch.cuda.synchronize()
                    assert torch.isnan(oout_live[raw_live:]).all(), raw_live
                assert torch.cuda.memory_allocated() == alloc_before


# ---------------------------------------------------------------------------
# GPU Test 2: minimax_kv_pack (all 2 head configs x 5 KV formats + >2 GiB big-pid)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("heads", (4, 2))
@pytest.mark.parametrize("kv_format", ("fp8", "bf16", "i8", "i8:i4", "i4"))
def test_minimax_kv_pack_live_rows_big_pid_and_graph_gpu(heads: int, kv_format: str):
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot

    pack_base = compile_minimax_kv_pack_aot(heads=heads, kv_format=kv_format, live_rows=False)
    pack_live = compile_minimax_kv_pack_aot(heads=heads, kv_format=kv_format, live_rows=True)
    k_rec = int(pack_base.geometry["record_bytes"])
    v_rec = int(pack_base.geometry.get("value_record_bytes", k_rec))
    min_rec = min(k_rec, v_rec)

    # Big-pid past 2^31 bytes on the tail of a mostly-uninitialized pool
    base_slot = ((1 << 31) // (64 * min_rec) + 2) * 64
    tail_slots = 192
    bucket = 96

    gen = torch.Generator(device=device).manual_seed(37102 + heads * 17)
    k_clean = torch.randn((bucket, heads, 128), generator=gen, device=device).bfloat16()
    v_clean = torch.randn((bucket, heads, 128), generator=gen, device=device).bfloat16()
    k_clean[0].zero_()
    k_work, v_work = k_clean.clone(), v_clean.clone()

    # Every row (including padded rows!) gets a VALID physical slot in tail_slots except row 2 = -1 (active skip).
    slots = torch.tensor(
        [-1 if r == 2 else base_slot + (r * 2) % tail_slots for r in range(bucket)],
        dtype=torch.int64,
        device=device,
    )
    if kv_format == "bf16":
        k_pool_live = torch.empty((base_slot + tail_slots, heads, 128), dtype=torch.bfloat16, device=device)
        v_pool_live = torch.empty((base_slot + tail_slots, heads, 128), dtype=torch.bfloat16, device=device)
        k_pool_ref = torch.empty((base_slot + tail_slots, heads, 128), dtype=torch.bfloat16, device=device)
        v_pool_ref = torch.empty((base_slot + tail_slots, heads, 128), dtype=torch.bfloat16, device=device)
        fill_fn = lambda t: t.view(torch.uint16).fill_(0x5A5A)
    else:
        k_pool_live = torch.empty((base_slot + tail_slots, k_rec), dtype=torch.uint8, device=device)
        v_pool_live = torch.empty((base_slot + tail_slots, v_rec), dtype=torch.uint8, device=device)
        k_pool_ref = torch.empty((base_slot + tail_slots, k_rec), dtype=torch.uint8, device=device)
        v_pool_ref = torch.empty((base_slot + tail_slots, v_rec), dtype=torch.uint8, device=device)
        fill_fn = lambda t: t.fill_(0xA5)

    d_live = _live_scalar(1, device)
    for pool in (k_pool_live, v_pool_live, k_pool_ref, v_pool_ref):
        fill_fn(pool[0])
        fill_fn(pool[base_slot:])

    pack_base.launch(k_clean, v_clean, slots, k_pool_ref, v_pool_ref, scalars=(bucket,))
    pack_live.launch(k_work, v_work, slots, k_pool_live, v_pool_live, d_live, scalars=(bucket,))
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"minimax_kv_pack_live_h{heads}_{kv_format}"):
        for raw_live in (0, 1, 5, 16, 64, bucket, -3, bucket + 10):
            clamped = max(0, min(raw_live, bucket))
            k_work.copy_(k_clean)
            v_work.copy_(v_clean)
            if clamped < bucket:
                k_work[clamped:].fill_(float("nan"))
                v_work[clamped:].fill_(float("nan"))
            for pool in (k_pool_live, v_pool_live, k_pool_ref, v_pool_ref):
                fill_fn(pool[0])
                fill_fn(pool[base_slot:])
            d_live.fill_(raw_live)
            pack_live.launch(k_work, v_work, slots, k_pool_live, v_pool_live, d_live, scalars=(bucket,))
            if clamped > 0:
                pack_base.launch(k_clean, v_clean, slots, k_pool_ref, v_pool_ref, scalars=(clamped,))
            torch.cuda.synchronize()
            assert _bit_equal(k_pool_live[base_slot:], k_pool_ref[base_slot:]), (heads, kv_format, raw_live)
            assert _bit_equal(v_pool_live[base_slot:], v_pool_ref[base_slot:]), (heads, kv_format, raw_live)
            assert _bit_equal(k_pool_live[0], k_pool_ref[0])
            assert _bit_equal(v_pool_live[0], v_pool_ref[0])

        # NULL fallback
        for pool in (k_pool_live, v_pool_live, k_pool_ref, v_pool_ref):
            fill_fn(pool[base_slot:])
        k_work.copy_(k_clean)
        v_work.copy_(v_clean)
        pack_live.launch(k_work, v_work, slots, k_pool_live, v_pool_live, _null_i32_ptr(device), scalars=(11,))
        pack_base.launch(k_clean, v_clean, slots, k_pool_ref, v_pool_ref, scalars=(11,))
        torch.cuda.synchronize()
        assert _bit_equal(k_pool_live[base_slot:], k_pool_ref[base_slot:])
        assert _bit_equal(v_pool_live[base_slot:], v_pool_ref[base_slot:])

        # Frozen CUDA graph capture & replay
        graph = torch.cuda.CUDAGraph()
        d_live.fill_(7)
        with torch.cuda.graph(graph):
            pack_live.launch(k_work, v_work, slots, k_pool_live, v_pool_live, d_live, scalars=(bucket,))
        alloc_before = torch.cuda.memory_allocated()
        for raw_live in (0, 1, 5, 16, 64, bucket):
            k_work.copy_(k_clean)
            v_work.copy_(v_clean)
            if raw_live < bucket:
                k_work[raw_live:].fill_(float("nan"))
                v_work[raw_live:].fill_(float("nan"))
            for pool in (k_pool_live, v_pool_live, k_pool_ref, v_pool_ref):
                fill_fn(pool[base_slot:])
            d_live.fill_(raw_live)
            graph.replay()
            if raw_live > 0:
                pack_base.launch(k_clean, v_clean, slots, k_pool_ref, v_pool_ref, scalars=(raw_live,))
            torch.cuda.synchronize()
            assert _bit_equal(k_pool_live[base_slot:], k_pool_ref[base_slot:])
            assert _bit_equal(v_pool_live[base_slot:], v_pool_ref[base_slot:])
        assert torch.cuda.memory_allocated() == alloc_before


# ---------------------------------------------------------------------------
# GPU Test 3: minimax_norm_rope + minimax_index_producer (>2 GiB big-pid)
# ---------------------------------------------------------------------------

def test_minimax_producers_live_rows_big_pid_and_graph_gpu():
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax_producer import (
        compile_minimax_index_producer_aot,
        compile_minimax_norm_rope_aot,
    )

    gen = torch.Generator(device=device).manual_seed(37103)
    cs = _cos_sin_table(device, 257)
    d_live = _live_scalar(1, device)
    bucket = 96

    # 3a. minimax_norm_rope across all 4 production head counts
    for heads in (64, 32, 4, 2):
        nr_base = compile_minimax_norm_rope_aot(heads=heads, live_rows=False)
        nr_live = compile_minimax_norm_rope_aot(heads=heads, live_rows=True)
        x_clean = torch.randn((bucket, heads, 128), generator=gen, device=device).bfloat16()
        x_clean[0].zero_()
        w = (torch.randn(128, generator=gen, device=device) * 0.1).bfloat16()
        pos_clean = (torch.arange(bucket, device=device, dtype=torch.int64) * 13) % 257
        x_work, pos_work = x_clean.clone(), pos_clean.clone()
        out_ref = torch.empty_like(x_clean)
        out_live = torch.empty_like(x_clean)
        scr_ref = torch.empty_like(x_clean)
        scr_live = torch.empty_like(x_clean)

        nr_base.launch(x_clean, w, pos_clean, cs, out_ref, scr_ref, scalars=(bucket,))
        nr_live.launch(x_work, w, pos_work, cs, out_live, scr_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()

        with kernel_resolution_guard(f"minimax_norm_rope_h{heads}_live"):
            for raw_live in (0, 1, 7, 16, 64, bucket, -2, bucket + 8):
                clamped = max(0, min(raw_live, bucket))
                x_work.copy_(x_clean)
                pos_work.copy_(pos_clean)
                if clamped < bucket:
                    x_work[clamped:].fill_(float("nan"))
                    pos_work[clamped:] = 999999999  # wildly OOB if padded CTA ever reads positions!
                out_live.fill_(float("nan"))
                d_live.fill_(raw_live)
                nr_live.launch(x_work, w, pos_work, cs, out_live, scr_live, d_live, scalars=(bucket,))
                if clamped > 0:
                    nr_base.launch(x_clean, w, pos_clean, cs, out_ref, scr_ref, scalars=(clamped,))
                    torch.cuda.synchronize()
                    assert _bit_equal(out_live[:clamped], out_ref[:clamped]), (heads, raw_live)
                else:
                    torch.cuda.synchronize()
                assert torch.isnan(out_live[clamped:]).all(), (heads, raw_live)

            if heads == 64:
                # NULL fallback + frozen graph replay
                x_work.copy_(x_clean)
                pos_work.copy_(pos_clean)
                out_live.fill_(float("nan"))
                nr_live.launch(x_work, w, pos_work, cs, out_live, scr_live, _null_i32_ptr(device), scalars=(19,))
                nr_base.launch(x_clean, w, pos_clean, cs, out_ref, scr_ref, scalars=(19,))
                torch.cuda.synchronize()
                assert _bit_equal(out_live[:19], out_ref[:19])
                assert torch.isnan(out_live[19:]).all()

                graph = torch.cuda.CUDAGraph()
                d_live.fill_(7)
                with torch.cuda.graph(graph):
                    nr_live.launch(x_work, w, pos_work, cs, out_live, scr_live, d_live, scalars=(bucket,))
                alloc_before = torch.cuda.memory_allocated()
                for raw_live in (0, 1, 7, 16, 64, bucket):
                    x_work.copy_(x_clean)
                    pos_work.copy_(pos_clean)
                    if raw_live < bucket:
                        x_work[raw_live:].fill_(float("nan"))
                        pos_work[raw_live:] = 999999999
                    out_live.fill_(float("nan"))
                    d_live.fill_(raw_live)
                    graph.replay()
                    if raw_live > 0:
                        nr_base.launch(x_clean, w, pos_clean, cs, out_ref, scr_ref, scalars=(raw_live,))
                        torch.cuda.synchronize()
                        assert _bit_equal(out_live[:raw_live], out_ref[:raw_live])
                    else:
                        torch.cuda.synchronize()
                    assert torch.isnan(out_live[raw_live:]).all()
                assert torch.cuda.memory_allocated() == alloc_before

    # 3b. minimax_index_producer (h4 & h2) with >2 GiB big-pid, OOB padded positions, valid padded slots, active -1 slot
    for heads in (4, 2):
        ip_base = compile_minimax_index_producer_aot(heads=heads, live_rows=False)
        ip_live = compile_minimax_index_producer_aot(heads=heads, live_rows=True)
        iq_clean = torch.randn((bucket, heads, 128), generator=gen, device=device).bfloat16()
        ik_clean = torch.randn((bucket, 128), generator=gen, device=device).bfloat16()
        iq_clean[0].zero_()
        ik_clean[0].zero_()
        qn = (torch.randn(128, generator=gen, device=device) * 0.1).bfloat16()
        kn = (torch.randn(128, generator=gen, device=device) * 0.1).bfloat16()
        pos_clean = (torch.arange(bucket, device=device, dtype=torch.int64) * 31) % 257
        big_page = (1 << 31) // 8448 + 3
        slots = torch.tensor(
            [-1 if r == 3 else big_page * 64 + (r % 64) + (r // 64) * 64 for r in range(bucket)],
            device=device,
            dtype=torch.int64,
        )
        # 2 pages past 2 GiB
        cache_live = torch.empty((big_page + 2, 8448), device=device, dtype=torch.uint8)
        cache_ref = torch.empty((big_page + 2, 8448), device=device, dtype=torch.uint8)
        iq_work, ik_work, pos_work = iq_clean.clone(), ik_clean.clone(), pos_clean.clone()
        q_ref = torch.empty((bucket, heads, 128), device=device, dtype=torch.float8_e4m3fn)
        q_live = torch.empty_like(q_ref)
        qs_ref = torch.empty((bucket, heads), device=device, dtype=torch.float32)
        qs_live = torch.empty_like(qs_ref)
        k_ref = torch.empty((bucket, 128), device=device, dtype=torch.float8_e4m3fn)
        k_live = torch.empty_like(k_ref)
        ks_ref = torch.empty((bucket,), device=device, dtype=torch.float32)
        ks_live = torch.empty_like(ks_ref)
        scr_ref = torch.empty(ip_base.scratch_bytes(bucket)["scratch"] // 2, device=device, dtype=torch.bfloat16)
        scr_live = torch.empty(ip_live.scratch_bytes(bucket)["scratch"] // 2, device=device, dtype=torch.bfloat16)

        cache_live[big_page:].fill_(173)
        cache_ref[big_page:].fill_(173)
        ip_base.launch(iq_clean, ik_clean, qn, kn, pos_clean, slots, cs, q_ref, qs_ref, k_ref, ks_ref, cache_ref, scr_ref, scalars=(bucket,))
        ip_live.launch(iq_work, ik_work, qn, kn, pos_work, slots, cs, q_live, qs_live, k_live, ks_live, cache_live, scr_live, d_live, scalars=(bucket,))
        torch.cuda.synchronize()

        with kernel_resolution_guard(f"minimax_index_producer_h{heads}_live"):
            for raw_live in (0, 1, 7, 16, 64, bucket, -5, bucket + 13):
                clamped = max(0, min(raw_live, bucket))
                iq_work.copy_(iq_clean)
                ik_work.copy_(ik_clean)
                pos_work.copy_(pos_clean)
                if clamped < bucket:
                    iq_work[clamped:].fill_(float("nan"))
                    ik_work[clamped:].fill_(float("nan"))
                    pos_work[clamped:] = 999999999
                q_live.view(torch.uint8).fill_(0x5A)
                k_live.view(torch.uint8).fill_(0x5A)
                qs_live.fill_(float("nan"))
                ks_live.fill_(float("nan"))
                cache_live[big_page:].fill_(173)
                cache_ref[big_page:].fill_(173)
                d_live.fill_(raw_live)
                ip_live.launch(iq_work, ik_work, qn, kn, pos_work, slots, cs, q_live, qs_live, k_live, ks_live, cache_live, scr_live, d_live, scalars=(bucket,))
                if clamped > 0:
                    ip_base.launch(iq_clean, ik_clean, qn, kn, pos_clean, slots, cs, q_ref, qs_ref, k_ref, ks_ref, cache_ref, scr_ref, scalars=(clamped,))
                    torch.cuda.synchronize()
                    assert _bit_equal(q_live[:clamped], q_ref[:clamped]), (heads, raw_live)
                    assert _bit_equal(qs_live[:clamped], qs_ref[:clamped]), (heads, raw_live)
                    assert _bit_equal(k_live[:clamped], k_ref[:clamped]), (heads, raw_live)
                    assert _bit_equal(ks_live[:clamped], ks_ref[:clamped]), (heads, raw_live)
                else:
                    torch.cuda.synchronize()
                assert _bit_equal(cache_live[big_page:], cache_ref[big_page:]), (heads, raw_live)
                assert (q_live.view(torch.uint8)[clamped:] == 0x5A).all()
                assert (k_live.view(torch.uint8)[clamped:] == 0x5A).all()
                assert torch.isnan(qs_live[clamped:]).all()
                assert torch.isnan(ks_live[clamped:]).all()

            # Frozen graph replay
            graph = torch.cuda.CUDAGraph()
            d_live.fill_(7)
            iq_work.copy_(iq_clean)
            ik_work.copy_(ik_clean)
            pos_work.copy_(pos_clean)
            with torch.cuda.graph(graph):
                ip_live.launch(iq_work, ik_work, qn, kn, pos_work, slots, cs, q_live, qs_live, k_live, ks_live, cache_live, scr_live, d_live, scalars=(bucket,))
            alloc_before = torch.cuda.memory_allocated()
            for raw_live in (0, 1, 7, 16, 64, bucket):
                iq_work.copy_(iq_clean)
                ik_work.copy_(ik_clean)
                pos_work.copy_(pos_clean)
                if raw_live < bucket:
                    iq_work[raw_live:].fill_(float("nan"))
                    ik_work[raw_live:].fill_(float("nan"))
                    pos_work[raw_live:] = 999999999
                q_live.view(torch.uint8).fill_(0x5A)
                k_live.view(torch.uint8).fill_(0x5A)
                qs_live.fill_(float("nan"))
                ks_live.fill_(float("nan"))
                cache_live[big_page:].fill_(173)
                cache_ref[big_page:].fill_(173)
                d_live.fill_(raw_live)
                graph.replay()
                if raw_live > 0:
                    ip_base.launch(iq_clean, ik_clean, qn, kn, pos_clean, slots, cs, q_ref, qs_ref, k_ref, ks_ref, cache_ref, scr_ref, scalars=(raw_live,))
                    torch.cuda.synchronize()
                    assert _bit_equal(q_live[:raw_live], q_ref[:raw_live])
                    assert _bit_equal(qs_live[:raw_live], qs_ref[:raw_live])
                    assert _bit_equal(k_live[:raw_live], k_ref[:raw_live])
                    assert _bit_equal(ks_live[:raw_live], ks_ref[:raw_live])
                else:
                    torch.cuda.synchronize()
                assert _bit_equal(cache_live[big_page:], cache_ref[big_page:])
                assert (q_live.view(torch.uint8)[raw_live:] == 0x5A).all()
                assert (k_live.view(torch.uint8)[raw_live:] == 0x5A).all()
                assert torch.isnan(qs_live[raw_live:]).all()
                assert torch.isnan(ks_live[raw_live:]).all()
            assert torch.cuda.memory_allocated() == alloc_before


# ---------------------------------------------------------------------------
# GPU Test 4: minimax_index_decode (h4 & h2, bucket=96/128 vs exact-row, >2 GiB big-pid, graph)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("heads", (4, 2))
@pytest.mark.parametrize("reference", (False, True))
def test_minimax_index_decode_live_rows_big_pid_and_graph_gpu(heads: int, reference: bool):
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax_indexer import compile_minimax_index_aot

    bucket = 128
    max_pages = 32
    stride = max_pages + 3

    # Big-pid pool past 2 GiB (only 48 live pages populated at tail!)
    first_pid = (1 << 31) // 8448 + 17
    n_live_pages = 48
    pool_pages = first_pid + n_live_pages + 1

    gen = torch.Generator(device=device).manual_seed(37104 + heads * 31 + int(reference))
    cache = torch.empty((pool_pages, 8448), dtype=torch.uint8, device=device)
    keys = (torch.rand((n_live_pages, 64, 128), generator=gen, device=device) * 4 - 2).to(torch.float8_e4m3fn)
    scales = torch.rand((n_live_pages, 64), generator=gen, device=device) + 0.5
    cache[first_pid : first_pid + n_live_pages, :8192] = keys.view(torch.uint8).reshape(n_live_pages, 8192)
    cache[first_pid : first_pid + n_live_pages, 8192:] = scales.view(torch.uint8).reshape(n_live_pages, 256)

    q_clean = (torch.rand((bucket, heads, 128), generator=gen, device=device) * 4 - 2).to(torch.float8_e4m3fn)
    qs_clean = torch.rand((bucket, heads), generator=gen, device=device) + 0.5
    lengths_list = [1 + (i * 197) % (max_pages * 64 - 1) for i in range(bucket)]
    lengths_clean = torch.tensor(lengths_list, dtype=torch.int32, device=device)
    table_clean = torch.full((bucket, stride), -1, dtype=torch.int32)
    picker = torch.Generator().manual_seed(37104 + heads)
    for r, length in enumerate(lengths_list):
        w = (length + 63) // 64
        table_clean[r, :w] = first_pid + torch.randperm(n_live_pages, generator=picker)[:w].to(torch.int32)
    table_clean = table_clean.to(device).contiguous()

    # Compare live at max_rows=128 (bucket=96 & 128) against exact-row non-live at max_rows=64 and max_rows=128
    prog_live = compile_minimax_index_aot(max_rows=bucket, max_pages=max_pages, mode="decode", reference=reference, heads=heads, live_rows=True)
    prog_base_128 = compile_minimax_index_aot(max_rows=bucket, max_pages=max_pages, mode="decode", reference=reference, heads=heads, live_rows=False)
    prog_base_64 = compile_minimax_index_aot(max_rows=64, max_pages=max_pages, mode="decode", reference=reference, heads=heads, live_rows=False)

    q_work, qs_work = q_clean.clone(), qs_clean.clone()
    table_work, lengths_work = table_clean.clone(), lengths_clean.clone()
    out_live = torch.full((heads, bucket, 16), -77, dtype=torch.int32, device=device)
    out_ref_128 = torch.full((heads, bucket, 16), -77, dtype=torch.int32, device=device)
    out_ref_64 = torch.full((heads, 64, 16), -77, dtype=torch.int32, device=device)
    scr_live = torch.empty(prog_live.scratch_bytes(bucket)["scratch"], dtype=torch.uint8, device=device)
    scr_128 = torch.empty(prog_base_128.scratch_bytes(bucket)["scratch"], dtype=torch.uint8, device=device)
    scr_64 = torch.empty(prog_base_64.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    d_live = _live_scalar(1, device)

    # Warmup before guard
    prog_base_128.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref_128, scr_128,
                         scalars=(bucket, max_pages, stride, pool_pages))
    prog_base_64.launch(q_clean[:64].view(torch.uint8), qs_clean[:64], cache, table_clean[:64], lengths_clean[:64], out_ref_64, scr_64,
                        scalars=(64, max_pages, stride, pool_pages))
    prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live, d_live,
                     scalars=(bucket, max_pages, stride, pool_pages))
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"minimax_index_decode_h{heads}_ref{int(reference)}_live"):
        for run_bucket in (16, 64, 96, 128):
            test_lives = [0, 1, 7, 16, min(64, run_bucket), run_bucket, -4, run_bucket + 9]
            for raw_live in dict.fromkeys(test_lives):
                clamped = max(0, min(raw_live, run_bucket))
                q_work.copy_(q_clean)
                qs_work.copy_(qs_clean)
                table_work.copy_(table_clean)
                lengths_work.copy_(lengths_clean)
                if clamped < run_bucket:
                    qs_work[clamped:run_bucket].fill_(float("nan"))
                    table_work[clamped:run_bucket].fill_(999999999)
                    lengths_work[clamped:run_bucket].fill_(999999999)
                out_live.fill_(-77)
                d_live.fill_(raw_live)
                prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live, d_live,
                                 scalars=(run_bucket, max_pages, stride, pool_pages))
                if clamped > 0:
                    out_ref_128.fill_(-77)
                    prog_base_128.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref_128, scr_128,
                                         scalars=(clamped, max_pages, stride, pool_pages))
                    if clamped <= 64:
                        out_ref_64.fill_(-77)
                        prog_base_64.launch(q_clean[:64].view(torch.uint8), qs_clean[:64], cache, table_clean[:64], lengths_clean[:64], out_ref_64, scr_64,
                                            scalars=(clamped, max_pages, stride, pool_pages))
                    torch.cuda.synchronize()
                    assert torch.equal(out_live[:, :clamped, :], out_ref_128[:, :clamped, :]), (heads, reference, run_bucket, raw_live)
                    if clamped <= 64:
                        assert torch.equal(out_live[:, :clamped, :], out_ref_64[:, :clamped, :]), (heads, reference, run_bucket, raw_live)
                else:
                    torch.cuda.synchronize()
                assert (out_live[:, clamped:, :] == -77).all(), (heads, reference, run_bucket, raw_live)

        # NULL fallback
        q_work.copy_(q_clean)
        qs_work.copy_(qs_clean)
        table_work.copy_(table_clean)
        lengths_work.copy_(lengths_clean)
        out_live.fill_(-77)
        out_ref_128.fill_(-77)
        prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live, _null_i32_ptr(device),
                         scalars=(13, max_pages, stride, pool_pages))
        prog_base_128.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref_128, scr_128,
                             scalars=(13, max_pages, stride, pool_pages))
        torch.cuda.synchronize()
        assert torch.equal(out_live[:, :13, :], out_ref_128[:, :13, :])
        assert (out_live[:, 13:, :] == -77).all()

        # Frozen CUDA graph capture & replay at bucket=128
        graph = torch.cuda.CUDAGraph()
        d_live.fill_(7)
        with torch.cuda.graph(graph):
            prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live, d_live,
                             scalars=(bucket, max_pages, stride, pool_pages))
        alloc_before = torch.cuda.memory_allocated()
        for raw_live in (0, 1, 7, 16, 64, 96, 128, -2, 200):
            clamped = max(0, min(raw_live, bucket))
            q_work.copy_(q_clean)
            qs_work.copy_(qs_clean)
            table_work.copy_(table_clean)
            lengths_work.copy_(lengths_clean)
            if clamped < bucket:
                qs_work[clamped:].fill_(float("nan"))
                table_work[clamped:].fill_(999999999)
                lengths_work[clamped:].fill_(999999999)
            out_live.fill_(-77)
            d_live.fill_(raw_live)
            graph.replay()
            if clamped > 0:
                prog_base_128.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref_128, scr_128,
                                     scalars=(clamped, max_pages, stride, pool_pages))
                torch.cuda.synchronize()
                assert torch.equal(out_live[:, :clamped, :], out_ref_128[:, :clamped, :]), raw_live
            else:
                torch.cuda.synchronize()
            assert (out_live[:, clamped:, :] == -77).all(), raw_live
        assert torch.cuda.memory_allocated() == alloc_before


# ---------------------------------------------------------------------------
# GPU Test 5: minimax_attention_decode (all 2 head configs x 5 KV formats + >2 GiB big-pid + graph)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kv_heads", (4, 2))
@pytest.mark.parametrize("kv_format", ("fp8", "bf16", "i8", "i8:i4", "i4"))
def test_minimax_attention_decode_live_rows_big_pid_and_graph_gpu(kv_heads: int, kv_format: str):
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
    from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot

    query_heads = kv_heads * 16
    bucket = 96
    n_pages = 16
    stride = n_pages + 3

    pack = compile_minimax_kv_pack_aot(heads=kv_heads, kv_format=kv_format, live_rows=False)
    attn_live = compile_minimax_attention_aot(max_rows=bucket, max_batch=bucket, mode="decode",
                                              query_heads=query_heads, kv_heads=kv_heads, kv_format=kv_format, live_rows=True)
    attn_base = compile_minimax_attention_aot(max_rows=bucket, max_batch=bucket, mode="decode",
                                              query_heads=query_heads, kv_heads=kv_heads, kv_format=kv_format, live_rows=False)
    k_rec = int(pack.geometry["record_bytes"])
    v_rec = int(pack.geometry.get("value_record_bytes", k_rec))
    min_rec = min(k_rec, v_rec)

    # Big-pid pool past 2 GiB
    high_page = (1 << 31) // (64 * min_rec) + 2
    pool_pages = high_page + n_pages

    gen = torch.Generator(device=device).manual_seed(37105 + kv_heads * 19)
    k_raw = torch.randn((n_pages * 64, kv_heads, 128), generator=gen, device=device).bfloat16()
    v_raw = (torch.randn((n_pages * 64, kv_heads, 128), generator=gen, device=device) * 0.5).bfloat16()
    pack_slots = torch.arange(high_page * 64, pool_pages * 64, dtype=torch.int64, device=device)

    if kv_format == "bf16":
        k_cache = torch.empty((pool_pages, 64, kv_heads, 128), dtype=torch.bfloat16, device=device)
        v_cache = torch.empty((pool_pages, 64, kv_heads, 128), dtype=torch.bfloat16, device=device)
    else:
        k_cache = torch.empty((pool_pages * 64, k_rec), dtype=torch.uint8, device=device)
        v_cache = torch.empty((pool_pages * 64, v_rec), dtype=torch.uint8, device=device)
    pack.launch(k_raw, v_raw, pack_slots, k_cache, v_cache, scalars=(n_pages * 64,))
    torch.cuda.synchronize()

    q_clean = (torch.randn((bucket, query_heads, 128), generator=gen, device=device) * 0.5).bfloat16()
    lengths_list = [1 + (r * 131) % (n_pages * 64 - 1) for r in range(bucket)]
    lengths_clean = torch.tensor(lengths_list, dtype=torch.int32, device=device)
    cu_clean = torch.arange(bucket + 1, dtype=torch.int32, device=device)
    table_clean = torch.full((bucket, stride), -1, dtype=torch.int32, device=device)
    q2k_clean = torch.full((kv_heads, bucket, 16), -1, dtype=torch.int32, device=device)
    for r, length in enumerate(lengths_list):
        pages_needed = (length + 63) // 64
        perm = torch.arange(pages_needed, dtype=torch.int32, device=device)
        if r % 2 == 1:
            perm = perm.flip(0)
        table_clean[r, :pages_needed] = high_page + perm
        blocks = (length + 127) // 128
        q2k_clean[:, r, :blocks] = torch.arange(blocks, dtype=torch.int32, device=device)

    q_work, lengths_work, cu_work = q_clean.clone(), lengths_clean.clone(), cu_clean.clone()
    table_work, q2k_work = table_clean.clone(), q2k_clean.clone()
    out_ref = torch.empty_like(q_clean)
    out_live = torch.empty_like(q_clean)
    lse_ref = torch.empty((bucket, query_heads), dtype=torch.float32, device=device)
    lse_live = torch.empty_like(lse_ref)
    scr_ref = torch.empty(attn_base.scratch_bytes(bucket)["scratch"], dtype=torch.uint8, device=device)
    scr_live = torch.empty(attn_live.scratch_bytes(bucket)["scratch"], dtype=torch.uint8, device=device)
    d_live = _live_scalar(1, device)

    # Warmup before guard
    attn_base.launch(q_clean, k_cache, v_cache, table_clean, lengths_clean, cu_clean, q2k_clean, out_ref, lse_ref, scr_ref,
                     scalars=(bucket, bucket, stride, pool_pages))
    attn_live.launch(q_work, k_cache, v_cache, table_work, lengths_work, cu_work, q2k_work, out_live, lse_live, scr_live, d_live,
                     scalars=(bucket, bucket, stride, pool_pages))
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"minimax_attention_decode_h{query_heads}_{kv_format}_live"):
        for raw_live in (0, 1, 7, 16, 64, bucket, -5, bucket + 11):
            clamped = max(0, min(raw_live, bucket))
            q_work.copy_(q_clean)
            lengths_work.copy_(lengths_clean)
            cu_work.copy_(cu_clean)
            table_work.copy_(table_clean)
            q2k_work.copy_(q2k_clean)
            if clamped < bucket:
                q_work[clamped:].fill_(float("nan"))
                lengths_work[clamped:].fill_(99999999)
                cu_work[clamped + 1:].fill_(-99999)
                table_work[clamped:].fill_(99999999)
                q2k_work[:, clamped:, :].fill_(999999)
            out_live.fill_(float("nan"))
            lse_live.fill_(float("nan"))
            d_live.fill_(raw_live)
            attn_live.launch(q_work, k_cache, v_cache, table_work, lengths_work, cu_work, q2k_work, out_live, lse_live, scr_live, d_live,
                             scalars=(bucket, bucket, stride, pool_pages))
            if clamped > 0:
                out_ref.fill_(float("nan"))
                lse_ref.fill_(float("nan"))
                attn_base.launch(q_clean, k_cache, v_cache, table_clean, lengths_clean, cu_clean, q2k_clean, out_ref, lse_ref, scr_ref,
                                 scalars=(clamped, clamped, stride, pool_pages))
                torch.cuda.synchronize()
                assert _bit_equal(out_live[:clamped], out_ref[:clamped]), (kv_heads, kv_format, raw_live)
                assert _bit_equal(lse_live[:clamped], lse_ref[:clamped]), (kv_heads, kv_format, raw_live)
            else:
                torch.cuda.synchronize()
            assert torch.isnan(out_live[clamped:]).all(), (kv_heads, kv_format, raw_live)
            assert torch.isnan(lse_live[clamped:]).all(), (kv_heads, kv_format, raw_live)

        # NULL fallback
        q_work.copy_(q_clean)
        lengths_work.copy_(lengths_clean)
        cu_work.copy_(cu_clean)
        table_work.copy_(table_clean)
        q2k_work.copy_(q2k_clean)
        out_live.fill_(float("nan"))
        lse_live.fill_(float("nan"))
        attn_live.launch(q_work, k_cache, v_cache, table_work, lengths_work, cu_work, q2k_work, out_live, lse_live, scr_live,
                         _null_i32_ptr(device), scalars=(13, 13, stride, pool_pages))
        attn_base.launch(q_clean, k_cache, v_cache, table_clean, lengths_clean, cu_clean, q2k_clean, out_ref, lse_ref, scr_ref,
                         scalars=(13, 13, stride, pool_pages))
        torch.cuda.synchronize()
        assert _bit_equal(out_live[:13], out_ref[:13])
        assert _bit_equal(lse_live[:13], lse_ref[:13])
        assert torch.isnan(out_live[13:]).all()
        assert torch.isnan(lse_live[13:]).all()

        # Frozen CUDA graph capture & replay at bucket=96
        graph = torch.cuda.CUDAGraph()
        d_live.fill_(7)
        with torch.cuda.graph(graph):
            attn_live.launch(q_work, k_cache, v_cache, table_work, lengths_work, cu_work, q2k_work, out_live, lse_live, scr_live, d_live,
                             scalars=(bucket, bucket, stride, pool_pages))
        alloc_before = torch.cuda.memory_allocated()
        for raw_live in (0, 1, 7, 16, 64, bucket, -2, bucket + 7):
            clamped = max(0, min(raw_live, bucket))
            q_work.copy_(q_clean)
            lengths_work.copy_(lengths_clean)
            cu_work.copy_(cu_clean)
            table_work.copy_(table_clean)
            q2k_work.copy_(q2k_clean)
            if clamped < bucket:
                q_work[clamped:].fill_(float("nan"))
                lengths_work[clamped:].fill_(99999999)
                cu_work[clamped + 1:].fill_(-99999)
                table_work[clamped:].fill_(99999999)
                q2k_work[:, clamped:, :].fill_(999999)
            out_live.fill_(float("nan"))
            lse_live.fill_(float("nan"))
            d_live.fill_(raw_live)
            graph.replay()
            if clamped > 0:
                attn_base.launch(q_clean, k_cache, v_cache, table_clean, lengths_clean, cu_clean, q2k_clean, out_ref, lse_ref, scr_ref,
                                 scalars=(clamped, clamped, stride, pool_pages))
                torch.cuda.synchronize()
                assert _bit_equal(out_live[:clamped], out_ref[:clamped])
                assert _bit_equal(lse_live[:clamped], lse_ref[:clamped])
            else:
                torch.cuda.synchronize()
            assert torch.isnan(out_live[clamped:]).all()
            assert torch.isnan(lse_live[clamped:]).all()
        assert torch.cuda.memory_allocated() == alloc_before


# ---------------------------------------------------------------------------
# GPU Test 6: dense_mxfp8_quant + dense_mxfp8 (decode=False/True/auto, side=1/2, multi-M256 bucket, graph)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("decode", (False, True, "auto"))
@pytest.mark.parametrize("k,n,side", ((6144, 512, 1), (3072, 6144, 2)))
def test_dense_mxfp8_live_rows_decode_prefill_routed_and_graph_gpu(k: int, n: int, side: int, decode):
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.dense_mxfp8 import (
        compile_dense_mxfp8_aot,
        compile_dense_mxfp8_quant_aot,
        record_bytes,
    )

    max_bucket = 300  # > 256 so multi-M256-tile CTA early exit is exercised in TrellisPrefillMxfp8
    gen = torch.Generator(device=device).manual_seed(37106 + side * 7)
    x_clean = torch.randn((max_bucket, k), generator=gen, device=device).bfloat16()
    pattern = torch.linspace(-1, 1, k, device=device)
    for row, amp in enumerate((0.0, 1e-5, 1e-3, 60000.0)):
        x_clean[row].copy_(pattern * amp)
    x_work = x_clean.clone()
    table_clean = torch.tensor([x_clean.data_ptr()], dtype=torch.int64, device=device)
    table_work = torch.tensor([x_work.data_ptr()], dtype=torch.int64, device=device)

    weight_values = torch.randn((n, k), generator=gen, device=device).to(torch.float8_e4m3fn)
    weight_scales = torch.randint(118, 125, (n, k // 32), generator=gen, dtype=torch.uint8, device=device)
    payload = weight_values.view(torch.uint8)
    scales = weight_scales
    if side == 2:
        payload = payload.reshape(n, k // 128, 128).permute(1, 0, 2).contiguous()
        scales = scales.reshape(n, k // 128, 4).permute(1, 0, 2).contiguous()

    quant_base = compile_dense_mxfp8_quant_aot(input_features=k, input_dtype="bf16", rotation_count=1, live_rows=False)
    quant_live = compile_dense_mxfp8_quant_aot(input_features=k, input_dtype="bf16", rotation_count=1, live_rows=True)
    gemm_base = compile_dense_mxfp8_aot(
        input_features=k, output_features=n, encoding="mxfp8", sharded_side=side,
        input_dtype="bf16", rotation_count=1, decode=False, live_rows=False,
    )
    gemm_live = compile_dense_mxfp8_aot(
        input_features=k, output_features=n, encoding="mxfp8", sharded_side=side,
        input_dtype="bf16", rotation_count=1, decode=decode, live_rows=True,
    )

    records_ref = torch.empty(record_bytes(max_bucket, k), dtype=torch.uint8, device=device)
    records_live = torch.empty(record_bytes(max_bucket, k), dtype=torch.uint8, device=device)
    out_ref = torch.empty((max_bucket, n), dtype=torch.float32, device=device)
    out_live = torch.empty((max_bucket, n), dtype=torch.float32, device=device)
    d_live = _live_scalar(1, device)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    # Warmup before guard
    quant_base.launch(table_clean, records_ref, scalars=(max_bucket, 0, limit))
    gemm_base.launch(table_clean, payload, scales, records_ref, out_ref, scalars=(max_bucket, 0, limit))
    quant_live.launch(table_work, records_live, d_live, scalars=(max_bucket, 0, limit))
    gemm_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(max_bucket, 0, limit))
    torch.cuda.synchronize()
    frozen_ref = out_ref.clone()

    with kernel_resolution_guard(f"dense_mxfp8_live_{k}_{n}_s{side}_{decode}"):
        for bucket in (16, 32, 64, 96, 128, max_bucket):
            test_lives = [0, 1, 5, 16, 17, 32, 33, 64, 96, bucket, -5, bucket + 19]
            for raw_live in dict.fromkeys(v for v in test_lives if v <= bucket or v < 0 or v > bucket):
                clamped = max(0, min(raw_live, bucket))
                x_work.copy_(x_clean)
                if clamped < bucket:
                    x_work[clamped:bucket].fill_(float("nan"))
                records_live.fill_(0xA5)
                out_live.fill_(float("nan"))
                d_live.fill_(raw_live)
                quant_live.launch(table_work, records_live, d_live, scalars=(bucket, 0, limit))
                gemm_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(bucket, 0, limit))
                torch.cuda.synchronize()
                # Records tail beyond ceil(clamped/16) must remain untouched
                used_rec = record_bytes(clamped, k) if clamped > 0 else 0
                assert (records_live[used_rec:] == 0xA5).all(), (decode, bucket, raw_live)
                if clamped > 0:
                    # Bitwise 0.0 vs frozen prefill oracle (proves NativeMxfp8Decode == TrellisPrefillMxfp8 == RoutedNativeMxfp8)
                    assert _bit_equal(out_live[:clamped], frozen_ref[:clamped]), (decode, bucket, raw_live)
                assert torch.isnan(out_live[clamped:]).all(), (decode, bucket, raw_live)

        # NULL fallback
        x_work.copy_(x_clean)
        records_live.fill_(0xA5)
        out_live.fill_(float("nan"))
        quant_live.launch(table_work, records_live, _null_i32_ptr(device), scalars=(19, 0, limit))
        gemm_live.launch(table_work, payload, scales, records_live, out_live, _null_i32_ptr(device), scalars=(19, 0, limit))
        torch.cuda.synchronize()
        assert _bit_equal(out_live[:19], frozen_ref[:19])
        assert torch.isnan(out_live[19:]).all()
        assert (records_live[record_bytes(19, k):] == 0xA5).all()

        # Frozen CUDA graph capture & replay at bucket=128 (and 300)
        for g_bucket in (128, max_bucket):
            graph = torch.cuda.CUDAGraph()
            d_live.fill_(16)
            x_work.copy_(x_clean)
            with torch.cuda.graph(graph):
                quant_live.launch(table_work, records_live, d_live, scalars=(g_bucket, 0, limit))
                gemm_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(g_bucket, 0, limit))
            alloc_before = torch.cuda.memory_allocated()
            for raw_live in (0, 1, 5, 16, 17, 32, 33, 64, 96, g_bucket, -3, g_bucket + 21):
                clamped = max(0, min(raw_live, g_bucket))
                x_work.copy_(x_clean)
                if clamped < g_bucket:
                    x_work[clamped:g_bucket].fill_(float("nan"))
                records_live.fill_(0xA5)
                out_live.fill_(float("nan"))
                d_live.fill_(raw_live)
                graph.replay()
                torch.cuda.synchronize()
                used_rec = record_bytes(clamped, k) if clamped > 0 else 0
                assert (records_live[used_rec:] == 0xA5).all(), (g_bucket, raw_live)
                if clamped > 0:
                    assert _bit_equal(out_live[:clamped], frozen_ref[:clamped]), (g_bucket, raw_live)
                assert torch.isnan(out_live[clamped:]).all(), (g_bucket, raw_live)
            assert torch.cuda.memory_allocated() == alloc_before


def test_dense_mxfp8_trellis_f16_live_rows_gpu():
    """Cover TrellisMxfp8Quant(f16, rotation_id>0) + TrellisPrefillMxfp8(encoding='trellis') live path."""
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.dense_mxfp8 import (
        compile_dense_mxfp8_aot,
        compile_dense_mxfp8_quant_aot,
        record_bytes,
    )

    k, n, bucket = 2048, 256, 128
    rot_id = 2
    gen = torch.Generator(device=device).manual_seed(37107)
    x_rots = [torch.randn((bucket, k), generator=gen, device=device, dtype=torch.float16) for _ in range(4)]
    x_clean = x_rots[rot_id].clone()
    x_work = x_clean.clone()
    ptrs_clean = [t.data_ptr() for t in x_rots]
    ptrs_work = list(ptrs_clean)
    ptrs_work[rot_id] = x_work.data_ptr()
    table_clean = torch.tensor(ptrs_clean, dtype=torch.int64, device=device)
    table_work = torch.tensor(ptrs_work, dtype=torch.int64, device=device)

    payload = torch.randint(0, 256, (k * n // 2,), generator=gen, dtype=torch.uint8, device=device)
    scales = (torch.rand((k // 128,), generator=gen, device=device) * 0.5 + 0.25).to(torch.float16)

    quant_base = compile_dense_mxfp8_quant_aot(input_features=k, input_dtype="f16", rotation_count=4, live_rows=False)
    quant_live = compile_dense_mxfp8_quant_aot(input_features=k, input_dtype="f16", rotation_count=4, live_rows=True)
    gemm_base = compile_dense_mxfp8_aot(
        input_features=k, output_features=n, encoding="trellis", sharded_side=1,
        input_dtype="f16", rotation_count=4, decode=False, live_rows=False,
    )
    gemm_live = compile_dense_mxfp8_aot(
        input_features=k, output_features=n, encoding="trellis", sharded_side=1,
        input_dtype="f16", rotation_count=4, decode=False, live_rows=True,
    )

    records_ref = torch.empty(record_bytes(bucket, k), dtype=torch.uint8, device=device)
    records_live = torch.empty(record_bytes(bucket, k), dtype=torch.uint8, device=device)
    out_ref = torch.empty((bucket, n), dtype=torch.float32, device=device)
    out_live = torch.empty((bucket, n), dtype=torch.float32, device=device)
    d_live = _live_scalar(1, device)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    quant_base.launch(table_clean, records_ref, scalars=(bucket, rot_id, limit))
    gemm_base.launch(table_clean, payload, scales, records_ref, out_ref, scalars=(bucket, rot_id, limit))
    quant_live.launch(table_work, records_live, d_live, scalars=(bucket, rot_id, limit))
    gemm_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(bucket, rot_id, limit))
    torch.cuda.synchronize()
    frozen_ref = out_ref.clone()

    with kernel_resolution_guard("dense_mxfp8_trellis_f16_live"):
        graph = torch.cuda.CUDAGraph()
        d_live.fill_(16)
        x_work.copy_(x_clean)
        with torch.cuda.graph(graph):
            quant_live.launch(table_work, records_live, d_live, scalars=(bucket, rot_id, limit))
            gemm_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(bucket, rot_id, limit))
        alloc_before = torch.cuda.memory_allocated()
        for raw_live in (0, 1, 7, 16, 33, 64, 96, bucket, -2, bucket + 15):
            clamped = max(0, min(raw_live, bucket))
            x_work.copy_(x_clean)
            if clamped < bucket:
                x_work[clamped:].fill_(float("nan"))
            records_live.fill_(0xA5)
            out_live.fill_(float("nan"))
            d_live.fill_(raw_live)
            graph.replay()
            torch.cuda.synchronize()
            used_rec = record_bytes(clamped, k) if clamped > 0 else 0
            assert (records_live[used_rec:] == 0xA5).all(), raw_live
            if clamped > 0:
                assert _bit_equal(out_live[:clamped], frozen_ref[:clamped]), raw_live
            assert torch.isnan(out_live[clamped:]).all(), raw_live
        assert torch.cuda.memory_allocated() == alloc_before


# ---------------------------------------------------------------------------
# GPU Test 7: Review #921 R1 #2 — minimax_index_decode with max_pages=8_388_481 (>65535 tiles)
# ---------------------------------------------------------------------------

def test_minimax_index_decode_live_large_max_pages_gpu():
    """Verify clear_pages_live succeeds on GPU at max_pages=8_388_481 (65,536 page tiles, past CUDA's 65,535 grid.z cap)."""
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax_indexer import _layout, compile_minimax_index_aot

    heads = 2
    max_rows = 2
    max_pages = 8_388_481  # (max_pages + 127) // 128 == 65_536 > 65_535
    live_table_pages = 16
    stride = live_table_pages + 2
    pool_pages = 32
    _, offsets, _ = _layout(max_rows, max_pages, "decode", heads)

    gen = torch.Generator(device=device).manual_seed(37108)
    cache = torch.empty((pool_pages, 8448), dtype=torch.uint8, device=device)
    keys = (torch.rand((pool_pages, 64, 128), generator=gen, device=device) * 4 - 2).to(torch.float8_e4m3fn)
    scales = torch.rand((pool_pages, 64), generator=gen, device=device) + 0.5
    cache[:, :8192] = keys.view(torch.uint8).reshape(pool_pages, 8192)
    cache[:, 8192:] = scales.view(torch.uint8).reshape(pool_pages, 256)

    q_clean = (torch.rand((max_rows, heads, 128), generator=gen, device=device) * 4 - 2).to(torch.float8_e4m3fn)
    qs_clean = torch.rand((max_rows, heads), generator=gen, device=device) + 0.5
    lengths_clean = torch.tensor([live_table_pages * 64 - 17, live_table_pages * 64 - 129], dtype=torch.int32, device=device)
    table_clean = torch.full((max_rows, stride), -1, dtype=torch.int32, device=device)
    table_clean[0, :live_table_pages] = torch.arange(live_table_pages, dtype=torch.int32, device=device)
    table_clean[1, : live_table_pages - 2] = torch.arange(live_table_pages, 2 * live_table_pages - 2, dtype=torch.int32, device=device)

    prog_live = compile_minimax_index_aot(max_rows=max_rows, max_pages=max_pages, mode="decode", heads=heads, live_rows=True)
    prog_base = compile_minimax_index_aot(max_rows=max_rows, max_pages=max_pages, mode="decode", heads=heads, live_rows=False)

    q_work, qs_work = q_clean.clone(), qs_clean.clone()
    table_work, lengths_work = table_clean.clone(), lengths_clean.clone()
    out_live = torch.full((heads, max_rows, 16), -77, dtype=torch.int32, device=device)
    out_ref = torch.full((heads, max_rows, 16), -77, dtype=torch.int32, device=device)
    scr_live = torch.empty(prog_live.scratch_bytes(max_rows)["scratch"], dtype=torch.uint8, device=device)
    scr_ref = torch.empty(prog_base.scratch_bytes(max_rows)["scratch"], dtype=torch.uint8, device=device)
    d_live = _live_scalar(1, device)

    # Slice covering the per-row pages buffer inside scratch: [max_rows, heads, max_pages] float32.
    pages_off = offsets["pages"]
    pages_bytes = max_rows * heads * max_pages * 4
    pages_view = scr_live[pages_off : pages_off + pages_bytes].view(torch.float32).reshape(max_rows, heads, max_pages)

    # Warmup before guard
    prog_base.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref, scr_ref,
                     scalars=(max_rows, live_table_pages, stride, pool_pages))
    prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live, d_live,
                     scalars=(max_rows, live_table_pages, stride, pool_pages))
    torch.cuda.synchronize()

    with kernel_resolution_guard("minimax_index_decode_large_max_pages_live"):
        for run_bucket in (1, 2):
            for raw_live in dict.fromkeys((0, 1, run_bucket, -3, run_bucket + 4)):
                clamped = max(0, min(raw_live, run_bucket))
                q_work.copy_(q_clean)
                qs_work.copy_(qs_clean)
                table_work.copy_(table_clean)
                lengths_work.copy_(lengths_clean)
                if clamped < run_bucket:
                    qs_work[clamped:run_bucket].fill_(float("nan"))
                    table_work[clamped:run_bucket].fill_(999999999)
                    lengths_work[clamped:run_bucket].fill_(999999999)
                out_live.fill_(-77)
                pages_view.fill_(123.5)
                d_live.fill_(raw_live)
                prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live, d_live,
                                 scalars=(run_bucket, live_table_pages, stride, pool_pages))
                if clamped > 0:
                    out_ref.fill_(-77)
                    prog_base.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref, scr_ref,
                                     scalars=(clamped, live_table_pages, stride, pool_pages))
                    torch.cuda.synchronize()
                    assert torch.equal(out_live[:, :clamped, :], out_ref[:, :clamped, :]), (run_bucket, raw_live)
                    # Verify clear_pages_live cleared the far tail of active rows (past page 65_535 * 128).
                    assert torch.isneginf(pages_view[:clamped, :, -1]).all(), (run_bucket, raw_live)
                    assert torch.isneginf(pages_view[:clamped, :, 8_388_480]).all(), (run_bucket, raw_live)
                else:
                    torch.cuda.synchronize()
                assert (out_live[:, clamped:, :] == -77).all(), (run_bucket, raw_live)
                # Padded rows' page scratch must remain completely untouched by clear_pages_live.
                if clamped < max_rows:
                    assert (pages_view[clamped:, :, 0] == 123.5).all(), (run_bucket, raw_live)
                    assert (pages_view[clamped:, :, -1] == 123.5).all(), (run_bucket, raw_live)

        # NULL fallback
        q_work.copy_(q_clean)
        qs_work.copy_(qs_clean)
        table_work.copy_(table_clean)
        lengths_work.copy_(lengths_clean)
        out_live.fill_(-77)
        out_ref.fill_(-77)
        prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live,
                         _null_i32_ptr(device), scalars=(max_rows, live_table_pages, stride, pool_pages))
        prog_base.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref, scr_ref,
                         scalars=(max_rows, live_table_pages, stride, pool_pages))
        torch.cuda.synchronize()
        assert torch.equal(out_live, out_ref)

        # Frozen CUDA graph capture & replay at bucket=2, max_pages=8_388_481
        graph = torch.cuda.CUDAGraph()
        d_live.fill_(1)
        with torch.cuda.graph(graph):
            prog_live.launch(q_work.view(torch.uint8), qs_work, cache, table_work, lengths_work, out_live, scr_live, d_live,
                             scalars=(max_rows, live_table_pages, stride, pool_pages))
        alloc_before = torch.cuda.memory_allocated()
        for raw_live in (0, 1, 2, -2, 7):
            clamped = max(0, min(raw_live, max_rows))
            q_work.copy_(q_clean)
            qs_work.copy_(qs_clean)
            table_work.copy_(table_clean)
            lengths_work.copy_(lengths_clean)
            if clamped < max_rows:
                qs_work[clamped:].fill_(float("nan"))
                table_work[clamped:].fill_(999999999)
                lengths_work[clamped:].fill_(999999999)
            out_live.fill_(-77)
            pages_view.fill_(123.5)
            d_live.fill_(raw_live)
            graph.replay()
            if clamped > 0:
                out_ref.fill_(-77)
                prog_base.launch(q_clean.view(torch.uint8), qs_clean, cache, table_clean, lengths_clean, out_ref, scr_ref,
                                 scalars=(clamped, live_table_pages, stride, pool_pages))
                torch.cuda.synchronize()
                assert torch.equal(out_live[:, :clamped, :], out_ref[:, :clamped, :]), raw_live
            else:
                torch.cuda.synchronize()
            assert (out_live[:, clamped:, :] == -77).all(), raw_live
            if clamped < max_rows:
                assert (pages_view[clamped:, :, 0] == 123.5).all(), raw_live
                assert (pages_view[clamped:, :, -1] == 123.5).all(), raw_live
        assert torch.cuda.memory_allocated() == alloc_before


# ---------------------------------------------------------------------------
# GPU Test 8: Review #921 R1 #1 — dense_mxfp8 decode='auto' active-row device routing
# ---------------------------------------------------------------------------

class _DenseMxfp8DecodeGuardOnly:
    def __init__(self, inner, limit):
        self.inner = inner
        self.limit = limit

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 scales: cute.Pointer, records: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, rotation_id: Int32,
                 cta_limit: Int32, stream: cuda_drv.CUstream):
        self.inner._launch(rotated_inputs, payload, scales, records, output,
                           rows, rotation_id, cta_limit, stream,
                           live_rows_ptr=live_rows_ptr, live_rows_max=Int32(self.limit))


class _DenseMxfp8PrefillGuardOnly:
    def __init__(self, inner, low):
        self.inner = inner
        self.low = low

    @cute.jit
    def __call__(self, rotated_inputs: cute.Pointer, payload: cute.Pointer,
                 scales: cute.Pointer, records: cute.Pointer, output: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, rotation_id: Int32,
                 cta_limit: Int32, stream: cuda_drv.CUstream):
        self.inner._launch(rotated_inputs, payload, scales, records, output,
                           rows, rotation_id, cta_limit, stream,
                           live_rows_ptr=live_rows_ptr, live_rows_min=Int32(self.low))


@pytest.mark.parametrize("k,n,side,cutoff", ((3072, 6144, 2, 32), (6144, 512, 1, 64)))
def test_dense_mxfp8_auto_live_device_cutoff_routing_and_graph_gpu(k: int, n: int, side: int, cutoff: int):
    """Non-vacuous GPU proof of RoutedNativeMxfp8 active-row device guards (split_decode <= cutoff, prefill > cutoff)."""
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.dense_mxfp8 import NativeMxfp8Decode, TrellisPrefillMxfp8
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x.integration.cuteafd.dense_mxfp8 import (
        NATIVE_DECODE_ROWS,
        RoutedNativeMxfp8,
        _DenseMxfp8Live,
        compile_dense_mxfp8_quant_aot,
        geometry,
        record_bytes,
    )

    assert NATIVE_DECODE_ROWS[(k, n)] == cutoff
    g = geometry(k, n, encoding="mxfp8", sharded_side=side, input_dtype="bf16", rotation_count=1)
    base_ops = (
        Operand("rotated_inputs", torch.int64, "[1]"),
        Operand("payload", torch.uint8, f"[{k * n}]"),
        Operand("scales", torch.uint8, f"[{n * k // 32}]"),
        Operand("records", torch.uint8, "[record_bytes]"),
        Operand("output", torch.float32, f"[rows,{n}]", "out"),
    )
    live_ops = with_live_rows(base_ops, True)
    scalars = (Scalar("rows"), Scalar("rotation_id"), Scalar("cta_limit"))

    # Compile active-cutoff RoutedNativeMxfp8 directly (bypasses SM121's decode_rows=0 override so
    # SM120's live cutoff routing is executed and sanitizer-checked on SM121 GPU hardware).
    routed_base_core = RoutedNativeMxfp8(g)
    routed_live_core = RoutedNativeMxfp8(g)
    assert routed_base_core.decode_rows == cutoff and routed_live_core.decode_rows == cutoff

    prog_decode_guard = compile_program(
        _DenseMxfp8DecodeGuardOnly(NativeMxfp8Decode(g), cutoff),
        name="dense_mxfp8_test_decode_guard",
        operands=live_ops,
        scalars=scalars,
        key=("test_decode_guard", *g.values(), cutoff),
        geometry={**g, "live_rows": True},
    )
    prog_prefill_guard = compile_program(
        _DenseMxfp8PrefillGuardOnly(TrellisPrefillMxfp8(g), cutoff + 1),
        name="dense_mxfp8_test_prefill_guard",
        operands=live_ops,
        scalars=scalars,
        key=("test_prefill_guard", *g.values(), cutoff + 1),
        geometry={**g, "live_rows": True},
    )
    prog_routed_base = compile_program(
        routed_base_core,
        name="dense_mxfp8_test_routed_base",
        operands=base_ops,
        scalars=scalars,
        key=("test_routed_active_base", *g.values(), cutoff),
        geometry=g,
    )
    prog_routed_live = compile_program(
        _DenseMxfp8Live(routed_live_core),
        name="dense_mxfp8_test_routed_live",
        operands=live_ops,
        scalars=scalars,
        key=("test_routed_active_live", *g.values(), cutoff),
        geometry={**g, "live_rows": True},
    )
    quant_base = compile_dense_mxfp8_quant_aot(input_features=k, input_dtype="bf16", rotation_count=1, live_rows=False)
    quant_live = compile_dense_mxfp8_quant_aot(input_features=k, input_dtype="bf16", rotation_count=1, live_rows=True)

    max_bucket = 300
    gen = torch.Generator(device=device).manual_seed(37109 + side * 13 + cutoff)
    x_clean = torch.randn((max_bucket, k), generator=gen, device=device).bfloat16()
    x_work = x_clean.clone()
    table_clean = torch.tensor([x_clean.data_ptr()], dtype=torch.int64, device=device)
    table_work = torch.tensor([x_work.data_ptr()], dtype=torch.int64, device=device)

    weight_values = torch.randn((n, k), generator=gen, device=device).to(torch.float8_e4m3fn)
    weight_scales = torch.randint(118, 125, (n, k // 32), generator=gen, dtype=torch.uint8, device=device)
    payload = weight_values.view(torch.uint8)
    scales = weight_scales
    if side == 2:
        payload = payload.reshape(n, k // 128, 128).permute(1, 0, 2).contiguous()
        scales = scales.reshape(n, k // 128, 4).permute(1, 0, 2).contiguous()

    records_ref = torch.empty(record_bytes(max_bucket, k), dtype=torch.uint8, device=device)
    records_live = torch.empty(record_bytes(max_bucket, k), dtype=torch.uint8, device=device)
    out_ref = torch.empty((max_bucket, n), dtype=torch.float32, device=device)
    out_live = torch.empty((max_bucket, n), dtype=torch.float32, device=device)
    d_live = _live_scalar(1, device)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    # Warmup all compiled programs before freezing kernel resolution.
    quant_base.launch(table_clean, records_ref, scalars=(max_bucket, 0, limit))
    prog_routed_base.launch(table_clean, payload, scales, records_ref, out_ref, scalars=(max_bucket, 0, limit))
    quant_live.launch(table_work, records_live, d_live, scalars=(max_bucket, 0, limit))
    prog_decode_guard.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(96, 0, limit))
    prog_prefill_guard.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(96, 0, limit))
    prog_routed_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(96, 0, limit))
    torch.cuda.synchronize()
    frozen_ref = out_ref.clone()

    def _graph_node_count(graph: torch.cuda.CUDAGraph) -> int:
        err, _, n_nodes = cuda_drv.cuGraphGetNodes(graph.raw_cuda_graph(), 0)
        assert err == cuda_drv.CUresult.CUDA_SUCCESS, err
        return int(n_nodes)

    with kernel_resolution_guard(f"dense_mxfp8_auto_cutoff_{k}_{n}_s{side}_c{cutoff}"):
        # Part 1: Non-vacuous disjoint guard proof at bucket=96 (> cutoff).
        guard_bucket = 96
        for raw_live in (-5, 0, 1, 16, cutoff, cutoff + 1, 80, guard_bucket, guard_bucket + 20):
            clamped = max(0, min(raw_live, guard_bucket))
            x_work.copy_(x_clean)
            if clamped < guard_bucket:
                x_work[clamped:guard_bucket].fill_(float("nan"))
            records_live.fill_(0xA5)
            d_live.fill_(raw_live)
            quant_live.launch(table_work, records_live, d_live, scalars=(guard_bucket, 0, limit))

            # split_decode(live_rows_max=cutoff) must run ONLY when 1 <= clamped <= cutoff.
            out_live.fill_(float("nan"))
            prog_decode_guard.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(guard_bucket, 0, limit))
            torch.cuda.synchronize()
            if 1 <= clamped <= cutoff:
                assert _bit_equal(out_live[:clamped], frozen_ref[:clamped]), ("decode_guard", raw_live)
                assert torch.isnan(out_live[clamped:]).all(), ("decode_guard_tail", raw_live)
            else:
                assert torch.isnan(out_live).all(), ("decode_guard_must_exit", raw_live)

            # prefill(live_rows_min=cutoff+1) must run ONLY when clamped >= cutoff + 1.
            out_live.fill_(float("nan"))
            prog_prefill_guard.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(guard_bucket, 0, limit))
            torch.cuda.synchronize()
            if clamped >= cutoff + 1:
                assert _bit_equal(out_live[:clamped], frozen_ref[:clamped]), ("prefill_guard", raw_live)
                assert torch.isnan(out_live[clamped:]).all(), ("prefill_guard_tail", raw_live)
            else:
                assert torch.isnan(out_live).all(), ("prefill_guard_must_exit", raw_live)

        # NULL fallback at bucket=96 (> cutoff): eff_rows=96 > cutoff -> decode exits, prefill executes.
        x_work.copy_(x_clean)
        quant_live.launch(table_work, records_live, _null_i32_ptr(device), scalars=(guard_bucket, 0, limit))
        out_live.fill_(float("nan"))
        prog_decode_guard.launch(table_work, payload, scales, records_live, out_live, _null_i32_ptr(device), scalars=(guard_bucket, 0, limit))
        torch.cuda.synchronize()
        assert torch.isnan(out_live).all(), "decode_guard must exit on NULL when bucket > cutoff"
        prog_prefill_guard.launch(table_work, payload, scales, records_live, out_live, _null_i32_ptr(device), scalars=(guard_bucket, 0, limit))
        torch.cuda.synchronize()
        assert _bit_equal(out_live[:guard_bucket], frozen_ref[:guard_bucket])
        assert torch.isnan(out_live[guard_bucket:]).all()

        # Part 2: Combined RoutedNativeMxfp8 eager + non-live RoutedNativeMxfp8 bitwise parity.
        for bucket in (16, cutoff, cutoff + 1, 96, max_bucket):
            test_lives = [0, 1, 16, cutoff, cutoff + 1, 80, bucket, -4, bucket + 15]
            for raw_live in dict.fromkeys(test_lives):
                clamped = max(0, min(raw_live, bucket))
                x_work.copy_(x_clean)
                if clamped < bucket:
                    x_work[clamped:bucket].fill_(float("nan"))
                records_live.fill_(0xA5)
                out_live.fill_(float("nan"))
                d_live.fill_(raw_live)
                quant_live.launch(table_work, records_live, d_live, scalars=(bucket, 0, limit))
                prog_routed_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(bucket, 0, limit))
                if clamped > 0:
                    out_ref.fill_(float("nan"))
                    quant_base.launch(table_clean, records_ref, scalars=(clamped, 0, limit))
                    prog_routed_base.launch(table_clean, payload, scales, records_ref, out_ref, scalars=(clamped, 0, limit))
                    torch.cuda.synchronize()
                    assert _bit_equal(out_live[:clamped], out_ref[:clamped]), (bucket, raw_live)
                else:
                    torch.cuda.synchronize()
                used_rec = record_bytes(clamped, k) if clamped > 0 else 0
                assert (records_live[used_rec:] == 0xA5).all(), (bucket, raw_live)
                assert torch.isnan(out_live[clamped:]).all(), (bucket, raw_live)

        # Part 3: Frozen CUDA graph node counts & replay across bucket <= cutoff (1 GEMM node) vs bucket > cutoff (2 GEMM nodes).
        for g_bucket, expected_gemm_nodes in ((cutoff, 1), (96, 2), (max_bucket, 2)):
            graph_gemm_only = torch.cuda.CUDAGraph(keep_graph=True)
            d_live.fill_(16)
            with torch.cuda.graph(graph_gemm_only):
                prog_routed_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(g_bucket, 0, limit))
            assert _graph_node_count(graph_gemm_only) == expected_gemm_nodes, (g_bucket, expected_gemm_nodes)

            graph = torch.cuda.CUDAGraph(keep_graph=True)
            x_work.copy_(x_clean)
            with torch.cuda.graph(graph):
                quant_live.launch(table_work, records_live, d_live, scalars=(g_bucket, 0, limit))
                prog_routed_live.launch(table_work, payload, scales, records_live, out_live, d_live, scalars=(g_bucket, 0, limit))
            assert _graph_node_count(graph) == 1 + expected_gemm_nodes
            alloc_before = torch.cuda.memory_allocated()
            for raw_live in (0, 1, 16, cutoff, cutoff + 1, 80, g_bucket, -2, g_bucket + 17):
                clamped = max(0, min(raw_live, g_bucket))
                x_work.copy_(x_clean)
                if clamped < g_bucket:
                    x_work[clamped:g_bucket].fill_(float("nan"))
                records_live.fill_(0xA5)
                out_live.fill_(float("nan"))
                d_live.fill_(raw_live)
                graph.replay()
                if clamped > 0:
                    out_ref.fill_(float("nan"))
                    quant_base.launch(table_clean, records_ref, scalars=(clamped, 0, limit))
                    prog_routed_base.launch(table_clean, payload, scales, records_ref, out_ref, scalars=(clamped, 0, limit))
                    torch.cuda.synchronize()
                    assert _bit_equal(out_live[:clamped], out_ref[:clamped]), (g_bucket, raw_live)
                else:
                    torch.cuda.synchronize()
                used_rec = record_bytes(clamped, k) if clamped > 0 else 0
                assert (records_live[used_rec:] == 0xA5).all(), (g_bucket, raw_live)
                assert torch.isnan(out_live[clamped:]).all(), (g_bucket, raw_live)
            assert torch.cuda.memory_allocated() == alloc_before

