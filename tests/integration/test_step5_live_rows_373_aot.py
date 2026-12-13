"""CPU offline AOT + SM12x GPU verification for #373 Step-5 & Muse Spark *d_live_rows decode kernels.

Covers all 18 Step-5 and Muse Spark AOT compilers across 7 modules:
Step-5 (8 compilers: 7 live-capable + 1 fail-closed):
- ``b12x.integration.cuteafd.region_attention`` (3 compilers: region_compress, region_scores, selected_gqa)
- ``b12x.integration.cuteafd.region_selection`` (2 compilers: region_selection, sliding_positions)
- ``b12x.integration.cuteafd.cache_transactions`` (2 compilers: sliding_commit, region_commit)
- ``b12x.integration.cuteafd.rope`` (1 compiler: rope_tables — load-time only, fails closed)

Muse Spark (10 compilers: 9 decode live-capable + prefill fail-closed):
- ``b12x.integration.cuteafd.muse`` (7 compilers: router, softcap, residual_gate, route_select,
  norm[7 ops], qk_norm_rope[swa/full x all KV formats], attention_output)
- ``b12x.integration.cuteafd.muse_tp`` (1 compiler: tp_combine[bf16/nvfp4/fp8])
- ``b12x.integration.cuteafd._muse_attention`` (2 compilers: attention[decode live, prefill fail-closed;
  full/swa x unsplit/split-K x all KV formats], swa_commit[bf16/fp8/i8])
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
BASELINE_COMMIT = "a58cf8c9edfbaba08ebcee14e08ca451f396542c"
# Changed on purpose after the baseline: the scorer's launch follows the visible regions (#760).
BASELINE_CHANGED = ("step5_region_scores_",)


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
        timeout=1800,
    )


_CPU_AOT_CASES_SNIPPET = r"""
from b12x.integration.cuteafd._muse_attention import (
    compile_attention_aot,
    compile_swa_commit_aot,
)
from b12x.integration.cuteafd.cache_transactions import (
    compile_region_commit_aot,
    compile_sliding_commit_aot,
)
from b12x.integration.cuteafd.muse import (
    NORMS,
    compile_attention_output_aot,
    compile_norm_aot,
    compile_qk_norm_rope_aot,
    compile_residual_gate_aot,
    compile_route_select_aot,
    compile_router_aot,
    compile_softcap_aot,
)
from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
from b12x.integration.cuteafd.region_attention import (
    compile_region_compress_aot,
    compile_region_scores_aot,
    compile_selected_gqa_aot,
)
from b12x.integration.cuteafd.region_selection import (
    compile_region_selection_aot,
    compile_sliding_positions_aot,
)
from b12x.integration.cuteafd.rope import compile_rope_tables_aot


def build_cases(include_live: bool):
    def kw(live):
        return {"live_rows": live} if include_live else {}

    cases = [
        # Step-5: region_attention.py
        ("step5_region_compress", lambda live: compile_region_compress_aot(**kw(live))),
        ("step5_region_scores_g2", lambda live: compile_region_scores_aot(groups=2, capacity=1031, **kw(live))),
        ("step5_region_scores_g4", lambda live: compile_region_scores_aot(groups=4, capacity=1031, **kw(live))),
        # Step-5: region_selection.py
        ("step5_region_selection_g2", lambda live: compile_region_selection_aot(groups=2, capacity=1031, **kw(live))),
        ("step5_region_selection_g4", lambda live: compile_region_selection_aot(groups=4, capacity=1031, **kw(live))),
        ("step5_sliding_positions", lambda live: compile_sliding_positions_aot(**kw(live))),
        # Step-5: cache_transactions.py
        ("step5_sliding_commit_h2", lambda live: compile_sliding_commit_aot(kv_heads=2, **kw(live))),
        ("step5_sliding_commit_h4", lambda live: compile_sliding_commit_aot(kv_heads=4, **kw(live))),
        ("step5_region_commit", lambda live: compile_region_commit_aot(max_staged_regions=9, capacity=1031, **kw(live))),
    ]
    for heads, kv_heads in ((32, 2), (64, 4)):
        for kv_fmt in ("bf16", "fp8", "i8"):
            cases.append((
                f"step5_swa_h{heads}_{kv_fmt}",
                lambda live, h=heads, kv=kv_heads, f=kv_fmt: compile_selected_gqa_aot(
                    query_heads=h, kv_heads=kv, selection_width=512, selection_groups=1, kv_format=f, **kw(live)
                ),
            ))
        for kv_fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
            tag = kv_fmt.replace(":", "_")
            cases.append((
                f"step5_csa_h{heads}_{tag}",
                lambda live, h=heads, kv=kv_heads, f=kv_fmt: compile_selected_gqa_aot(
                    query_heads=h, kv_heads=kv, kv_format=f, **kw(live)
                ),
            ))

    # Muse Spark: muse.py
    cases.extend([
        ("muse_router_multiband", lambda live: compile_router_aot(**kw(live))),
        ("muse_router_scalar_tiled", lambda live: compile_router_aot(scalar_max_rows=8, **kw(live))),
        ("muse_softcap", lambda live: compile_softcap_aot(**kw(live))),
        ("muse_residual_gate", lambda live: compile_residual_gate_aot(**kw(live))),
        ("muse_route_select", lambda live: compile_route_select_aot(**kw(live))),
        ("muse_attention_output_h64", lambda live: compile_attention_output_aot(heads=64, **kw(live))),
        ("muse_attention_output_h128", lambda live: compile_attention_output_aot(heads=128, **kw(live))),
    ])
    for op in NORMS:
        cases.append((f"muse_{op}", lambda live, o=op: compile_norm_aot(op=o, **kw(live))))
    for kv_fmt in ("bf16", "fp8", "i8"):
        cases.append((
            f"muse_qk_swa_h128_{kv_fmt}",
            lambda live, f=kv_fmt: compile_qk_norm_rope_aot(heads=128, kind="swa", kv_cache=f, **kw(live)),
        ))
    for kv_fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
        tag = kv_fmt.replace(":", "_")
        cases.append((
            f"muse_qk_full_h128_{tag}",
            lambda live, f=kv_fmt: compile_qk_norm_rope_aot(heads=128, kind="full", kv_cache=f, **kw(live)),
        ))
    cases.extend([
        ("muse_qk_swa_h64_bf16", lambda live: compile_qk_norm_rope_aot(heads=64, kind="swa", kv_cache="bf16", **kw(live))),
        ("muse_qk_full_h64_fp8", lambda live: compile_qk_norm_rope_aot(heads=64, kind="full", kv_cache="fp8", **kw(live))),
    ])

    # Muse Spark: muse_tp.py
    for fmt in ("bf16", "nvfp4", "fp8"):
        cases.append((f"muse_tp_combine_{fmt}", lambda live, f=fmt: compile_tp_combine_aot(format=f, **kw(live))))

    # Muse Spark: _muse_attention.py (decode unsplit + split-K + swa_commit)
    ring_rows = 2176
    for kv_fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
        tag = kv_fmt.replace(":", "_")
        cases.append((
            f"muse_attn_full_decode_h128_{tag}",
            lambda live, f=kv_fmt: compile_attention_aot(
                heads=128, kind="full", route="decode", ring_rows=ring_rows, kv_cache=f, **kw(live)
            ),
        ))
    for kv_fmt in ("bf16", "i8"):
        cases.append((
            f"muse_attn_full_decode_h128_{kv_fmt}_split",
            lambda live, f=kv_fmt: compile_attention_aot(
                heads=128, kind="full", route="decode", ring_rows=ring_rows, kv_cache=f,
                max_splits=32, split_chunk=1024, **kw(live)
            ),
        ))
    cases.append((
        "muse_attn_full_decode_h64_bf16_split",
        lambda live: compile_attention_aot(
            heads=64, kind="full", route="decode", ring_rows=ring_rows, kv_cache="bf16",
            max_splits=32, split_chunk=1024, **kw(live)
        ),
    ))
    for kv_fmt in ("bf16", "fp8", "i8"):
        cases.append((
            f"muse_attn_swa_decode_h128_{kv_fmt}",
            lambda live, f=kv_fmt: compile_attention_aot(
                heads=128, kind="swa", route="decode", ring_rows=ring_rows, kv_cache=f, **kw(live)
            ),
        ))
    for kv_fmt in ("bf16", "i8"):
        cases.append((
            f"muse_attn_swa_decode_h128_{kv_fmt}_split",
            lambda live, f=kv_fmt: compile_attention_aot(
                heads=128, kind="swa", route="decode", ring_rows=ring_rows, kv_cache=f,
                max_splits=2, split_chunk=1024, **kw(live)
            ),
        ))
    cases.append((
        "muse_attn_swa_decode_h64_bf16_split",
        lambda live: compile_attention_aot(
            heads=64, kind="swa", route="decode", ring_rows=ring_rows, kv_cache="bf16",
            max_splits=2, split_chunk=1024, **kw(live)
        ),
    ))
    for kv_fmt in ("bf16", "fp8", "i8"):
        cases.append((
            f"muse_swa_commit_h128_{kv_fmt}",
            lambda live, f=kv_fmt: compile_swa_commit_aot(
                heads=128, ring_rows=ring_rows, kv_cache=f, **kw(live)
            ),
        ))
    cases.append((
        "muse_swa_commit_h64_bf16",
        lambda live: compile_swa_commit_aot(heads=64, ring_rows=ring_rows, kv_cache="bf16", **kw(live)),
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
def test_step5_muse_live_rows_aot_export_abi_zero_spill_and_warm_cache(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export for all Step-5 + Muse Spark live compilers: ABI, STACK/LOCAL, fail-closed, cold+warm cache."""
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
        assert len(live_res) == len(base_res), f"{{label}}: kernel count mismatch ({{len(live_res)}} vs {{len(base_res)}})"
        total_live_fns += len(live_res)
        base_max_stack = max(r[2] for r in base_res)
        base_max_local = max(r[4] for r in base_res)
        for tag, res in (("base", base_res), ("live", live_res)):
            for fn, reg, stack, shared, local in res:
                assert local == 0, (
                    f"{{arch}} {{label}} {{tag}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                )
                assert stack <= base_max_stack, (
                    f"{{arch}} {{label}} {{tag}} {{fn}}: STACK regression {{stack}} > base {{base_max_stack}}"
                )
        b_max_reg = max(r[1] for r in base_res)
        l_max_reg = max(r[1] for r in live_res)
        l_max_stack = max(r[2] for r in live_res)
        print(
            f"AUDIT {{arch}} {{label}}: kernels={{len(base_res)}}->{{len(live_res)}} "
            f"reg={{b_max_reg}}->{{l_max_reg}} STACK={{base_max_stack}}->{{l_max_stack}} LOCAL={{base_max_local}}->0"
        )

if {check_fail_closed!r}:
    # Load-time and prefill-only compilers must fail closed on live_rows=True.
    for desc, fn in (
        ("rope_tables plain", lambda: compile_rope_tables_aot(rotary_span=64, llama3=False, live_rows=True)),
        ("rope_tables llama3", lambda: compile_rope_tables_aot(rotary_span=192, llama3=True, live_rows=True)),
        ("muse_attn full prefill bf16", lambda: compile_attention_aot(heads=128, kind="full", route="prefill", live_rows=True)),
        ("muse_attn swa prefill bf16", lambda: compile_attention_aot(heads=128, kind="swa", route="prefill", live_rows=True)),
        ("muse_attn full prefill fp8", lambda: compile_attention_aot(heads=128, kind="full", route="prefill", kv_cache="fp8", live_rows=True)),
        ("muse_attn swa prefill i8", lambda: compile_attention_aot(heads=128, kind="swa", route="prefill", kv_cache="i8", live_rows=True)),
        (
            "muse_attn swa decode split-K >2048 CTA budget",
            lambda: compile_attention_aot(
                heads=128, kv_heads=64, kind="swa", route="decode",
                window=2048, max_splits=64, split_chunk=32, live_rows=True,
            ),
        ),
        (
            "muse_attn full decode split-K >2048 CTA budget",
            lambda: compile_attention_aot(
                heads=128, kv_heads=64, kind="full", route="decode",
                max_splits=33, split_chunk=64, live_rows=True,
            ),
        ),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{desc}} with live_rows=True did not fail closed")

    # Non-bool live_rows must fail closed across all 18 compilers.
    for bad in (1, 0, "true", None):
        for desc, fn in (
            ("region_compress", lambda b=bad: compile_region_compress_aot(live_rows=b)),
            ("region_scores", lambda b=bad: compile_region_scores_aot(groups=2, capacity=64, live_rows=b)),
            ("selected_gqa", lambda b=bad: compile_selected_gqa_aot(query_heads=32, kv_heads=2, live_rows=b)),
            ("region_selection", lambda b=bad: compile_region_selection_aot(groups=2, capacity=64, live_rows=b)),
            ("sliding_positions", lambda b=bad: compile_sliding_positions_aot(live_rows=b)),
            ("rope_tables", lambda b=bad: compile_rope_tables_aot(rotary_span=64, live_rows=b)),
            ("sliding_commit", lambda b=bad: compile_sliding_commit_aot(kv_heads=2, live_rows=b)),
            ("region_commit", lambda b=bad: compile_region_commit_aot(max_staged_regions=4, capacity=64, live_rows=b)),
            ("muse_router", lambda b=bad: compile_router_aot(live_rows=b)),
            ("muse_softcap", lambda b=bad: compile_softcap_aot(live_rows=b)),
            ("muse_residual_gate", lambda b=bad: compile_residual_gate_aot(live_rows=b)),
            ("muse_route_select", lambda b=bad: compile_route_select_aot(live_rows=b)),
            ("muse_norm", lambda b=bad: compile_norm_aot(op="input_norm", live_rows=b)),
            ("muse_qk_norm_rope", lambda b=bad: compile_qk_norm_rope_aot(heads=128, kind="swa", live_rows=b)),
            ("muse_attention_output", lambda b=bad: compile_attention_output_aot(heads=128, live_rows=b)),
            ("muse_tp_combine", lambda b=bad: compile_tp_combine_aot(format="bf16", live_rows=b)),
            ("muse_attention", lambda b=bad: compile_attention_aot(heads=128, kind="full", route="decode", live_rows=b)),
            ("muse_swa_commit", lambda b=bad: compile_swa_commit_aot(heads=128, live_rows=b)),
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
def test_muse_attention_live_split_k_cta_budget_fail_closed(tmp_path: Path, arch: str):
    """Pure-CPU check: live split-K Muse attention rejects kv_heads*max_splits > 2048 while non-live and <=2048 pass; bounded router overrides compile zero-spill."""
    out_dir = tmp_path / f"budget_{arch}"
    cache_dir = tmp_path / f"cache_{arch}"
    code = (
        "from pathlib import Path\n"
        "import torch\n"
        "from b12x._lib.aot_target import describe_target\n"
        "from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header\n"
        "from b12x.integration.cuteafd._muse_attention import compile_attention_aot\n"
        "from b12x.integration.cuteafd.muse import compile_router_aot\n"
        + _CUBIN_HELPERS_SNIPPET
        + f"""
arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

# 1. Fail closed on live split-K geometries exceeding the 2,048-CTA budget.
for desc, fn in (
    (
        "swa 64*64=4096",
        lambda: compile_attention_aot(
            heads=128, kv_heads=64, kind="swa", route="decode",
            window=2048, max_splits=64, split_chunk=32, live_rows=True,
        ),
    ),
    (
        "full 64*33=2112",
        lambda: compile_attention_aot(
            heads=128, kv_heads=64, kind="full", route="decode",
            max_splits=33, split_chunk=64, live_rows=True,
        ),
    ),
):
    try:
        fn()
    except ValueError as exc:
        assert "2048" in str(exc), (desc, str(exc))
    else:
        raise AssertionError(f"{{desc}} did not fail closed")

with exportable_compilation():
    # 2. Non-live SWA 64*64=4096 stays unchanged and compiles cleanly.
    swa_nonlive = compile_attention_aot(
        heads=128, kv_heads=64, kind="swa", route="decode",
        window=2048, max_splits=64, split_chunk=32, live_rows=False,
    )
    swa_nonlive.export_to_c(str(out_dir), "swa_nonlive_4096", "swa_nonlive_4096")
    validate_exported_header(swa_nonlive, out_dir / "swa_nonlive_4096.h", "swa_nonlive_4096")

    # 3. Exact boundary kv_heads * max_splits == 2048 compiles cleanly with STACK=0, LOCAL=0.
    for sym, prog in (
        (
            "swa_live_2048",
            compile_attention_aot(
                heads=128, kv_heads=64, kind="swa", route="decode",
                window=2048, max_splits=64, split_chunk=64, live_rows=True,
            ),
        ),
        (
            "full_live_2048",
            compile_attention_aot(
                heads=128, kv_heads=64, kind="full", route="decode",
                max_splits=32, split_chunk=64, live_rows=True,
            ),
        ),
        (
            "router_rpw1_live",
            compile_router_aot(rows_per_warp=1, live_rows=True),
        ),
        (
            "router_scalar1024_live",
            compile_router_aot(scalar_max_rows=1024, live_rows=True),
        ),
    ):
        prog.export_to_c(str(out_dir), sym, sym)
        validate_exported_header(prog, out_dir / f"{{sym}}.h", sym)
        res, _ = audit_object_res_usage(out_dir / f"{{sym}}.o", cubin_dir)
        for fn_name, reg, stack, shared, local in res:
            assert stack == 0 and local == 0, (
                f"{{arch}} {{sym}} {{fn_name}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )
            print(f"AUDIT {{arch}} {{sym}} {{fn_name}}: REG={{reg}} STACK={{stack}} LOCAL={{local}}")

assert not torch.cuda.is_initialized()
print("OK")
"""
    )
    res = _run_cpu_py(
        code,
        tmp_path,
        extra_env={
            "B12X_AOT_CACHE_DIR": str(cache_dir),
            "CUTE_DSL_CACHE_DIR": str(cache_dir / "cute_dsl"),
        },
    )
    assert res.returncode == 0, f"BUDGET failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_non_live_aot_byte_exact_vs_baseline(tmp_path: Path, arch: str):
    """Verify live_rows=False produces byte-identical .h and embedded .cubin vs BASELINE_COMMIT."""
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

    def export_code(out_dir: Path, tree: Path) -> str:
        return (
            "from pathlib import Path\n"
            "import b12x\n"
            f"assert Path(b12x.__file__).is_relative_to({str(tree)!r}), b12x.__file__\n"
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
    # Also verify fail-closed load-time and prefill compilers stay byte-identical.
    for sym, prog in (
        ("rope_s64_plain_nonlive", compile_rope_tables_aot(rotary_span=64, llama3=False)),
        ("rope_s192_llama3_nonlive", compile_rope_tables_aot(rotary_span=192, llama3=True)),
        ("muse_attn_full_prefill_h128_bf16_nonlive", compile_attention_aot(heads=128, kind="full", route="prefill", ring_rows=2176)),
        ("muse_attn_swa_prefill_h128_bf16_nonlive", compile_attention_aot(heads=128, kind="swa", route="prefill", ring_rows=2176)),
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
        export_code(base_out, base_repo),
        tmp_path,
        extra_env={
            "PYTHONPATH": str(base_repo),
            "B12X_AOT_CACHE_DIR": str(tmp_path / f"base_cache_{arch}"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"base_cute_{arch}"),
        },
    )
    assert res_base.returncode == 0, f"BASELINE failed:\nstdout:\n{res_base.stdout}\nstderr:\n{res_base.stderr}"

    res_head = _run_cpu_py(
        export_code(head_out, ROOT),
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
    compared = [name for name in base_cubins if not name.startswith(BASELINE_CHANGED)]
    for name in compared:
        assert (head_out / name).read_bytes() == (base_out / name).read_bytes(), f"{arch} cubin drift in {name}"
    print(f"BYTE-EXACT {arch}: {len(base_headers)} headers, {len(compared)} cubins matched {BASELINE_COMMIT}")


# ---------------------------------------------------------------------------
# SM12x GPU bitwise oracle, sentinel isolation, 64-bit addressing, and graphs
# ---------------------------------------------------------------------------


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


gpu_only = pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")


def _launch_with_null_live(prog, *tensors, scalars):
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr

    assert prog.operands[-1].name == "live_rows_ptr"
    assert len(tensors) == len(prog.operands) - 1
    pointers = []
    for operand, tensor in zip(prog.operands[:-1], tensors):
        address = 16 if tensor is None else int(tensor.data_ptr())
        pointers.append(make_ptr(operand.cute_dtype, address, cute.AddressSpace.gmem, assumed_align=operand.align))
    null_live = make_ptr(prog.operands[-1].cute_dtype, 0, cute.AddressSpace.gmem, assumed_align=4)
    pointers.append(null_live)
    values = [s.value(v) for s, v in zip(prog.scalars, scalars)]
    prog.compiled(*pointers, *values, current_cuda_stream())


def _capture_and_replay(launch_fn, d_live, live_values, reset_fn, check_fn):
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard

    # Warmup outside capture.
    d_live.fill_(live_values[0])
    reset_fn()
    launch_fn()
    torch.cuda.synchronize()

    with kernel_resolution_guard("frozen live_rows CUDA graph"):
        graph = torch.cuda.CUDAGraph()
        reset_fn()
        with torch.cuda.graph(graph):
            launch_fn()
        torch.cuda.synchronize()

        for live in live_values:
            reset_fn()
            d_live.fill_(live)
            alloc_before = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_allocated()
            assert alloc_after == alloc_before, f"replay allocated {alloc_after - alloc_before} bytes"
            check_fn(live)


def _bitwise_eq(actual, expected, msg=""):
    import torch

    if actual.dtype in (torch.bfloat16, torch.float16):
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), msg
    elif actual.dtype == torch.float32:
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), msg
    elif actual.dtype == torch.float8_e4m3fn:
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), msg
    else:
        assert torch.equal(actual, expected), msg


# ---------------------------------------------------------------------------
# Step-5 GPU Tests
# ---------------------------------------------------------------------------


@gpu_only
def test_gpu_step5_region_compress_live_rows():
    import torch
    from b12x.integration.cuteafd.region_attention import compile_region_compress_aot

    torch.manual_seed(37301)
    bucket = 16
    tokens = bucket * 8
    keys = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)
    starts = torch.arange(0, tokens, 8, device="cuda", dtype=torch.int32)
    counts = torch.full((bucket,), 8, device="cuda", dtype=torch.int32)
    counts[2] = 7   # incomplete active slot -> untouched
    counts[5] = 0   # empty active slot -> untouched
    starts[4] = -1  # negative active start -> untouched

    base_prog = compile_region_compress_aot(live_rows=False)
    live_prog = compile_region_compress_aot(live_rows=True)

    sentinel_out = torch.full((bucket, 256), 2.5, device="cuda").to(torch.float8_e4m3fn)
    sentinel_raw = torch.full((bucket, 256), 123.25, device="cuda", dtype=torch.float32)

    ref_out = sentinel_out.clone()
    ref_raw = sentinel_raw.clone()
    base_prog.launch(keys, logits, starts, counts, ref_out, ref_raw, scalars=[bucket, tokens])
    torch.cuda.synchronize()

    # Poison tail regions for live <= 9 check, then run full dynamic ladder on frozen graph.
    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    out = sentinel_out.clone()
    raw = sentinel_raw.clone()

    for live in (0, 1, 3, 6, 9, bucket, bucket + 5, -3):
        eff = max(0, min(live, bucket))
        k_in, l_in, s_in, c_in = keys.clone(), logits.clone(), starts.clone(), counts.clone()
        if eff < bucket:
            k_in[eff * 8:] = float("nan")
            l_in[eff * 8:] = float("nan")
            s_in[eff:] = 99999999
            c_in[eff:] = 8
        out.copy_(sentinel_out)
        raw.copy_(sentinel_raw)
        d_live.fill_(live)
        live_prog.launch(k_in, l_in, s_in, c_in, out, raw, d_live, scalars=[bucket, tokens])
        torch.cuda.synchronize()
        _bitwise_eq(out[:eff], ref_out[:eff], f"region_compress out live={live}")
        _bitwise_eq(raw[:eff], ref_raw[:eff], f"region_compress raw live={live}")
        _bitwise_eq(out[eff:], sentinel_out[eff:], f"region_compress out tail live={live}")
        _bitwise_eq(raw[eff:], sentinel_raw[eff:], f"region_compress raw tail live={live}")

    # NULL fallback -> full bucket.
    out.copy_(sentinel_out)
    raw.copy_(sentinel_raw)
    _launch_with_null_live(live_prog, keys, logits, starts, counts, out, raw, scalars=[bucket, tokens])
    torch.cuda.synchronize()
    _bitwise_eq(out, ref_out, "region_compress NULL out")
    _bitwise_eq(raw, ref_raw, "region_compress NULL raw")

    # Frozen CUDA graph replay.
    _capture_and_replay(
        lambda: live_prog.launch(keys, logits, starts, counts, out, raw, d_live, scalars=[bucket, tokens]),
        d_live,
        [1, 0, 7, 3, bucket, bucket + 4, -1],
        lambda: (out.copy_(sentinel_out), raw.copy_(sentinel_raw)),
        lambda live: (
            _bitwise_eq(out[: max(0, min(live, bucket))], ref_out[: max(0, min(live, bucket))]),
            _bitwise_eq(raw[: max(0, min(live, bucket))], ref_raw[: max(0, min(live, bucket))]),
            _bitwise_eq(out[max(0, min(live, bucket)):], sentinel_out[max(0, min(live, bucket)):]),
            _bitwise_eq(raw[max(0, min(live, bucket)):], sentinel_raw[max(0, min(live, bucket)):]),
        ),
    )


@gpu_only
@pytest.mark.parametrize("groups", [2, 4])
def test_gpu_step5_region_scores_live_rows(groups):
    import torch
    from b12x.integration.cuteafd.region_attention import compile_region_scores_aot

    torch.manual_seed(37302 + groups)
    bucket, capacity, num_reqs = 96, 263, 4
    query = torch.randn(bucket, groups, 4, 256, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(bucket, groups, 4, device="cuda", dtype=torch.float32)
    summaries = torch.randn(num_reqs, capacity, 256, device="cuda").to(torch.float8_e4m3fn)
    requests = torch.tensor([i % num_reqs for i in range(bucket)], device="cuda", dtype=torch.int32)
    requests[2] = -1  # active skipped request -> -inf
    positions = torch.tensor([((i * 37) % (capacity * 8 + 16)) for i in range(bucket)], device="cuda", dtype=torch.int64)
    positions[0] = 0
    positions[1] = 8

    base_prog = compile_region_scores_aot(groups=groups, capacity=capacity, live_rows=False)
    live_prog = compile_region_scores_aot(groups=groups, capacity=capacity, live_rows=True)

    sentinel = torch.full((bucket, groups, capacity), 777.5, device="cuda", dtype=torch.float32)
    ref_by_live = {}
    for live in (1, 7, 16, 64, bucket):
        r_out = torch.full_like(sentinel[:live], -float("inf"))  # only the live-row launch fills unseen tiles
        base_prog.launch(query[:live], weights[:live], summaries, requests[:live], positions[:live], r_out,
                         scalars=[live, num_reqs])
        torch.cuda.synchronize()
        ref_by_live[live] = r_out

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    out = sentinel.clone()

    for live in (0, 1, 7, 16, 64, bucket, bucket + 9, -2):
        eff = max(0, min(live, bucket))
        q_in, w_in, req_in, pos_in = query.clone(), weights.clone(), requests.clone(), positions.clone()
        if eff < bucket:
            q_in[eff:] = float("nan")
            w_in[eff:] = float("nan")
            req_in[eff:] = 999999
            pos_in[eff:] = 999999999
        out.copy_(sentinel)
        d_live.fill_(live)
        live_prog.launch(q_in, w_in, summaries, req_in, pos_in, out, d_live, scalars=[bucket, num_reqs])
        torch.cuda.synchronize()
        if eff > 0:
            _bitwise_eq(out[:eff], ref_by_live[eff], f"region_scores live={live}")
        _bitwise_eq(out[eff:], sentinel[eff:], f"region_scores tail live={live}")

    out.copy_(sentinel)
    _launch_with_null_live(live_prog, query, weights, summaries, requests, positions, out, scalars=[bucket, num_reqs])
    torch.cuda.synchronize()
    _bitwise_eq(out, ref_by_live[bucket], "region_scores NULL")

    _capture_and_replay(
        lambda: live_prog.launch(query, weights, summaries, requests, positions, out, d_live, scalars=[bucket, num_reqs]),
        d_live,
        [1, 0, 7, 16, 64, bucket, bucket + 3, -5],
        lambda: out.copy_(sentinel),
        lambda live: (
            _bitwise_eq(out[: max(0, min(live, bucket))], ref_by_live[bucket][: max(0, min(live, bucket))]),
            _bitwise_eq(out[max(0, min(live, bucket)):], sentinel[max(0, min(live, bucket)):]),
        ),
    )


@gpu_only
@pytest.mark.parametrize("groups", [2, 4])
def test_gpu_step5_region_selection_live_rows(groups):
    import torch
    from b12x.integration.cuteafd.region_selection import compile_region_selection_aot

    torch.manual_seed(37303 + groups)
    bucket, capacity = 96, 1031
    scores = torch.randn(bucket, groups, capacity, device="cuda", dtype=torch.float32)
    scores[:, 0, ::3] = 0.0
    scores[:, 0, 1::3] = -0.0
    positions = torch.tensor([0, 7, 15, 8 * 513 + 3, 8 * capacity + 5] + [((i * 53) % (8 * capacity)) for i in range(5, bucket)],
                             device="cuda", dtype=torch.int64)
    requests = torch.zeros(bucket, device="cuda", dtype=torch.int32)
    requests[2] = -1  # active invalid row -> all -1

    base_prog = compile_region_selection_aot(groups=groups, capacity=capacity, live_rows=False)
    live_prog = compile_region_selection_aot(groups=groups, capacity=capacity, live_rows=True)

    sentinel_sel = torch.full((bucket, groups, 4104), 12345, device="cuda", dtype=torch.int32)
    sentinel_norm = torch.full((bucket, groups, capacity), 777.0, device="cuda", dtype=torch.float32)
    sentinel_len = torch.full((bucket * groups,), -777, device="cuda", dtype=torch.int32)
    sentinel_val = torch.full((bucket * groups, 512), 555.0, device="cuda", dtype=torch.float32)
    sentinel_ids = torch.full((bucket * groups, 512), -555, device="cuda", dtype=torch.int32)

    ref_by_live = {}
    for live in (1, 7, 16, 64, bucket):
        r_sel = sentinel_sel[:live].clone()
        r_norm = sentinel_norm[:live].clone()
        r_len = sentinel_len[: live * groups].clone()
        r_val = sentinel_val[: live * groups].clone()
        r_ids = sentinel_ids[: live * groups].clone()
        base_prog.launch(scores[:live], positions[:live], requests[:live], r_sel, r_norm, r_len, r_val, r_ids,
                         scalars=[live])
        torch.cuda.synchronize()
        ref_by_live[live] = r_sel

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    sel = sentinel_sel.clone()
    norm = sentinel_norm.clone()
    lengths = sentinel_len.clone()
    values = sentinel_val.clone()
    ids = sentinel_ids.clone()

    def reset():
        sel.copy_(sentinel_sel)
        norm.copy_(sentinel_norm)
        lengths.copy_(sentinel_len)
        values.copy_(sentinel_val)
        ids.copy_(sentinel_ids)

    for live in (0, 1, 7, 16, 64, bucket, bucket + 11, -1):
        eff = max(0, min(live, bucket))
        sc_in, pos_in, req_in = scores.clone(), positions.clone(), requests.clone()
        if eff < bucket:
            sc_in[eff:] = float("nan")
            pos_in[eff:] = 999999999
            req_in[eff:] = 0
        reset()
        d_live.fill_(live)
        live_prog.launch(sc_in, pos_in, req_in, sel, norm, lengths, values, ids, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        if eff > 0:
            _bitwise_eq(sel[:eff], ref_by_live[eff], f"region_selection live={live}")
        # Verify ALL outputs AND scratch tails are completely untouched for padded rows!
        _bitwise_eq(sel[eff:], sentinel_sel[eff:], f"region_selection sel tail live={live}")
        _bitwise_eq(norm[eff:], sentinel_norm[eff:], f"region_selection norm tail live={live}")
        _bitwise_eq(lengths[eff * groups:], sentinel_len[eff * groups:], f"region_selection len tail live={live}")
        _bitwise_eq(values[eff * groups:], sentinel_val[eff * groups:], f"region_selection val tail live={live}")
        _bitwise_eq(ids[eff * groups:], sentinel_ids[eff * groups:], f"region_selection ids tail live={live}")

    reset()
    _launch_with_null_live(live_prog, scores, positions, requests, sel, norm, lengths, values, ids, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(sel, ref_by_live[bucket], "region_selection NULL")

    _capture_and_replay(
        lambda: live_prog.launch(scores, positions, requests, sel, norm, lengths, values, ids, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 16, 64, bucket, bucket + 2, -4],
        reset,
        lambda live: (
            _bitwise_eq(sel[: max(0, min(live, bucket))], ref_by_live[bucket][: max(0, min(live, bucket))]),
            _bitwise_eq(sel[max(0, min(live, bucket)):], sentinel_sel[max(0, min(live, bucket)):]),
            _bitwise_eq(ids[max(0, min(live, bucket)) * groups:], sentinel_ids[max(0, min(live, bucket)) * groups:]),
        ),
    )


@gpu_only
def test_gpu_step5_region_selection_long_context_redistributed_live_rows():
    """Verify device-side prepare CTA redistribution across buckets at capacity=131,072 (Review #932 R2)."""
    import struct
    import torch
    from b12x.integration.cuteafd.region_selection import compile_region_selection_aot

    torch.manual_seed(37309)
    max_bucket, groups, capacity = 256, 4, 131_072
    scores = torch.randn(max_bucket, groups, capacity, device="cuda", dtype=torch.float32)
    scores[:, 0, ::7] = 0.0
    scores[:, 0, 1::7] = -0.0
    # Row 0: full 1M-token visibility (131,072 regions); row 1: 0 visible; row 2: invalid request;
    # remaining rows mix short, mid, and full visibility.
    pos_vals = [capacity * 8, 7, capacity * 8, capacity * 8 + 15, 8 * 513 + 3] + [
        (capacity * 8 if i % 4 == 0 else ((i * 4099) % (capacity * 8)))
        for i in range(5, max_bucket)
    ]
    positions = torch.tensor(pos_vals, device="cuda", dtype=torch.int64)
    requests = torch.zeros(max_bucket, device="cuda", dtype=torch.int32)
    requests[2] = -1

    base_prog = compile_region_selection_aot(groups=groups, capacity=capacity, live_rows=False)
    live_prog = compile_region_selection_aot(groups=groups, capacity=capacity, live_rows=True)

    sentinel_norm_val = 777.0
    sentinel_norm_bits = struct.unpack("<i", struct.pack("<f", sentinel_norm_val))[0]
    sentinel_sel = torch.full((max_bucket, groups, 4104), 12345, device="cuda", dtype=torch.int32)
    sentinel_len = torch.full((max_bucket * groups,), -777, device="cuda", dtype=torch.int32)
    sentinel_val = torch.full((max_bucket * groups, 512), 555.0, device="cuda", dtype=torch.float32)
    sentinel_ids = torch.full((max_bucket * groups, 512), -555, device="cuda", dtype=torch.int32)

    # Exact non-live reference for every active row count we will test.
    ref_sel = {}
    ref_len = {}
    ref_val = {}
    ref_ids = {}
    r_norm = torch.empty((max_bucket, groups, capacity), device="cuda", dtype=torch.float32)
    for live in (1, 2, 7, 16, 64, max_bucket):
        r_sel = sentinel_sel[:live].clone()
        r_norm[:live].fill_(sentinel_norm_val)
        r_len = sentinel_len[: live * groups].clone()
        r_val = sentinel_val[: live * groups].clone()
        r_ids = sentinel_ids[: live * groups].clone()
        base_prog.launch(
            scores[:live], positions[:live], requests[:live],
            r_sel, r_norm[:live], r_len, r_val, r_ids, scalars=[live],
        )
        torch.cuda.synchronize()
        ref_sel[live] = r_sel
        ref_len[live] = r_len
        ref_val[live] = r_val
        ref_ids[live] = r_ids

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    sc_in = torch.empty_like(scores)
    sel = torch.empty_like(sentinel_sel)
    norm = torch.empty((max_bucket, groups, capacity), device="cuda", dtype=torch.float32)
    lengths = torch.empty_like(sentinel_len)
    values = torch.empty_like(sentinel_val)
    ids = torch.empty_like(sentinel_ids)

    def reset_for(bucket: int):
        sel[:bucket].copy_(sentinel_sel[:bucket])
        norm[:bucket].fill_(sentinel_norm_val)
        lengths[: bucket * groups].copy_(sentinel_len[: bucket * groups])
        values[: bucket * groups].copy_(sentinel_val[: bucket * groups])
        ids[: bucket * groups].copy_(sentinel_ids[: bucket * groups])

    # The shared top-k emits ascending logical ids only while visible <= 65,536
    # (see test_cuteafd_region_selection.py); past that it preserves the exact
    # selected (id, value) set in atomic arrival order.  Compare prepare outputs
    # (normalized, lengths) bitwise everywhere; compare selected/ids/values
    # bitwise for visible <= canonical_order_limit and by exact sorted (id, val)
    # set + bitwise trailing current-region slice for full-extent rows.
    canonical_order_limit = 2 * 1024 * 32
    visible_rows = torch.clamp(positions // 8, min=0, max=capacity)
    visible_rows = torch.where(requests < 0, torch.zeros_like(visible_rows), visible_rows).tolist()

    def _check_selection_exact(got_sel, exp_sel, got_ids, exp_ids, got_val, exp_val, eff: int, ctx: str):
        for r in range(eff):
            if visible_rows[r] <= canonical_order_limit:
                _bitwise_eq(got_sel[r], exp_sel[r], f"{ctx} sel row={r}")
                _bitwise_eq(got_ids[r * groups : (r + 1) * groups], exp_ids[r * groups : (r + 1) * groups], f"{ctx} ids row={r}")
                _bitwise_eq(got_val[r * groups : (r + 1) * groups], exp_val[r * groups : (r + 1) * groups], f"{ctx} val row={r}")
            else:
                _bitwise_eq(got_sel[r, :, 4096:], exp_sel[r, :, 4096:], f"{ctx} sel tail8 row={r}")
                _bitwise_eq(
                    torch.sort(got_sel[r, :, :4096], dim=-1).values,
                    torch.sort(exp_sel[r, :, :4096], dim=-1).values,
                    f"{ctx} sel set row={r}",
                )
                g_ids = got_ids[r * groups : (r + 1) * groups]
                e_ids = exp_ids[r * groups : (r + 1) * groups]
                g_ord = torch.argsort(g_ids, dim=-1)
                e_ord = torch.argsort(e_ids, dim=-1)
                _bitwise_eq(torch.gather(g_ids, -1, g_ord), torch.gather(e_ids, -1, e_ord), f"{ctx} ids set row={r}")
                _bitwise_eq(
                    torch.gather(got_val[r * groups : (r + 1) * groups], -1, g_ord),
                    torch.gather(exp_val[r * groups : (r + 1) * groups], -1, e_ord),
                    f"{ctx} val set row={r}",
                )

    # Exercise all prepare parts regimes:
    # bucket=1 (parts=256), bucket=16 (parts=16), bucket=64 (parts=4), bucket=256 (parts=1).
    for bucket in (1, 16, 64, max_bucket):
        live_cases = list(dict.fromkeys(
            [0, 1] + [v for v in (2, 7, 16, 64, bucket) if v <= bucket] + [bucket + 5, -3]
        ))
        for live in live_cases:
            eff = max(0, min(live, bucket))
            if eff > 0:
                sc_in[:eff].copy_(scores[:eff])
            if eff < bucket:
                sc_in[eff:bucket].fill_(float("nan"))
            pos_in = positions[:bucket].clone()
            req_in = requests[:bucket].clone()
            if eff < bucket:
                pos_in[eff:] = 999_999_999
                req_in[eff:] = 0
            reset_for(bucket)
            d_live.fill_(live)
            live_prog.launch(
                sc_in[:bucket], pos_in, req_in,
                sel[:bucket], norm[:bucket], lengths[: bucket * groups],
                values[: bucket * groups], ids[: bucket * groups],
                d_live, scalars=[bucket],
            )
            torch.cuda.synchronize()
            if eff > 0:
                _bitwise_eq(lengths[: eff * groups], ref_len[eff], f"long region_selection len bucket={bucket} live={live}")
                _check_selection_exact(
                    sel, ref_sel[eff], ids, ref_ids[eff], values, ref_val[eff],
                    eff, f"long region_selection bucket={bucket} live={live}",
                )
                # Check normalized prefix bitwise against exact non-live at bucket=256 for live=1 and live=7.
                if bucket == max_bucket and eff in (1, 7):
                    r_norm[:eff].fill_(sentinel_norm_val)
                    r_sel_tmp = sentinel_sel[:eff].clone()
                    r_len_tmp = sentinel_len[: eff * groups].clone()
                    r_val_tmp = sentinel_val[: eff * groups].clone()
                    r_ids_tmp = sentinel_ids[: eff * groups].clone()
                    base_prog.launch(
                        scores[:eff], positions[:eff], requests[:eff],
                        r_sel_tmp, r_norm[:eff], r_len_tmp, r_val_tmp, r_ids_tmp, scalars=[eff],
                    )
                    torch.cuda.synchronize()
                    _bitwise_eq(norm[:eff], r_norm[:eff], f"long region_selection norm bucket={bucket} live={live}")
            # Verify padded outputs and scratch tails are completely untouched.
            _bitwise_eq(sel[eff:bucket], sentinel_sel[eff:bucket], f"long sel tail bucket={bucket} live={live}")
            if eff < bucket:
                assert torch.all(norm[eff:bucket].view(torch.int32) == sentinel_norm_bits), (
                    f"long norm tail bucket={bucket} live={live}"
                )
            _bitwise_eq(
                lengths[eff * groups : bucket * groups],
                sentinel_len[eff * groups : bucket * groups],
                f"long len tail bucket={bucket} live={live}",
            )
            _bitwise_eq(
                values[eff * groups : bucket * groups],
                sentinel_val[eff * groups : bucket * groups],
                f"long val tail bucket={bucket} live={live}",
            )
            _bitwise_eq(
                ids[eff * groups : bucket * groups],
                sentinel_ids[eff * groups : bucket * groups],
                f"long ids tail bucket={bucket} live={live}",
            )

    # NULL fallback -> full bucket=256.
    reset_for(max_bucket)
    _launch_with_null_live(
        live_prog, scores, positions, requests, sel, norm, lengths, values, ids, scalars=[max_bucket],
    )
    torch.cuda.synchronize()
    _bitwise_eq(lengths, ref_len[max_bucket], "long region_selection NULL len")
    _check_selection_exact(
        sel, ref_sel[max_bucket], ids, ref_ids[max_bucket], values, ref_val[max_bucket],
        max_bucket, "long region_selection NULL",
    )

    # Frozen CUDA graph capture & replay at bucket=256, capacity=131,072.
    def _check_graph(live: int):
        eff = max(0, min(live, max_bucket))
        if eff > 0:
            _bitwise_eq(lengths[: eff * groups], ref_len[max_bucket][: eff * groups], f"graph len live={live}")
            _check_selection_exact(
                sel, ref_sel[max_bucket], ids, ref_ids[max_bucket], values, ref_val[max_bucket],
                eff, f"graph live={live}",
            )
        _bitwise_eq(sel[eff:], sentinel_sel[eff:], f"graph sel tail live={live}")
        _bitwise_eq(lengths[eff * groups :], sentinel_len[eff * groups :], f"graph len tail live={live}")
        _bitwise_eq(ids[eff * groups :], sentinel_ids[eff * groups :], f"graph ids tail live={live}")
        if eff < max_bucket:
            assert torch.all(norm[eff:].view(torch.int32) == sentinel_norm_bits), f"graph norm tail live={live}"

    _capture_and_replay(
        lambda: live_prog.launch(
            scores, positions, requests, sel, norm, lengths, values, ids, d_live, scalars=[max_bucket],
        ),
        d_live,
        [1, 0, 2, 7, 16, 64, max_bucket, max_bucket + 4, -2],
        lambda: reset_for(max_bucket),
        _check_graph,
    )


@gpu_only
def test_gpu_step5_region_selection_bucket256_bounded_expand_live_rows():
    """Verify bounded 2,048-CTA grid-stride expand at bucket=256, groups=4 (Review #950 R4)."""
    import torch
    from b12x.integration.cuteafd.region_selection import compile_region_selection_aot

    torch.manual_seed(37316)
    bucket, groups, capacity = 256, 4, 1031
    scores = torch.randn(bucket, groups, capacity, device="cuda", dtype=torch.float32)
    scores[:, 0, ::5] = 0.0
    scores[:, 0, 1::5] = -0.0
    pos_vals = [0, 7, 15, 8 * 513 + 3, 8 * capacity + 5] + [
        ((i * 61) % (8 * capacity + 16)) for i in range(5, bucket)
    ]
    positions = torch.tensor(pos_vals, device="cuda", dtype=torch.int64)
    requests = torch.zeros(bucket, device="cuda", dtype=torch.int32)
    requests[2] = -1
    requests[65] = -1

    base_prog = compile_region_selection_aot(groups=groups, capacity=capacity, live_rows=False)
    live_prog = compile_region_selection_aot(groups=groups, capacity=capacity, live_rows=True)

    sentinel_sel = torch.full((bucket, groups, 4104), 12345, device="cuda", dtype=torch.int32)
    sentinel_norm = torch.full((bucket, groups, capacity), 777.0, device="cuda", dtype=torch.float32)
    sentinel_len = torch.full((bucket * groups,), -777, device="cuda", dtype=torch.int32)
    sentinel_val = torch.full((bucket * groups, 512), 555.0, device="cuda", dtype=torch.float32)
    sentinel_ids = torch.full((bucket * groups, 512), -555, device="cuda", dtype=torch.int32)

    ref_by_live = {}
    for live in (1, 7, 64, bucket):
        r_sel = sentinel_sel[:live].clone()
        r_norm = sentinel_norm[:live].clone()
        r_len = sentinel_len[: live * groups].clone()
        r_val = sentinel_val[: live * groups].clone()
        r_ids = sentinel_ids[: live * groups].clone()
        base_prog.launch(
            scores[:live], positions[:live], requests[:live],
            r_sel, r_norm, r_len, r_val, r_ids, scalars=[live],
        )
        torch.cuda.synchronize()
        ref_by_live[live] = r_sel

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    sel = sentinel_sel.clone()
    norm = sentinel_norm.clone()
    lengths = sentinel_len.clone()
    values = sentinel_val.clone()
    ids = sentinel_ids.clone()

    def reset():
        sel.copy_(sentinel_sel)
        norm.copy_(sentinel_norm)
        lengths.copy_(sentinel_len)
        values.copy_(sentinel_val)
        ids.copy_(sentinel_ids)

    sc_in = scores.clone()
    for live in (0, 1, 7, 64, 256, 260, -2):
        eff = max(0, min(live, bucket))
        sc_in.copy_(scores)
        pos_in = positions.clone()
        req_in = requests.clone()
        if eff < bucket:
            sc_in[eff:] = float("nan")
            pos_in[eff:] = 999_999_999
            req_in[eff:] = 0
        reset()
        d_live.fill_(live)
        live_prog.launch(sc_in, pos_in, req_in, sel, norm, lengths, values, ids, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        if eff > 0:
            _bitwise_eq(sel[:eff], ref_by_live[eff], f"region_selection b256 sel live={live}")
        _bitwise_eq(sel[eff:], sentinel_sel[eff:], f"region_selection b256 sel tail live={live}")
        _bitwise_eq(norm[eff:], sentinel_norm[eff:], f"region_selection b256 norm tail live={live}")
        _bitwise_eq(lengths[eff * groups :], sentinel_len[eff * groups :], f"region_selection b256 len tail live={live}")
        _bitwise_eq(values[eff * groups :], sentinel_val[eff * groups :], f"region_selection b256 val tail live={live}")
        _bitwise_eq(ids[eff * groups :], sentinel_ids[eff * groups :], f"region_selection b256 ids tail live={live}")

    # rows=0 no-op guard
    reset()
    d_live.fill_(1)
    live_prog.launch(scores, positions, requests, sel, norm, lengths, values, ids, d_live, scalars=[0])
    torch.cuda.synchronize()
    _bitwise_eq(sel, sentinel_sel, "region_selection b256 rows=0")

    # NULL fallback -> full bucket=256
    reset()
    _launch_with_null_live(live_prog, scores, positions, requests, sel, norm, lengths, values, ids, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(sel, ref_by_live[bucket], "region_selection b256 NULL")

    # Frozen CUDA graph replay with 0 replay allocations
    _capture_and_replay(
        lambda: live_prog.launch(scores, positions, requests, sel, norm, lengths, values, ids, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 64, 256, 260, -2],
        reset,
        lambda live: (
            _bitwise_eq(sel[: max(0, min(live, bucket))], ref_by_live[bucket][: max(0, min(live, bucket))]),
            _bitwise_eq(sel[max(0, min(live, bucket)) :], sentinel_sel[max(0, min(live, bucket)) :]),
            _bitwise_eq(ids[max(0, min(live, bucket)) * groups :], sentinel_ids[max(0, min(live, bucket)) * groups :]),
        ),
    )


@gpu_only
def test_gpu_step5_region_scores_bucket256_bounded_live_rows():
    """Verify bounded 2,048-CTA grid-stride region_scores at bucket=256 with mixed MMA & -inf tiles."""
    import torch
    from b12x.integration.cuteafd.region_attention import compile_region_scores_aot

    torch.manual_seed(37317)
    bucket, groups, capacity, num_reqs = 256, 4, 2048, 4
    # 256 * (2048 // 128) = 4,096 tiles -> capped to 2,048 CTAs (2 iterations/CTA at live=256).
    query = torch.randn(bucket, groups, 4, 256, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(bucket, groups, 4, device="cuda", dtype=torch.float32)
    summaries = torch.randn(num_reqs, capacity, 256, device="cuda").to(torch.float8_e4m3fn)
    requests = torch.tensor([i % num_reqs for i in range(bucket)], device="cuda", dtype=torch.int32)
    requests[2] = -1
    requests[129] = num_reqs  # out-of-range active request -> -inf
    # Mix short prompts (1 tile visible) and full-capacity prompts so one CTA executes both MMA and -inf branches.
    positions = torch.tensor(
        [0, 8, 8 * 128, 8 * capacity] + [((i * 257) % (8 * capacity + 32)) for i in range(4, bucket)],
        device="cuda", dtype=torch.int64,
    )

    base_prog = compile_region_scores_aot(groups=groups, capacity=capacity, live_rows=False)
    live_prog = compile_region_scores_aot(groups=groups, capacity=capacity, live_rows=True)

    sentinel = torch.full((bucket, groups, capacity), 777.5, device="cuda", dtype=torch.float32)
    ref_by_live = {}
    for live in (1, 7, 64, bucket):
        r_out = torch.full_like(sentinel[:live], -float("inf"))  # only the live-row launch fills unseen tiles
        base_prog.launch(
            query[:live], weights[:live], summaries, requests[:live], positions[:live], r_out,
            scalars=[live, num_reqs],
        )
        torch.cuda.synchronize()
        ref_by_live[live] = r_out

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    out = sentinel.clone()
    q_in = query.clone()
    w_in = weights.clone()
    for live in (0, 1, 7, 64, 256, 260, -2):
        eff = max(0, min(live, bucket))
        q_in.copy_(query)
        w_in.copy_(weights)
        req_in = requests.clone()
        pos_in = positions.clone()
        if eff < bucket:
            q_in[eff:] = float("nan")
            w_in[eff:] = float("nan")
            req_in[eff:] = 999_999
            pos_in[eff:] = 999_999_999
        out.copy_(sentinel)
        d_live.fill_(live)
        live_prog.launch(q_in, w_in, summaries, req_in, pos_in, out, d_live, scalars=[bucket, num_reqs])
        torch.cuda.synchronize()
        if eff > 0:
            _bitwise_eq(out[:eff], ref_by_live[eff], f"region_scores b256 live={live}")
        _bitwise_eq(out[eff:], sentinel[eff:], f"region_scores b256 tail live={live}")

    # rows=0 no-op guard
    out.copy_(sentinel)
    d_live.fill_(1)
    live_prog.launch(query, weights, summaries, requests, positions, out, d_live, scalars=[0, num_reqs])
    torch.cuda.synchronize()
    _bitwise_eq(out, sentinel, "region_scores b256 rows=0")

    out.copy_(sentinel)
    _launch_with_null_live(live_prog, query, weights, summaries, requests, positions, out, scalars=[bucket, num_reqs])
    torch.cuda.synchronize()
    _bitwise_eq(out, ref_by_live[bucket], "region_scores b256 NULL")

    _capture_and_replay(
        lambda: live_prog.launch(query, weights, summaries, requests, positions, out, d_live, scalars=[bucket, num_reqs]),
        d_live,
        [1, 0, 7, 64, 256, 260, -2],
        lambda: out.copy_(sentinel),
        lambda live: (
            _bitwise_eq(out[: max(0, min(live, bucket))], ref_by_live[bucket][: max(0, min(live, bucket))]),
            _bitwise_eq(out[max(0, min(live, bucket)) :], sentinel[max(0, min(live, bucket)) :]),
        ),
    )


@gpu_only
def test_gpu_step5_sliding_positions_live_rows():
    import torch
    from b12x.integration.cuteafd.region_selection import compile_sliding_positions_aot

    bucket = 96
    positions = torch.tensor([0, 510, 511, 512, 1023, 1024] + [i * 19 for i in range(6, bucket)],
                             device="cuda", dtype=torch.int64)
    requests = torch.zeros(bucket, device="cuda", dtype=torch.int32)
    requests[5] = -1

    base_prog = compile_sliding_positions_aot(live_rows=False)
    live_prog = compile_sliding_positions_aot(live_rows=True)
    sentinel = torch.full((bucket, 512), 99999, device="cuda", dtype=torch.int32)
    ref = sentinel.clone()
    base_prog.launch(positions, requests, ref, scalars=[bucket])
    torch.cuda.synchronize()

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    out = sentinel.clone()

    for live in (0, 1, 7, 16, 64, bucket, bucket + 5, -3):
        eff = max(0, min(live, bucket))
        pos_in, req_in = positions.clone(), requests.clone()
        if eff < bucket:
            pos_in[eff:] = -999999
            req_in[eff:] = 0
        out.copy_(sentinel)
        d_live.fill_(live)
        live_prog.launch(pos_in, req_in, out, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(out[:eff], ref[:eff], f"sliding_positions live={live}")
        _bitwise_eq(out[eff:], sentinel[eff:], f"sliding_positions tail live={live}")

    out.copy_(sentinel)
    _launch_with_null_live(live_prog, positions, requests, out, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(out, ref, "sliding_positions NULL")

    _capture_and_replay(
        lambda: live_prog.launch(positions, requests, out, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 16, 64, bucket, bucket + 2, -1],
        lambda: out.copy_(sentinel),
        lambda live: (
            _bitwise_eq(out[: max(0, min(live, bucket))], ref[: max(0, min(live, bucket))]),
            _bitwise_eq(out[max(0, min(live, bucket)):], sentinel[max(0, min(live, bucket)):]),
        ),
    )


@gpu_only
def test_gpu_step5_cache_commits_live_rows():
    import torch
    from b12x.integration.cuteafd.cache_transactions import (
        compile_region_commit_aot,
        compile_sliding_commit_aot,
    )

    torch.manual_seed(37304)
    # 1. Sliding commit (kv_heads=4)
    bucket_req, kv_heads = 12, 4
    staged_k = torch.randn(bucket_req * 32, kv_heads, 192, device="cuda", dtype=torch.bfloat16)
    staged_v = torch.randn_like(staged_k)
    starts = torch.arange(bucket_req, device="cuda", dtype=torch.int32) * 32
    base_lengths = torch.tensor([0, 511, 512, 513, -1, 10, 20, 30, 40, 50, 60, 70], device="cuda", dtype=torch.int64)
    accepted = torch.tensor([3, 1, 9, 17, 1, 0, -1, 33, 5, 4, 2, 1], device="cuda", dtype=torch.int32)
    staged_counts = torch.full((bucket_req,), 32, device="cuda", dtype=torch.int32)
    init_rk = torch.randn(bucket_req, 512, kv_heads, 192, device="cuda", dtype=torch.bfloat16)
    init_rv = torch.randn_like(init_rk)

    base_s = compile_sliding_commit_aot(kv_heads=kv_heads, live_rows=False)
    live_s = compile_sliding_commit_aot(kv_heads=kv_heads, live_rows=True)
    ref_rk, ref_rv = init_rk.clone(), init_rv.clone()
    base_s.launch(staged_k, staged_v, starts, base_lengths, accepted, staged_counts, ref_rk, ref_rv,
                  scalars=[bucket_req])
    torch.cuda.synchronize()

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    rk, rv = init_rk.clone(), init_rv.clone()
    for live in (0, 1, 5, 9, bucket_req, bucket_req + 4, -2):
        eff = max(0, min(live, bucket_req))
        st_in, bl_in, acc_in = starts.clone(), base_lengths.clone(), accepted.clone()
        if eff < bucket_req:
            st_in[eff:] = 99999999
            bl_in[eff:] = 0
            acc_in[eff:] = 32
        rk.copy_(init_rk)
        rv.copy_(init_rv)
        d_live.fill_(live)
        live_s.launch(staged_k, staged_v, st_in, bl_in, acc_in, staged_counts, rk, rv, d_live,
                      scalars=[bucket_req])
        torch.cuda.synchronize()
        _bitwise_eq(rk[:eff], ref_rk[:eff], f"sliding_commit rk live={live}")
        _bitwise_eq(rv[:eff], ref_rv[:eff], f"sliding_commit rv live={live}")
        _bitwise_eq(rk[eff:], init_rk[eff:], f"sliding_commit rk tail live={live}")
        _bitwise_eq(rv[eff:], init_rv[eff:], f"sliding_commit rv tail live={live}")

    rk.copy_(init_rk)
    rv.copy_(init_rv)
    _launch_with_null_live(live_s, staged_k, staged_v, starts, base_lengths, accepted, staged_counts, rk, rv,
                           scalars=[bucket_req])
    torch.cuda.synchronize()
    _bitwise_eq(rk, ref_rk)
    _bitwise_eq(rv, ref_rv)

    _capture_and_replay(
        lambda: live_s.launch(staged_k, staged_v, starts, base_lengths, accepted, staged_counts, rk, rv, d_live,
                              scalars=[bucket_req]),
        d_live,
        [1, 0, 5, bucket_req, bucket_req + 2, -1],
        lambda: (rk.copy_(init_rk), rv.copy_(init_rv)),
        lambda live: (
            _bitwise_eq(rk[: max(0, min(live, bucket_req))], ref_rk[: max(0, min(live, bucket_req))]),
            _bitwise_eq(rk[max(0, min(live, bucket_req)):], init_rk[max(0, min(live, bucket_req)):]),
        ),
    )

    # 2. Region commit (aliased base_lengths == lengths)
    maximum, capacity = 5, 16
    rk_in = torch.randn(bucket_req * 40, 256, device="cuda", dtype=torch.bfloat16)
    rz_in = torch.randn_like(rk_in)
    r_starts = torch.arange(bucket_req, device="cuda", dtype=torch.int32) * 40
    staged_sum = torch.randint(0, 256, (bucket_req, maximum, 256), device="cuda", dtype=torch.uint8)
    r_acc = torch.tensor([0, 1, 7, 8, 9, 17, 32, 33, -1, 5, 11, 16], device="cuda", dtype=torch.int32)
    r_avail = torch.full((bucket_req,), 32, device="cuda", dtype=torch.int32)
    init_state = [
        torch.randint(0, 256, (bucket_req, capacity, 256), device="cuda", dtype=torch.uint8),
        torch.randn(bucket_req, 8, 256, device="cuda", dtype=torch.bfloat16),
        torch.randn(bucket_req, 8, 256, device="cuda", dtype=torch.bfloat16),
        torch.arange(16, 16 + bucket_req, device="cuda", dtype=torch.int64),
    ]
    base_r = compile_region_commit_aot(max_staged_regions=maximum, capacity=capacity, live_rows=False)
    live_r = compile_region_commit_aot(max_staged_regions=maximum, capacity=capacity, live_rows=True)
    ref_state = [t.clone() for t in init_state]
    base_r.launch(rk_in, rz_in, r_starts, staged_sum, ref_state[3], r_acc, r_avail, *ref_state,
                  scalars=[bucket_req])
    torch.cuda.synchronize()

    state = [t.clone() for t in init_state]

    def reset_r():
        for dst, src in zip(state, init_state):
            dst.copy_(src)

    for live in (0, 1, 4, 7, bucket_req, bucket_req + 3, -4):
        eff = max(0, min(live, bucket_req))
        st_in, ac_in = r_starts.clone(), r_acc.clone()
        if eff < bucket_req:
            st_in[eff:] = 99999999
            ac_in[eff:] = 17
        reset_r()
        d_live.fill_(live)
        live_r.launch(rk_in, rz_in, st_in, staged_sum, state[3], ac_in, r_avail, *state, d_live,
                      scalars=[bucket_req])
        torch.cuda.synchronize()
        for idx in range(4):
            _bitwise_eq(state[idx][:eff], ref_state[idx][:eff], f"region_commit state[{idx}] live={live}")
            _bitwise_eq(state[idx][eff:], init_state[idx][eff:], f"region_commit tail[{idx}] live={live}")

    reset_r()
    _launch_with_null_live(live_r, rk_in, rz_in, r_starts, staged_sum, state[3], r_acc, r_avail, *state,
                           scalars=[bucket_req])
    torch.cuda.synchronize()
    for idx in range(4):
        _bitwise_eq(state[idx], ref_state[idx])

    _capture_and_replay(
        lambda: live_r.launch(rk_in, rz_in, r_starts, staged_sum, state[3], r_acc, r_avail, *state, d_live,
                              scalars=[bucket_req]),
        d_live,
        [1, 0, 6, bucket_req, bucket_req + 2, -1],
        reset_r,
        lambda live: [
            (_bitwise_eq(state[i][: max(0, min(live, bucket_req))], ref_state[i][: max(0, min(live, bucket_req))]),
             _bitwise_eq(state[i][max(0, min(live, bucket_req)):], init_state[i][max(0, min(live, bucket_req)):]))
            for i in range(4)
        ],
    )


@gpu_only
def test_gpu_step5_cache_commits_bounded_grid_stride_live_rows():
    """Verify bounded grid-stride live commits across sparse/full buckets, wraps, shared lengths, and m=513."""
    import torch
    from b12x.integration.cuteafd.cache_transactions import (
        compile_region_commit_aot,
        compile_sliding_commit_aot,
    )

    torch.manual_seed(37314)
    d_live = torch.empty(1, device="cuda", dtype=torch.int32)

    # 1. Sliding commit: explicit bucket=12 (live=1 sparse + live=12 full) and bucket=24 (multi-iteration grid-stride),
    # including shared base_lengths across requests and full 512+ ring wraps.
    for bucket_req, kv_heads in ((12, 4), (24, 4), (12, 2)):
        staged_per_req = 520
        staged_k = torch.randn(bucket_req * staged_per_req, kv_heads, 192, device="cuda", dtype=torch.bfloat16)
        staged_v = torch.randn_like(staged_k)
        starts = torch.arange(bucket_req, device="cuda", dtype=torch.int32) * staged_per_req
        # Mix shared base_lengths (exercises cyclic slot shift bijection) + wrap boundaries + rejects.
        base_vals = [100, 100, 100, 511, 512, 513, 1025, -1, 100, 255, 510, 0]
        acc_vals = [3, 1, 520, 17, 9, 517, 520, 1, 1, 0, -1, 521]
        base_lengths = torch.tensor(
            [base_vals[i % len(base_vals)] for i in range(bucket_req)], device="cuda", dtype=torch.int64
        )
        accepted = torch.tensor(
            [acc_vals[i % len(acc_vals)] for i in range(bucket_req)], device="cuda", dtype=torch.int32
        )
        staged_counts = torch.full((bucket_req,), staged_per_req, device="cuda", dtype=torch.int32)
        init_rk = torch.randn(bucket_req, 512, kv_heads, 192, device="cuda", dtype=torch.bfloat16)
        init_rv = torch.randn_like(init_rk)

        base_s = compile_sliding_commit_aot(kv_heads=kv_heads, live_rows=False)
        live_s = compile_sliding_commit_aot(kv_heads=kv_heads, live_rows=True)
        ref_rk, ref_rv = init_rk.clone(), init_rv.clone()
        base_s.launch(staged_k, staged_v, starts, base_lengths, accepted, staged_counts, ref_rk, ref_rv,
                      scalars=[bucket_req])
        torch.cuda.synchronize()

        rk, rv = init_rk.clone(), init_rv.clone()
        for live in (0, 1, 5, 12, bucket_req, bucket_req + 3, -2):
            if live > bucket_req and live != bucket_req + 3:
                continue
            eff = max(0, min(live, bucket_req))
            st_in, bl_in, acc_in = starts.clone(), base_lengths.clone(), accepted.clone()
            if eff < bucket_req:
                st_in[eff:] = 99999999
                bl_in[eff:] = 0
                acc_in[eff:] = staged_per_req
            rk.copy_(init_rk)
            rv.copy_(init_rv)
            d_live.fill_(live)
            live_s.launch(staged_k, staged_v, st_in, bl_in, acc_in, staged_counts, rk, rv, d_live,
                          scalars=[bucket_req])
            torch.cuda.synchronize()
            _bitwise_eq(rk[:eff], ref_rk[:eff], f"sliding_commit b={bucket_req} h={kv_heads} rk live={live}")
            _bitwise_eq(rv[:eff], ref_rv[:eff], f"sliding_commit b={bucket_req} h={kv_heads} rv live={live}")
            _bitwise_eq(rk[eff:], init_rk[eff:], f"sliding_commit b={bucket_req} h={kv_heads} rk tail live={live}")
            _bitwise_eq(rv[eff:], init_rv[eff:], f"sliding_commit b={bucket_req} h={kv_heads} rv tail live={live}")

        # requests=0 must be a clean no-op
        rk.copy_(init_rk)
        rv.copy_(init_rv)
        d_live.fill_(1)
        live_s.launch(staged_k, staged_v, starts, base_lengths, accepted, staged_counts, rk, rv, d_live, scalars=[0])
        torch.cuda.synchronize()
        _bitwise_eq(rk, init_rk)
        _bitwise_eq(rv, init_rv)

        _capture_and_replay(
            lambda prog=live_s, b=bucket_req: prog.launch(
                staged_k, staged_v, starts, base_lengths, accepted, staged_counts, rk, rv, d_live, scalars=[b]
            ),
            d_live,
            [1, 0, 5, bucket_req, bucket_req + 2, -1],
            lambda: (rk.copy_(init_rk), rv.copy_(init_rv)),
            lambda live, b=bucket_req: (
                _bitwise_eq(rk[: max(0, min(live, b))], ref_rk[: max(0, min(live, b))]),
                _bitwise_eq(rv[: max(0, min(live, b))], ref_rv[: max(0, min(live, b))]),
                _bitwise_eq(rk[max(0, min(live, b)):], init_rk[max(0, min(live, b)):]),
                _bitwise_eq(rv[max(0, min(live, b)):], init_rv[max(0, min(live, b)):]),
            ),
        )

    # 2. Region commit at production Step-5 max_staged_regions=513 (12 * 513 = 6,156 > 2048 CTAs -> grid-stride!)
    bucket_req, maximum, capacity = 12, 513, 1031
    staged_tokens = 128
    rk_in = torch.randn(bucket_req * staged_tokens, 256, device="cuda", dtype=torch.bfloat16)
    rz_in = torch.randn_like(rk_in)
    r_starts = torch.arange(bucket_req, device="cuda", dtype=torch.int32) * staged_tokens
    staged_sum = torch.randint(0, 256, (bucket_req, maximum, 256), device="cuda", dtype=torch.uint8)
    r_acc = torch.tensor([1, 7, 8, 9, 17, 64, 128, 129, -1, 0, 33, 95], device="cuda", dtype=torch.int32)
    r_avail = torch.full((bucket_req,), staged_tokens, device="cuda", dtype=torch.int32)
    init_state = [
        torch.randint(0, 256, (bucket_req, capacity, 256), device="cuda", dtype=torch.uint8),
        torch.randn(bucket_req, 8, 256, device="cuda", dtype=torch.bfloat16),
        torch.randn(bucket_req, 8, 256, device="cuda", dtype=torch.bfloat16),
        torch.arange(16, 16 + bucket_req, device="cuda", dtype=torch.int64),
    ]
    base_r = compile_region_commit_aot(max_staged_regions=maximum, capacity=capacity, live_rows=False)
    live_r = compile_region_commit_aot(max_staged_regions=maximum, capacity=capacity, live_rows=True)
    ref_state = [t.clone() for t in init_state]
    base_r.launch(rk_in, rz_in, r_starts, staged_sum, ref_state[3], r_acc, r_avail, *ref_state,
                  scalars=[bucket_req])
    torch.cuda.synchronize()

    state = [t.clone() for t in init_state]

    def reset_r():
        for dst, src in zip(state, init_state):
            dst.copy_(src)

    for live in (0, 1, 5, bucket_req, bucket_req + 3, -2):
        eff = max(0, min(live, bucket_req))
        st_in, ac_in = r_starts.clone(), r_acc.clone()
        if eff < bucket_req:
            st_in[eff:] = 99999999
            ac_in[eff:] = 64
        reset_r()
        d_live.fill_(live)
        live_r.launch(rk_in, rz_in, st_in, staged_sum, state[3], ac_in, r_avail, *state, d_live,
                      scalars=[bucket_req])
        torch.cuda.synchronize()
        for idx in range(4):
            _bitwise_eq(state[idx][:eff], ref_state[idx][:eff], f"region_commit m513 state[{idx}] live={live}")
            _bitwise_eq(state[idx][eff:], init_state[idx][eff:], f"region_commit m513 tail[{idx}] live={live}")

    _capture_and_replay(
        lambda: live_r.launch(rk_in, rz_in, r_starts, staged_sum, state[3], r_acc, r_avail, *state, d_live,
                              scalars=[bucket_req]),
        d_live,
        [1, 0, 5, bucket_req, bucket_req + 2, -1],
        reset_r,
        lambda live: [
            (_bitwise_eq(state[i][: max(0, min(live, bucket_req))], ref_state[i][: max(0, min(live, bucket_req))]),
             _bitwise_eq(state[i][max(0, min(live, bucket_req)):], init_state[i][max(0, min(live, bucket_req)):]))
            for i in range(4)
        ],
    )


def _pack_step5_kv_planes(keys, values, kv_format):
    import torch
    from b12x.integration.cuteafd.pointwise import (
        compile_pack_fp8_kv_plane_aot,
        compile_pack_int_kv_plane_aot,
        fp8_kv_plane_bytes,
    )
    from b12x.attention._shared.kv_int_quant import gqa_record_layout

    pages, page_rows, kv_heads, dim = keys.shape
    flat_k = keys.reshape(pages * page_rows, kv_heads, dim).contiguous()
    flat_v = values.reshape(pages * page_rows, kv_heads, dim).contiguous()
    if kv_format == "bf16":
        return keys, values
    if kv_format == "fp8":
        stride = fp8_kv_plane_bytes(kv_heads, dim)
        pk = torch.empty(pages * page_rows, stride, device="cuda", dtype=torch.uint8)
        pv = torch.empty_like(pk)
        packer = compile_pack_fp8_kv_plane_aot(kv_heads=kv_heads, head_dim=dim)
        packer.launch(flat_k, pk, scalars=[pages * page_rows])
        packer.launch(flat_v, pv, scalars=[pages * page_rows])
        torch.cuda.synchronize()
        return pk.view(pages, page_rows, stride), pv.view(pages, page_rows, stride)
    k_fmt, _, v_fmt = kv_format.partition(":")
    v_fmt = v_fmt or k_fmt
    k_lay = gqa_record_layout(kv_heads, dim, 0, k_fmt)
    v_lay = gqa_record_layout(kv_heads, dim, 0, v_fmt)
    pk = torch.empty(pages * page_rows, k_lay.record_bytes, device="cuda", dtype=torch.uint8)
    pv = torch.empty(pages * page_rows, v_lay.record_bytes, device="cuda", dtype=torch.uint8)
    compile_pack_int_kv_plane_aot(kv_heads=kv_heads, head_dim=dim, kv_format=k_fmt).launch(
        flat_k, pk, scalars=[pages * page_rows]
    )
    compile_pack_int_kv_plane_aot(kv_heads=kv_heads, head_dim=dim, kv_format=v_fmt).launch(
        flat_v, pv, scalars=[pages * page_rows]
    )
    torch.cuda.synchronize()
    return pk.view(pages, page_rows, k_lay.record_bytes), pv.view(pages, page_rows, v_lay.record_bytes)


@gpu_only
@pytest.mark.parametrize(
    "heads,kv_heads,width,groups,kv_format",
    [
        (32, 2, 512, 1, "bf16"),
        (64, 4, 512, 1, "fp8"),
        (64, 4, 512, 1, "i8"),
        (32, 2, 4104, 2, "bf16"),
        (64, 4, 4104, 4, "fp8"),
        (64, 4, 4104, 4, "i8"),
        (64, 4, 4104, 4, "i8:i4"),
        (64, 4, 4104, 4, "i4"),
    ],
)
def test_gpu_step5_selected_gqa_live_rows(heads, kv_heads, width, groups, kv_format):
    import torch
    from b12x.integration.cuteafd.region_attention import compile_selected_gqa_aot

    torch.manual_seed(37305 + heads + width)
    bucket, page_rows, num_pages, table_batch, table_width = 96, 64, 6, 3, 2
    query = torch.randn(bucket, heads, 192, device="cuda", dtype=torch.bfloat16)
    keys_bf16 = torch.randn(num_pages, page_rows, kv_heads, 192, device="cuda", dtype=torch.bfloat16)
    vals_bf16 = torch.randn_like(keys_bf16)
    key_cache, val_cache = _pack_step5_kv_planes(keys_bf16, vals_bf16, kv_format)
    block_table = torch.tensor([[2, 0], [3, 1], [5, 4]], device="cuda", dtype=torch.int32)
    request_ids = torch.tensor([i % table_batch for i in range(bucket)], device="cuda", dtype=torch.int32)
    query_positions = torch.tensor([16 + (i % 110) for i in range(bucket)], device="cuda", dtype=torch.int64)
    selected = torch.full((bucket, groups, width), -1, device="cuda", dtype=torch.int32)
    for g in range(groups):
        selected[:, g, :20] = torch.arange(g * 4, g * 4 + 20, device="cuda", dtype=torch.int32)
    selected[2, :, :] = -1  # active all-masked row

    base_prog = compile_selected_gqa_aot(
        query_heads=heads, kv_heads=kv_heads, page_rows=page_rows,
        selection_width=width, selection_groups=groups, kv_format=kv_format, live_rows=False,
    )
    live_prog = compile_selected_gqa_aot(
        query_heads=heads, kv_heads=kv_heads, page_rows=page_rows,
        selection_width=width, selection_groups=groups, kv_format=kv_format, live_rows=True,
    )
    scale = 192 ** -0.5
    sentinel = torch.full((bucket, heads, 192), 123.0, device="cuda", dtype=torch.bfloat16)

    ref_by_live = {}
    for live in (1, 7, 16, 64, bucket):
        r_out = sentinel[:live].clone()
        base_prog.launch(
            query[:live], key_cache, val_cache, None, None, block_table,
            request_ids[:live], selected[:live], query_positions[:live], None, None, r_out,
            scalars=[num_pages, table_batch, table_width, scale, live, 1],
        )
        torch.cuda.synchronize()
        ref_by_live[live] = r_out

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    out = sentinel.clone()

    for live in (0, 1, 7, 16, 64, bucket, bucket + 5, -3):
        eff = max(0, min(live, bucket))
        q_in, req_in, sel_in, pos_in = query.clone(), request_ids.clone(), selected.clone(), query_positions.clone()
        if eff < bucket:
            q_in[eff:] = float("nan")
            req_in[eff:] = 999999
            sel_in[eff:] = 999999
            pos_in[eff:] = 999999999
        out.copy_(sentinel)
        d_live.fill_(live)
        live_prog.launch(
            q_in, key_cache, val_cache, None, None, block_table,
            req_in, sel_in, pos_in, None, None, out, d_live,
            scalars=[num_pages, table_batch, table_width, scale, bucket, 1],
        )
        torch.cuda.synchronize()
        if eff > 0:
            _bitwise_eq(out[:eff], ref_by_live[eff], f"selected_gqa {kv_format} w={width} live={live}")
        _bitwise_eq(out[eff:], sentinel[eff:], f"selected_gqa tail {kv_format} w={width} live={live}")

    out.copy_(sentinel)
    _launch_with_null_live(
        live_prog, query, key_cache, val_cache, None, None, block_table,
        request_ids, selected, query_positions, None, None, out,
        scalars=[num_pages, table_batch, table_width, scale, bucket, 1],
    )
    torch.cuda.synchronize()
    _bitwise_eq(out, ref_by_live[bucket], f"selected_gqa NULL {kv_format}")

    _capture_and_replay(
        lambda: live_prog.launch(
            query, key_cache, val_cache, None, None, block_table,
            request_ids, selected, query_positions, None, None, out, d_live,
            scalars=[num_pages, table_batch, table_width, scale, bucket, 1],
        ),
        d_live,
        [1, 0, 7, 16, 64, bucket, bucket + 4, -2],
        lambda: out.copy_(sentinel),
        lambda live: (
            _bitwise_eq(out[: max(0, min(live, bucket))], ref_by_live[bucket][: max(0, min(live, bucket))]),
            _bitwise_eq(out[max(0, min(live, bucket)):], sentinel[max(0, min(live, bucket)):]),
        ),
    )


@gpu_only
def test_gpu_step5_big_pid_64bit_live_rows():
    """Verify >2 GiB pool-scaled 64-bit addressing under live_rows=True for Step-5 selected GQA and region_scores."""
    import torch
    from b12x.integration.cuteafd.pointwise import fp8_kv_plane_bytes
    from b12x.integration.cuteafd.region_attention import (
        compile_region_scores_aot,
        compile_selected_gqa_aot,
    )

    torch.manual_seed(37306)
    # 1. Selected GQA (FP8 planar SWA) with page parked past 2 GiB byte offset
    heads, kv_heads, dim, page_rows = 32, 2, 192, 64
    stride = fp8_kv_plane_bytes(kv_heads, dim)
    tail_page = (1 << 31) // (page_rows * stride) + 3
    keys_small = torch.randn(1, page_rows, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    vals_small = torch.randn_like(keys_small)
    pk_small, pv_small = _pack_step5_kv_planes(keys_small, vals_small, "fp8")

    pool_k = torch.empty((tail_page + 1, page_rows, stride), device="cuda", dtype=torch.uint8)
    pool_v = torch.empty_like(pool_k)
    pool_k[tail_page].copy_(pk_small[0])
    pool_v[tail_page].copy_(pv_small[0])

    bucket, live = 8, 3
    query = torch.randn(bucket, heads, dim, device="cuda", dtype=torch.bfloat16)
    requests = torch.zeros(bucket, device="cuda", dtype=torch.int32)
    requests[live:] = 999999
    positions = torch.full((bucket,), 63, device="cuda", dtype=torch.int64)
    selected = torch.full((bucket, 1, 512), -1, device="cuda", dtype=torch.int32)
    selected[:live, 0, :page_rows] = torch.arange(page_rows, device="cuda", dtype=torch.int32)
    selected[live:, 0, :] = 999999
    table_big = torch.tensor([[tail_page]], device="cuda", dtype=torch.int32)
    table_small = torch.zeros((1, 1), device="cuda", dtype=torch.int32)

    base_prog = compile_selected_gqa_aot(
        query_heads=heads, kv_heads=kv_heads, selection_width=512, selection_groups=1, kv_format="fp8", live_rows=False
    )
    live_prog = compile_selected_gqa_aot(
        query_heads=heads, kv_heads=kv_heads, selection_width=512, selection_groups=1, kv_format="fp8", live_rows=True
    )
    ref = torch.empty(live, heads, dim, device="cuda", dtype=torch.bfloat16)
    base_prog.launch(
        query[:live], pk_small, pv_small, None, None, table_small,
        requests[:live], selected[:live], positions[:live], None, None, ref,
        scalars=[1, 1, 1, dim ** -0.5, live, 1],
    )
    sentinel = torch.full((bucket, heads, dim), 42.0, device="cuda", dtype=torch.bfloat16)
    out = sentinel.clone()
    d_live = torch.tensor([live], device="cuda", dtype=torch.int32)
    live_prog.launch(
        query, pool_k, pool_v, None, None, table_big,
        requests, selected, positions, None, None, out, d_live,
        scalars=[tail_page + 1, 1, 1, dim ** -0.5, bucket, 1],
    )
    torch.cuda.synchronize()
    _bitwise_eq(out[:live], ref, "Step-5 selected_gqa big-pid >2 GiB")
    _bitwise_eq(out[live:], sentinel[live:], "Step-5 selected_gqa big-pid tail")
    del pool_k, pool_v

    # 2. Region scores with summary request parked past 2 GiB byte offset
    groups, capacity = 2, 131072
    req_bytes = capacity * 256  # 32 MiB per request
    tail_req = (1 << 31) // req_bytes + 2  # 66 requests -> >2.1 GiB
    small_sum = torch.randn(1, capacity, 256, device="cuda").to(torch.float8_e4m3fn)
    pool_sum = torch.empty((tail_req + 1, capacity, 256), device="cuda", dtype=torch.float8_e4m3fn)
    pool_sum[tail_req].copy_(small_sum[0])

    rs_q = torch.randn(bucket, groups, 4, 256, device="cuda", dtype=torch.bfloat16)
    rs_w = torch.randn(bucket, groups, 4, device="cuda", dtype=torch.float32)
    rs_pos = torch.full((bucket,), 128 * 8, device="cuda", dtype=torch.int64)
    rs_req_small = torch.zeros(live, device="cuda", dtype=torch.int32)
    rs_req_big = torch.full((bucket,), tail_req, device="cuda", dtype=torch.int32)
    rs_req_big[live:] = 999999

    rs_base = compile_region_scores_aot(groups=groups, capacity=capacity, live_rows=False)
    rs_live = compile_region_scores_aot(groups=groups, capacity=capacity, live_rows=True)
    rs_ref = torch.full((live, groups, capacity), -float("inf"), device="cuda", dtype=torch.float32)
    rs_base.launch(rs_q[:live], rs_w[:live], small_sum, rs_req_small, rs_pos[:live], rs_ref, scalars=[live, 1])
    rs_sentinel = torch.full((bucket, groups, capacity), 333.0, device="cuda", dtype=torch.float32)
    rs_out = rs_sentinel.clone()
    rs_live.launch(rs_q, rs_w, pool_sum, rs_req_big, rs_pos, rs_out, d_live, scalars=[bucket, tail_req + 1])
    torch.cuda.synchronize()
    _bitwise_eq(rs_out[:live], rs_ref, "Step-5 region_scores big-pid >2 GiB")
    _bitwise_eq(rs_out[live:], rs_sentinel[live:], "Step-5 region_scores big-pid tail")
    del pool_sum


# ---------------------------------------------------------------------------
# Muse Spark GPU Tests
# ---------------------------------------------------------------------------


@gpu_only
def test_gpu_muse_pointwise_and_router_live_rows():
    import torch
    from b12x.integration.cuteafd.muse import (
        NORMS,
        compile_attention_output_aot,
        compile_norm_aot,
        compile_residual_gate_aot,
        compile_route_select_aot,
        compile_router_aot,
        compile_softcap_aot,
    )

    torch.manual_seed(37310)
    d_live = torch.empty(1, device="cuda", dtype=torch.int32)

    # 1. Router (both multiband and scalar/tiled) across ALL buckets including bucket=96 vs exact-row
    router_x = torch.randn(96, 8192, device="cuda", dtype=torch.bfloat16)
    router_w = torch.randn(256, 8192, device="cuda", dtype=torch.float32)
    for label, kwargs in (("multiband", {}), ("scalar_tiled", {"scalar_max_rows": 8})):
        base_p = compile_router_aot(**kwargs, live_rows=False)
        live_p = compile_router_aot(**kwargs, live_rows=True)
        exact_refs = {}
        for live in (1, 3, 4, 7, 8, 16, 64, 96):
            r = torch.empty(live, 256, device="cuda", dtype=torch.float32)
            base_p.launch(router_x[:live], router_w, r, scalars=[live])
            torch.cuda.synchronize()
            exact_refs[live] = r

        for bucket in (1, 4, 8, 16, 64, 96):
            sentinel = torch.full((bucket, 256), 999.25, device="cuda", dtype=torch.float32)
            out = sentinel.clone()
            lives = [v for v in (0, 1, 3, 7, 16, 64, bucket) if v <= bucket] + [bucket + 5, -2]
            for live in lives:
                eff = max(0, min(live, bucket))
                x_in = router_x[:bucket].clone()
                if eff < bucket:
                    x_in[eff:] = float("nan")
                out.copy_(sentinel)
                d_live.fill_(live)
                live_p.launch(x_in, router_w, out, d_live, scalars=[bucket])
                torch.cuda.synchronize()
                if eff > 0:
                    _bitwise_eq(out[:eff], exact_refs[eff], f"muse_router {label} bucket={bucket} live={live}")
                _bitwise_eq(out[eff:], sentinel[eff:], f"muse_router {label} tail bucket={bucket} live={live}")
            out.copy_(sentinel)
            _launch_with_null_live(live_p, router_x[:bucket], router_w, out, scalars=[bucket])
            torch.cuda.synchronize()
            _bitwise_eq(out, exact_refs[bucket], f"muse_router {label} NULL bucket={bucket}")

        # Frozen CUDA graph replay at bucket=96
        sentinel96 = torch.full((96, 256), 999.25, device="cuda", dtype=torch.float32)
        out96 = sentinel96.clone()
        _capture_and_replay(
            lambda: live_p.launch(router_x, router_w, out96, d_live, scalars=[96]),
            d_live,
            [1, 0, 7, 16, 64, 96, 100, -1],
            lambda: out96.copy_(sentinel96),
            lambda live: (
                _bitwise_eq(out96[: max(0, min(live, 96))], exact_refs[96][: max(0, min(live, 96))]),
                _bitwise_eq(out96[max(0, min(live, 96)):], sentinel96[max(0, min(live, 96)):]),
            ),
        )

    # 2. Softcap (test with non-256-multiple vocab 202048 -> 202048 % 256 == 64!)
    bucket_sc, vocab = 16, 202048
    sc_in = torch.randn(bucket_sc, vocab, device="cuda", dtype=torch.float32)
    sc_base = compile_softcap_aot(vocab=vocab, live_rows=False)
    sc_live = compile_softcap_aot(vocab=vocab, live_rows=True)
    sc_sentinel = torch.full((bucket_sc, vocab), 777.0, device="cuda", dtype=torch.float32)
    sc_ref = sc_sentinel.clone()
    sc_base.launch(sc_in, sc_ref, scalars=[bucket_sc])
    torch.cuda.synchronize()
    sc_out = sc_sentinel.clone()
    for live in (0, 1, 3, 7, bucket_sc, bucket_sc + 3, -1):
        eff = max(0, min(live, bucket_sc))
        x_in = sc_in.clone()
        if eff < bucket_sc:
            x_in[eff:] = float("nan")
        sc_out.copy_(sc_sentinel)
        d_live.fill_(live)
        sc_live.launch(x_in, sc_out, d_live, scalars=[bucket_sc])
        torch.cuda.synchronize()
        _bitwise_eq(sc_out[:eff], sc_ref[:eff], f"muse_softcap live={live}")
        _bitwise_eq(sc_out[eff:], sc_sentinel[eff:], f"muse_softcap tail live={live}")
    sc_out.copy_(sc_sentinel)
    _launch_with_null_live(sc_live, sc_in, sc_out, scalars=[bucket_sc])
    torch.cuda.synchronize()
    _bitwise_eq(sc_out, sc_ref)
    _capture_and_replay(
        lambda: sc_live.launch(sc_in, sc_out, d_live, scalars=[bucket_sc]),
        d_live,
        [1, 0, 5, bucket_sc, bucket_sc + 2, -2],
        lambda: sc_out.copy_(sc_sentinel),
        lambda live: (
            _bitwise_eq(sc_out[: max(0, min(live, bucket_sc))], sc_ref[: max(0, min(live, bucket_sc))]),
            _bitwise_eq(sc_out[max(0, min(live, bucket_sc)):], sc_sentinel[max(0, min(live, bucket_sc)):]),
        ),
    )

    # 3. ResidualGate
    bucket = 96
    rg_res = torch.randn(bucket, 8192, device="cuda", dtype=torch.bfloat16)
    rg_x = torch.randn_like(rg_res)
    rg_a = torch.randn(8192, device="cuda", dtype=torch.float32)
    rg_b = torch.randn(8192, device="cuda", dtype=torch.float32)
    rg_base = compile_residual_gate_aot(live_rows=False)
    rg_live = compile_residual_gate_aot(live_rows=True)
    rg_sentinel = torch.full_like(rg_res, 33.5)
    rg_ref = rg_sentinel.clone()
    rg_base.launch(rg_res, rg_x, rg_a, rg_b, rg_ref, scalars=[bucket])
    torch.cuda.synchronize()
    rg_out = rg_sentinel.clone()
    for live in (0, 1, 7, 16, 64, bucket, bucket + 3, -2):
        eff = max(0, min(live, bucket))
        r_in, x_in = rg_res.clone(), rg_x.clone()
        if eff < bucket:
            r_in[eff:] = float("nan")
            x_in[eff:] = float("nan")
        rg_out.copy_(rg_sentinel)
        d_live.fill_(live)
        rg_live.launch(r_in, x_in, rg_a, rg_b, rg_out, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(rg_out[:eff], rg_ref[:eff])
        _bitwise_eq(rg_out[eff:], rg_sentinel[eff:])
    rg_out.copy_(rg_sentinel)
    _launch_with_null_live(rg_live, rg_res, rg_x, rg_a, rg_b, rg_out, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(rg_out, rg_ref)
    _capture_and_replay(
        lambda: rg_live.launch(rg_res, rg_x, rg_a, rg_b, rg_out, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 64, bucket],
        lambda: rg_out.copy_(rg_sentinel),
        lambda live: (
            _bitwise_eq(rg_out[:live], rg_ref[:live]),
            _bitwise_eq(rg_out[live:], rg_sentinel[live:]),
        ),
    )

    # 4. RouteSelect
    rs_logits = torch.randn(bucket, 256, device="cuda", dtype=torch.float32)
    rs_logits[0] = 0.0
    rs_bias = torch.randn(256, device="cuda", dtype=torch.float32) * 0.01
    rs_base = compile_route_select_aot(live_rows=False)
    rs_live = compile_route_select_aot(live_rows=True)
    sent_ids = torch.full((bucket, 8), -77, device="cuda", dtype=torch.int32)
    sent_w = torch.full((bucket, 8), 88.0, device="cuda", dtype=torch.float32)
    ref_ids, ref_w = sent_ids.clone(), sent_w.clone()
    rs_base.launch(rs_logits, rs_bias, ref_ids, ref_w, scalars=[bucket])
    torch.cuda.synchronize()
    out_ids, out_w = sent_ids.clone(), sent_w.clone()
    for live in (0, 1, 7, 16, 64, bucket, bucket + 5, -1):
        eff = max(0, min(live, bucket))
        l_in = rs_logits.clone()
        if eff < bucket:
            l_in[eff:] = float("nan")
        out_ids.copy_(sent_ids)
        out_w.copy_(sent_w)
        d_live.fill_(live)
        rs_live.launch(l_in, rs_bias, out_ids, out_w, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(out_ids[:eff], ref_ids[:eff])
        _bitwise_eq(out_w[:eff], ref_w[:eff])
        _bitwise_eq(out_ids[eff:], sent_ids[eff:])
        _bitwise_eq(out_w[eff:], sent_w[eff:])
    out_ids.copy_(sent_ids)
    out_w.copy_(sent_w)
    _launch_with_null_live(rs_live, rs_logits, rs_bias, out_ids, out_w, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(out_ids, ref_ids)
    _bitwise_eq(out_w, ref_w)
    _capture_and_replay(
        lambda: rs_live.launch(rs_logits, rs_bias, out_ids, out_w, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 64, bucket],
        lambda: (out_ids.copy_(sent_ids), out_w.copy_(sent_w)),
        lambda live: (
            _bitwise_eq(out_ids[:live], ref_ids[:live]),
            _bitwise_eq(out_w[:live], ref_w[:live]),
            _bitwise_eq(out_ids[live:], sent_ids[live:]),
            _bitwise_eq(out_w[live:], sent_w[live:]),
        ),
    )

    # 5. All 7 Muse norms
    for op, (width, mode, _eps) in NORMS.items():
        nx = torch.randn(bucket, width, device="cuda", dtype=torch.bfloat16)
        nw = torch.randn(width, device="cuda", dtype=torch.bfloat16)
        nb = compile_norm_aot(op=op, live_rows=False)
        nl = compile_norm_aot(op=op, live_rows=True)
        nsent = torch.full_like(nx, 44.5)
        nref = nsent.clone()
        args_b = (nx, nref) if mode == "weightless" else (nx, nw, nref)
        nb.launch(*args_b, scalars=[bucket])
        torch.cuda.synchronize()
        nout = nsent.clone()
        for live in (0, 1, 7, 16, 64, bucket, bucket + 2, -3):
            eff = max(0, min(live, bucket))
            x_in = nx.clone()
            if eff < bucket:
                x_in[eff:] = float("nan")
            nout.copy_(nsent)
            d_live.fill_(live)
            args_l = (x_in, nout, d_live) if mode == "weightless" else (x_in, nw, nout, d_live)
            nl.launch(*args_l, scalars=[bucket])
            torch.cuda.synchronize()
            _bitwise_eq(nout[:eff], nref[:eff], f"muse_{op} live={live}")
            _bitwise_eq(nout[eff:], nsent[eff:], f"muse_{op} tail live={live}")
        nout.copy_(nsent)
        args_n = (nx, nout) if mode == "weightless" else (nx, nw, nout)
        _launch_with_null_live(nl, *args_n, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(nout, nref, f"muse_{op} NULL")
        _capture_and_replay(
            lambda args=((nx, nout, d_live) if mode == "weightless" else (nx, nw, nout, d_live)), prog=nl: prog.launch(*args, scalars=[bucket]),
            d_live,
            [1, 0, 7, bucket],
            lambda o=nout, s=nsent: o.copy_(s),
            lambda live, o=nout, r=nref, s=nsent: (_bitwise_eq(o[:live], r[:live]), _bitwise_eq(o[live:], s[live:])),
        )

    # 6. AttentionOutput (h64 & h128)
    for heads in (64, 128):
        ao_x = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
        ao_g = torch.randn(bucket, heads * 64, device="cuda", dtype=torch.bfloat16)
        ao_b = compile_attention_output_aot(heads=heads, live_rows=False)
        ao_l = compile_attention_output_aot(heads=heads, live_rows=True)
        ao_sent = torch.full((bucket, heads * 64), 55.5, device="cuda", dtype=torch.bfloat16)
        ao_ref = ao_sent.clone()
        ao_b.launch(ao_x, ao_g, ao_ref, scalars=[bucket])
        torch.cuda.synchronize()
        ao_out = ao_sent.clone()
        for live in (0, 1, 7, 64, bucket, bucket + 4, -1):
            eff = max(0, min(live, bucket))
            x_in, g_in = ao_x.clone(), ao_g.clone()
            if eff < bucket:
                x_in[eff:] = float("nan")
                g_in[eff:] = float("nan")
            ao_out.copy_(ao_sent)
            d_live.fill_(live)
            ao_l.launch(x_in, g_in, ao_out, d_live, scalars=[bucket])
            torch.cuda.synchronize()
            _bitwise_eq(ao_out[:eff], ao_ref[:eff])
            _bitwise_eq(ao_out[eff:], ao_sent[eff:])
        ao_out.copy_(ao_sent)
        _launch_with_null_live(ao_l, ao_x, ao_g, ao_out, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(ao_out, ao_ref)
        _capture_and_replay(
            lambda prog=ao_l: prog.launch(ao_x, ao_g, ao_out, d_live, scalars=[bucket]),
            d_live,
            [1, 0, 7, bucket],
            lambda: ao_out.copy_(ao_sent),
            lambda live: (_bitwise_eq(ao_out[:live], ao_ref[:live]), _bitwise_eq(ao_out[live:], ao_sent[live:])),
        )


@gpu_only
def test_gpu_muse_softcap_and_residual_gate_bucket256_bounded_live_rows():
    """Verify bounded grid-stride softcap (vocab=202048, 864-CTA vec4) & residual_gate (2048-CTA) at bucket=256."""
    import torch
    from b12x.integration.cuteafd.muse import compile_residual_gate_aot, compile_softcap_aot

    torch.manual_seed(37315)
    d_live = torch.empty(1, device="cuda", dtype=torch.int32)

    # 1. Softcap: bucket=256, vocab=202048 -> 50,512 vec4 blocks capped to 864 CTAs (~59 iters at live=256).
    bucket, vocab = 256, 202048
    sc_in = torch.randn(bucket, vocab, device="cuda", dtype=torch.float32)
    sc_base = compile_softcap_aot(vocab=vocab, live_rows=False)
    sc_live = compile_softcap_aot(vocab=vocab, live_rows=True)
    sc_sentinel = torch.full((bucket, vocab), 777.0, device="cuda", dtype=torch.float32)
    sc_ref = sc_sentinel.clone()
    sc_base.launch(sc_in, sc_ref, scalars=[bucket])
    torch.cuda.synchronize()

    sc_out = sc_sentinel.clone()
    sc_poison = sc_in.clone()
    for live in (0, 1, 7, 64, 256, 260, -2):
        eff = max(0, min(live, bucket))
        sc_poison.copy_(sc_in)
        if eff < bucket:
            sc_poison[eff:] = float("nan")
        sc_out.copy_(sc_sentinel)
        d_live.fill_(live)
        sc_live.launch(sc_poison, sc_out, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(sc_out[:eff], sc_ref[:eff], f"muse_softcap b256 live={live}")
        _bitwise_eq(sc_out[eff:], sc_sentinel[eff:], f"muse_softcap b256 tail live={live}")

    sc_out.copy_(sc_sentinel)
    _launch_with_null_live(sc_live, sc_in, sc_out, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(sc_out, sc_ref, "muse_softcap b256 NULL")

    # rows=0 must be a clean no-op
    sc_out.copy_(sc_sentinel)
    d_live.fill_(1)
    sc_live.launch(sc_in, sc_out, d_live, scalars=[0])
    torch.cuda.synchronize()
    _bitwise_eq(sc_out, sc_sentinel, "muse_softcap rows=0")

    _capture_and_replay(
        lambda: sc_live.launch(sc_in, sc_out, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 64, 256, 260, -1],
        lambda: sc_out.copy_(sc_sentinel),
        lambda live: (
            _bitwise_eq(sc_out[: max(0, min(live, bucket))], sc_ref[: max(0, min(live, bucket))]),
            _bitwise_eq(sc_out[max(0, min(live, bucket)):], sc_sentinel[max(0, min(live, bucket)):]),
        ),
    )
    del sc_in, sc_sentinel, sc_ref, sc_out, sc_poison

    # 1b. Softcap non-multiple-of-4 vocab tail coverage (vocab=259 -> exercises scalar tail + vec4 body)
    tail_bucket, tail_vocab = 16, 259
    t_in = torch.randn(tail_bucket, tail_vocab, device="cuda", dtype=torch.float32)
    t_base = compile_softcap_aot(vocab=tail_vocab, live_rows=False)
    t_live = compile_softcap_aot(vocab=tail_vocab, live_rows=True)
    t_sent = torch.full((tail_bucket, tail_vocab), 555.0, device="cuda", dtype=torch.float32)
    t_ref = t_sent.clone()
    t_base.launch(t_in, t_ref, scalars=[tail_bucket])
    torch.cuda.synchronize()
    t_out = t_sent.clone()
    for live in (0, 1, 2, 3, 7, tail_bucket):
        eff = max(0, min(live, tail_bucket))
        p_in = t_in.clone()
        if eff < tail_bucket:
            p_in[eff:] = float("nan")
        t_out.copy_(t_sent)
        d_live.fill_(live)
        t_live.launch(p_in, t_out, d_live, scalars=[tail_bucket])
        torch.cuda.synchronize()
        _bitwise_eq(t_out[:eff], t_ref[:eff], f"muse_softcap vocab259 live={live}")
        _bitwise_eq(t_out[eff:], t_sent[eff:], f"muse_softcap vocab259 tail live={live}")

    # 2. ResidualGate: bucket=256 -> 8,192 total blocks capped to 2,048 CTAs (4 iters at live=256).
    rg_res = torch.randn(bucket, 8192, device="cuda", dtype=torch.bfloat16)
    rg_x = torch.randn_like(rg_res)
    rg_a = torch.randn(8192, device="cuda", dtype=torch.float32)
    rg_b = torch.randn(8192, device="cuda", dtype=torch.float32)
    rg_base = compile_residual_gate_aot(live_rows=False)
    rg_live = compile_residual_gate_aot(live_rows=True)
    rg_sentinel = torch.full_like(rg_res, 33.5)
    rg_ref = rg_sentinel.clone()
    rg_base.launch(rg_res, rg_x, rg_a, rg_b, rg_ref, scalars=[bucket])
    torch.cuda.synchronize()

    rg_out = rg_sentinel.clone()
    r_in, x_in = rg_res.clone(), rg_x.clone()
    for live in (0, 1, 7, 64, 256, 260, -2):
        eff = max(0, min(live, bucket))
        r_in.copy_(rg_res)
        x_in.copy_(rg_x)
        if eff < bucket:
            r_in[eff:] = float("nan")
            x_in[eff:] = float("nan")
        rg_out.copy_(rg_sentinel)
        d_live.fill_(live)
        rg_live.launch(r_in, x_in, rg_a, rg_b, rg_out, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(rg_out[:eff], rg_ref[:eff], f"muse_residual_gate b256 live={live}")
        _bitwise_eq(rg_out[eff:], rg_sentinel[eff:], f"muse_residual_gate b256 tail live={live}")

    rg_out.copy_(rg_sentinel)
    _launch_with_null_live(rg_live, rg_res, rg_x, rg_a, rg_b, rg_out, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(rg_out, rg_ref, "muse_residual_gate b256 NULL")

    rg_out.copy_(rg_sentinel)
    d_live.fill_(1)
    rg_live.launch(rg_res, rg_x, rg_a, rg_b, rg_out, d_live, scalars=[0])
    torch.cuda.synchronize()
    _bitwise_eq(rg_out, rg_sentinel, "muse_residual_gate rows=0")

    _capture_and_replay(
        lambda: rg_live.launch(rg_res, rg_x, rg_a, rg_b, rg_out, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 64, 256, 260, -1],
        lambda: rg_out.copy_(rg_sentinel),
        lambda live: (
            _bitwise_eq(rg_out[: max(0, min(live, bucket))], rg_ref[: max(0, min(live, bucket))]),
            _bitwise_eq(rg_out[max(0, min(live, bucket)):], rg_sentinel[max(0, min(live, bucket)):]),
        ),
    )


@gpu_only
@pytest.mark.parametrize(
    "heads,kind,kv_cache",
    [
        (128, "swa", "bf16"),
        (128, "swa", "fp8"),
        (128, "swa", "i8"),
        (64, "swa", "bf16"),
        (128, "full", "bf16"),
        (128, "full", "fp8"),
        (128, "full", "i8"),
        (128, "full", "i8:i4"),
        (128, "full", "i4"),
        (64, "full", "fp8"),
    ],
)
def test_gpu_muse_qk_norm_rope_live_rows(heads, kind, kv_cache):
    import torch
    from b12x.integration.cuteafd._muse_attention import _record_bytes
    from b12x.integration.cuteafd.muse import compile_qk_norm_rope_aot

    torch.manual_seed(37311 + heads + len(kv_cache))
    bucket, kv_heads = 96, heads // 8
    rec_bytes = _record_bytes(kv_heads, kind, kv_cache)
    q_raw = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
    k_raw = torch.randn(bucket, kv_heads, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(bucket, kv_heads, 64, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(bucket, device="cuda", dtype=torch.int64)
    cos = torch.randn(bucket + 8, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(bucket + 8, 32, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(bucket, device="cuda", dtype=torch.int64) * 2 + 1
    slots[2] = -1  # active negative slot -> Q written, KV untouched!

    base_p = compile_qk_norm_rope_aot(heads=heads, kind=kind, kv_cache=kv_cache, live_rows=False)
    live_p = compile_qk_norm_rope_aot(heads=heads, kind=kind, kv_cache=kv_cache, live_rows=True)

    q_sent = torch.full((bucket, heads, 64), 66.5, device="cuda", dtype=torch.bfloat16)
    if kv_cache == "bf16":
        kv_sent = torch.full((bucket * 2 + 4, rec_bytes // 2), -17.0, device="cuda", dtype=torch.bfloat16)
    else:
        kv_sent = torch.full((bucket * 2 + 4, rec_bytes), 0xA5, device="cuda", dtype=torch.uint8)

    ref_by_live = {}
    for live in (1, 7, 16, 64, bucket):
        rq, rkv = q_sent[:live].clone(), kv_sent.clone()
        base_p.launch(q_raw[:live], k_raw[:live], v[:live], positions[:live], cos, sin, slots[:live], rq, rkv,
                      scalars=[live])
        torch.cuda.synchronize()
        ref_by_live[live] = (rq, rkv)

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    qo, kvo = q_sent.clone(), kv_sent.clone()

    for live in (0, 1, 7, 16, 64, bucket, bucket + 5, -3):
        eff = max(0, min(live, bucket))
        qr_in, kr_in, v_in, pos_in, sl_in = q_raw.clone(), k_raw.clone(), v.clone(), positions.clone(), slots.clone()
        if eff < bucket:
            qr_in[eff:] = float("nan")
            kr_in[eff:] = float("nan")
            v_in[eff:] = float("nan")
            pos_in[eff:] = 99999999
            sl_in[eff:] = 99999999
        qo.copy_(q_sent)
        kvo.copy_(kv_sent)
        d_live.fill_(live)
        live_p.launch(qr_in, kr_in, v_in, pos_in, cos, sin, sl_in, qo, kvo, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        if eff > 0:
            _bitwise_eq(qo[:eff], ref_by_live[eff][0], f"qk_norm {kind} {kv_cache} q live={live}")
            _bitwise_eq(kvo, ref_by_live[eff][1], f"qk_norm {kind} {kv_cache} kv live={live}")
        else:
            _bitwise_eq(kvo, kv_sent, f"qk_norm {kind} {kv_cache} kv live=0")
        _bitwise_eq(qo[eff:], q_sent[eff:], f"qk_norm {kind} {kv_cache} q tail live={live}")

    qo.copy_(q_sent)
    kvo.copy_(kv_sent)
    _launch_with_null_live(live_p, q_raw, k_raw, v, positions, cos, sin, slots, qo, kvo, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(qo, ref_by_live[bucket][0])
    _bitwise_eq(kvo, ref_by_live[bucket][1])

    _capture_and_replay(
        lambda: live_p.launch(q_raw, k_raw, v, positions, cos, sin, slots, qo, kvo, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 16, 64, bucket, bucket + 2, -1],
        lambda: (qo.copy_(q_sent), kvo.copy_(kv_sent)),
        lambda live: (
            _bitwise_eq(qo[: max(0, min(live, bucket))], ref_by_live[bucket][0][: max(0, min(live, bucket))]),
            _bitwise_eq(qo[max(0, min(live, bucket)):], q_sent[max(0, min(live, bucket)):]),
            _bitwise_eq(kvo, kv_sent if max(0, min(live, bucket)) == 0 else ref_by_live[max(0, min(live, bucket))][1]),
        ),
    )


@gpu_only
@pytest.mark.parametrize("fmt", ["bf16", "nvfp4", "fp8"])
def test_gpu_muse_tp_combine_live_rows(fmt):
    import torch
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes

    torch.manual_seed(37312 + len(fmt))
    bucket, width, topk, ranks = 16, 4096, 8, 2
    stride = partial_row_bytes(width, fmt)
    if fmt == "bf16":
        rank_bufs = [torch.randn(bucket, topk, width, device="cuda", dtype=torch.bfloat16) for _ in range(ranks)]
    else:
        rank_bufs = [torch.randint(0, 256, (bucket, topk, stride), device="cuda", dtype=torch.uint8) for _ in range(ranks)]
    rank_regions = torch.tensor([b.data_ptr() for b in rank_bufs], device="cuda", dtype=torch.int64)
    weights = torch.rand(bucket, topk, device="cuda", dtype=torch.float32)
    norm = torch.randn(width, device="cuda", dtype=torch.bfloat16) * 0.1
    row_map = torch.arange(bucket, device="cuda", dtype=torch.int32).to(torch.uint32)

    base_p = compile_tp_combine_aot(format=fmt, width=width, topk=topk, live_rows=False)
    live_p = compile_tp_combine_aot(format=fmt, width=width, topk=topk, live_rows=True)
    sentinel = torch.full((bucket, width), 77.5, device="cuda", dtype=torch.bfloat16)
    ref = sentinel.clone()
    base_p.launch(rank_regions, row_map, weights, norm, ref, scalars=[ranks, bucket, bucket])
    torch.cuda.synchronize()

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    out = sentinel.clone()

    def _poison_rank_bufs(inactive_regions):
        bufs = [b.clone() for b in rank_bufs]
        for r in inactive_regions:
            for b in bufs:
                if fmt == "bf16":
                    b[r].fill_(float("nan"))
                else:
                    b[r].fill_(0xFF)
        table = torch.tensor([b.data_ptr() for b in bufs], device="cuda", dtype=torch.int64)
        return bufs, table

    # Case 1: Full-capacity identity map (OnboardedExperts::tables_for pattern: row_map[i] == i).
    for live in (0, 1, 5, 11, bucket, bucket + 4, -2):
        eff = max(0, min(live, bucket))
        p_bufs, p_table = _poison_rank_bufs(range(eff, bucket))
        w_in = weights.clone()
        if eff < bucket:
            w_in[eff:] = float("nan")
        out.copy_(sentinel)
        d_live.fill_(live)
        live_p.launch(p_table, row_map, w_in, norm, out, d_live, scalars=[ranks, bucket, bucket])
        torch.cuda.synchronize()
        _bitwise_eq(out[:eff], ref[:eff], f"tp_combine {fmt} identity live={live}")
        _bitwise_eq(out[eff:], sentinel[eff:], f"tp_combine {fmt} identity tail live={live}")
        del p_bufs

    # Case 2: live <= 0 early exit before touching row_map (even zero-filled row_map with poisoned buffers).
    zero_map = torch.zeros(bucket, device="cuda", dtype=torch.uint32)
    for live in (0, -2):
        p_bufs, p_table = _poison_rank_bufs(range(bucket))
        w_nan = torch.full_like(weights, float("nan"))
        out.copy_(sentinel)
        d_live.fill_(live)
        live_p.launch(p_table, zero_map, w_nan, norm, out, d_live, scalars=[ranks, bucket, bucket])
        torch.cuda.synchronize()
        _bitwise_eq(out, sentinel, f"tp_combine {fmt} live={live} zero_map untouched")
        del p_bufs

    # Case 3: Review #920 exact counterexample — live=2, row_map=[2, 0, 1] where physical region 2 (>= live!)
    # owns logical output row 1, region 1 owns row 0, and region 0 owns inactive row 2.
    rm_920 = torch.tensor([2, 0, 1], device="cuda", dtype=torch.uint32)
    ref_920 = sentinel[:3].clone()
    active_920 = [b[1:3].contiguous() for b in rank_bufs]
    active_920_table = torch.tensor([b.data_ptr() for b in active_920], device="cuda", dtype=torch.int64)
    base_p.launch(
        active_920_table,
        torch.tensor([0, 1], device="cuda", dtype=torch.uint32),
        weights[:2],
        norm,
        ref_920,
        scalars=[ranks, 2, 2],
    )
    torch.cuda.synchronize()
    p_bufs_920, p_table_920 = _poison_rank_bufs([0])
    w_920 = weights[:3].clone()
    w_920[2] = float("nan")
    out_920 = sentinel[:3].clone()
    d_live.fill_(2)
    live_p.launch(p_table_920, rm_920, w_920, norm, out_920, d_live, scalars=[ranks, 3, 3])
    torch.cuda.synchronize()
    _bitwise_eq(out_920[:2], ref_920[:2], f"tp_combine {fmt} review-920 [2,0,1] live=2 active")
    _bitwise_eq(out_920[2:], sentinel[2:3], f"tp_combine {fmt} review-920 [2,0,1] live=2 tail")
    del p_bufs_920, active_920

    # Case 4: Permuted row_map with live entries at high physical regions (>= live) + invalid-map sentinels
    # (0xFFFFFFFF / -1 sign-extension hazard, 0x80000000, bucket, 0x7FFFFFFF) in inactive/padded slots.
    perm_entries = [
        2,           # region 0 -> row 2
        0,           # region 1 -> row 0
        1,           # region 2 -> row 1 (region 2 >= live when live=2!)
        0xFFFFFFFF,  # region 3 -> invalid sentinel (-1 if sign-extended)
        0x80000000,  # region 4 -> invalid sentinel (INT32_MIN if sign-extended)
        bucket,      # region 5 -> out-of-range sentinel (== rows)
        0x7FFFFFFF,  # region 6 -> out-of-range sentinel (INT32_MAX)
        7,           # region 7 -> row 7
        4,           # region 8 -> row 4 (region 8 >= live when live=5!)
        0xFFFFFFFF,  # region 9 -> invalid sentinel
        3,           # region 10 -> row 3 (region 10 >= live when live=5!)
        0xFFFFFFFF,  # region 11 -> invalid sentinel
        6,           # region 12 -> row 6
        5,           # region 13 -> row 5
        0xFFFFFFFF,  # region 14 -> invalid sentinel
        0xFFFFFFFF,  # region 15 -> invalid sentinel
    ]
    perm_map = torch.tensor(perm_entries, device="cuda", dtype=torch.int64).to(torch.uint32)
    for live in (0, 1, 2, 5, 8, bucket, bucket + 4, -3):
        eff = max(0, min(live, bucket))
        active_pairs = [(reg, row) for reg, row in enumerate(perm_entries) if 0 <= row < eff]
        inactive_regs = [reg for reg, row in enumerate(perm_entries) if not (0 <= row < eff)]
        p_bufs, p_table = _poison_rank_bufs(inactive_regs)
        w_in = weights.clone()
        if eff < bucket:
            w_in[eff:] = float("nan")
        ref_perm = sentinel.clone()
        if active_pairs:
            act_regs = [reg for reg, _ in active_pairs]
            act_rows = torch.tensor([row for _, row in active_pairs], device="cuda", dtype=torch.uint32)
            act_bufs = [b[act_regs].contiguous() for b in rank_bufs]
            act_table = torch.tensor([b.data_ptr() for b in act_bufs], device="cuda", dtype=torch.int64)
            base_p.launch(act_table, act_rows, weights, norm, ref_perm, scalars=[ranks, len(active_pairs), bucket])
            torch.cuda.synchronize()
            del act_bufs
        out.copy_(sentinel)
        d_live.fill_(live)
        live_p.launch(p_table, perm_map, w_in, norm, out, d_live, scalars=[ranks, bucket, bucket])
        torch.cuda.synchronize()
        _bitwise_eq(out, ref_perm, f"tp_combine {fmt} permuted+sentinels live={live}")
        # Confirm every non-mapped row and every row >= eff stayed strictly at canary sentinel.
        written_rows = {row for _, row in active_pairs}
        for r in range(bucket):
            if r not in written_rows:
                _bitwise_eq(out[r : r + 1], sentinel[r : r + 1], f"tp_combine {fmt} perm untouched row={r} live={live}")
        del p_bufs

    # Case 5: Partial ascending region_rows < bucket with row_map entries straddling live.
    sub_map = torch.tensor([1, 3, 5, 9, 12], device="cuda", dtype=torch.uint32)
    ref_sub = sentinel.clone()
    base_p.launch(rank_regions, sub_map[:3], weights, norm, ref_sub, scalars=[ranks, 3, 6])
    torch.cuda.synchronize()
    out.copy_(sentinel)
    d_live.fill_(6)
    live_p.launch(rank_regions, sub_map, weights, norm, out, d_live, scalars=[ranks, 5, bucket])
    torch.cuda.synchronize()
    _bitwise_eq(out, ref_sub, f"tp_combine {fmt} partial ascending map")

    # Case 6: NULL fallback (identity map AND permuted map with 0xFFFFFFFF sentinels).
    out.copy_(sentinel)
    _launch_with_null_live(live_p, rank_regions, row_map, weights, norm, out, scalars=[ranks, bucket, bucket])
    torch.cuda.synchronize()
    _bitwise_eq(out, ref)

    active_all_pairs = [(reg, row) for reg, row in enumerate(perm_entries) if 0 <= row < bucket]
    ref_perm_full = sentinel.clone()
    act_all_bufs = [b[[reg for reg, _ in active_all_pairs]].contiguous() for b in rank_bufs]
    act_all_table = torch.tensor([b.data_ptr() for b in act_all_bufs], device="cuda", dtype=torch.int64)
    base_p.launch(
        act_all_table,
        torch.tensor([row for _, row in active_all_pairs], device="cuda", dtype=torch.uint32),
        weights,
        norm,
        ref_perm_full,
        scalars=[ranks, len(active_all_pairs), bucket],
    )
    torch.cuda.synchronize()
    out.copy_(sentinel)
    _launch_with_null_live(live_p, rank_regions, perm_map, weights, norm, out, scalars=[ranks, bucket, bucket])
    torch.cuda.synchronize()
    _bitwise_eq(out, ref_perm_full, f"tp_combine {fmt} NULL permuted+sentinels")
    del act_all_bufs

    # Case 7: Frozen CUDA graph replay (both identity map and permuted+sentinel map).
    _capture_and_replay(
        lambda: live_p.launch(rank_regions, row_map, weights, norm, out, d_live, scalars=[ranks, bucket, bucket]),
        d_live,
        [1, 0, 5, bucket, bucket + 3, -1],
        lambda: out.copy_(sentinel),
        lambda live: (
            _bitwise_eq(out[: max(0, min(live, bucket))], ref[: max(0, min(live, bucket))]),
            _bitwise_eq(out[max(0, min(live, bucket)):], sentinel[max(0, min(live, bucket)):]),
        ),
    )

    def _check_perm_live(live):
        eff = max(0, min(live, bucket))
        written = {row for row in perm_entries if 0 <= row < eff}
        for r in range(bucket):
            expected = ref_perm_full[r : r + 1] if r in written else sentinel[r : r + 1]
            _bitwise_eq(out[r : r + 1], expected, f"tp_combine {fmt} graph perm row={r} live={live}")

    _capture_and_replay(
        lambda: live_p.launch(rank_regions, perm_map, weights, norm, out, d_live, scalars=[ranks, bucket, bucket]),
        d_live,
        [2, 0, 1, 5, 8, bucket, bucket + 3, -1],
        lambda: out.copy_(sentinel),
        _check_perm_live,
    )


def _make_muse_kv_records(rows, kv_heads, kind, kv_cache, seed):
    import torch
    from b12x.integration.cuteafd._muse_attention import _record_bytes
    from b12x.integration.cuteafd.muse import compile_qk_norm_rope_aot

    g = torch.Generator(device="cuda").manual_seed(seed)
    heads = kv_heads * 8
    q_raw = torch.randn(rows, heads, 64, device="cuda", generator=g, dtype=torch.bfloat16)
    k_raw = torch.randn(rows, kv_heads, 64, device="cuda", generator=g, dtype=torch.bfloat16)
    v = torch.randn(rows, kv_heads, 64, device="cuda", generator=g, dtype=torch.bfloat16)
    pos = torch.arange(rows, device="cuda", dtype=torch.int64)
    cos = torch.ones(rows + 8, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.zeros(rows + 8, 32, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    rec_bytes = _record_bytes(kv_heads, kind, kv_cache)
    qo = torch.empty_like(q_raw)
    if kv_cache == "bf16":
        kv = torch.zeros(rows, rec_bytes // 2, device="cuda", dtype=torch.bfloat16)
    else:
        kv = torch.zeros(rows, rec_bytes, device="cuda", dtype=torch.uint8)
    compile_qk_norm_rope_aot(heads=heads, kind=kind, kv_cache=kv_cache).launch(
        q_raw, k_raw, v, pos, cos, sin, slots, qo, kv, scalars=[rows]
    )
    torch.cuda.synchronize()
    return kv


@gpu_only
@pytest.mark.parametrize(
    "heads,kind,kv_cache,max_splits,split_chunk",
    [
        (128, "full", "bf16", 1, 0),
        (128, "full", "fp8", 1, 0),
        (128, "full", "i8", 1, 0),
        (128, "full", "i8:i4", 1, 0),
        (128, "full", "i4", 1, 0),
        (128, "full", "bf16", 32, 1024),
        (128, "full", "i8", 32, 1024),
        (64, "full", "bf16", 32, 1024),
        (128, "swa", "bf16", 1, 0),
        (128, "swa", "fp8", 1, 0),
        (128, "swa", "i8", 1, 0),
        (128, "swa", "bf16", 2, 1024),
        (128, "swa", "i8", 2, 1024),
        (64, "swa", "bf16", 2, 1024),
    ],
)
def test_gpu_muse_attention_decode_live_rows(heads, kind, kv_cache, max_splits, split_chunk):
    """Verify Muse decode attention (full & swa, unsplit & split-K, all KV formats) with M-burst boundary & bucket=96 invariance."""
    import torch
    from b12x.integration.cuteafd._muse_attention import (
        attention_scratch_bytes,
        compile_attention_aot,
    )

    torch.manual_seed(37320 + heads + max_splits + len(kv_cache))
    bucket, kv_heads, ring_rows = 96, heads // 8, 2176
    # Use long enough history to exercise multi-split (> 1024 keys) when max_splits > 1!
    history = 1280 if max_splits > 1 else 128
    end = history + bucket
    records = _make_muse_kv_records(end, kv_heads, kind, kv_cache, seed=37320 + len(kv_cache))
    q = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
    # Contiguous positions across the live_rows boundary explicitly stress M-burst coalescing (rem_rows = live_rows - row0)!
    positions = torch.arange(history, end, device="cuda", dtype=torch.int64)

    base_p = compile_attention_aot(
        heads=heads, kind=kind, route="decode", ring_rows=ring_rows, kv_cache=kv_cache,
        max_splits=max_splits, split_chunk=split_chunk, live_rows=False,
    )
    live_p = compile_attention_aot(
        heads=heads, kind=kind, route="decode", ring_rows=ring_rows, kv_cache=kv_cache,
        max_splits=max_splits, split_chunk=split_chunk, live_rows=True,
    )
    scratch = torch.empty(attention_scratch_bytes(heads, bucket, max_splits), device="cuda", dtype=torch.uint8)
    sentinel = torch.full((bucket, heads, 64), 88.5, device="cuda", dtype=torch.bfloat16)

    if kind == "full":
        num_pages = (end + 63) // 64
        cache = torch.zeros(num_pages * 64, records.shape[1], device="cuda", dtype=records.dtype)
        cache[:end].copy_(records)
        # Per-row page table (table_stride > 0) so M-burst page-table matching is exercised too!
        table_stride = num_pages
        page_table = torch.arange(num_pages, device="cuda", dtype=torch.int32).unsqueeze(0).expand(bucket, -1).contiguous()
        eff_splits = max_splits if max_splits > 1 else 1

        ref_by_live = {}
        for live in (1, 3, 7, 16, 64, bucket):
            r_out = sentinel[:live].clone()
            r_scr = torch.empty(attention_scratch_bytes(heads, live, max_splits), device="cuda", dtype=torch.uint8)
            base_p.launch(q[:live], cache, positions[:live], page_table[:live], r_out, r_scr,
                          scalars=[live, table_stride, eff_splits])
            torch.cuda.synchronize()
            ref_by_live[live] = r_out

        d_live = torch.empty(1, device="cuda", dtype=torch.int32)
        out = sentinel.clone()

        # First test contiguous-position M-burst boundary (padded rows keep contiguous positions & identical table!)
        for live in (0, 1, 3, 7, 16, 64, bucket, bucket + 5, -2):
            eff = max(0, min(live, bucket))
            out.copy_(sentinel)
            d_live.fill_(live)
            live_p.launch(q, cache, positions, page_table, out, scratch, d_live,
                          scalars=[bucket, table_stride, eff_splits])
            torch.cuda.synchronize()
            if eff > 0:
                _bitwise_eq(out[:eff], ref_by_live[eff], f"muse_full {kv_cache} sp={max_splits} contig live={live}")
            _bitwise_eq(out[eff:], sentinel[eff:], f"muse_full {kv_cache} sp={max_splits} contig tail live={live}")

        # Second test poisoned padded rows (NaN q, OOB page_table, bogus positions)
        for live in (0, 1, 3, 16):
            q_in, pos_in, pt_in = q.clone(), positions.clone(), page_table.clone()
            q_in[live:] = float("nan")
            pos_in[live:] = 99999999
            pt_in[live:] = 99999999
            out.copy_(sentinel)
            d_live.fill_(live)
            live_p.launch(q_in, cache, pos_in, pt_in, out, scratch, d_live,
                          scalars=[bucket, table_stride, eff_splits])
            torch.cuda.synchronize()
            if live > 0:
                _bitwise_eq(out[:live], ref_by_live[live])
            _bitwise_eq(out[live:], sentinel[live:])

        # NULL fallback
        out.copy_(sentinel)
        _launch_with_null_live(live_p, q, cache, positions, page_table, out, scratch,
                               scalars=[bucket, table_stride, eff_splits])
        torch.cuda.synchronize()
        _bitwise_eq(out, ref_by_live[bucket])

        # Frozen CUDA graph replay
        _capture_and_replay(
            lambda: live_p.launch(q, cache, positions, page_table, out, scratch, d_live,
                                  scalars=[bucket, table_stride, eff_splits]),
            d_live,
            [1, 0, 3, 7, 16, 64, bucket, bucket + 2, -1],
            lambda: out.copy_(sentinel),
            lambda live: (
                _bitwise_eq(out[: max(0, min(live, bucket))], ref_by_live[bucket][: max(0, min(live, bucket))]),
                _bitwise_eq(out[max(0, min(live, bucket)):], sentinel[max(0, min(live, bucket)):]),
            ),
        )
    else:
        ring = torch.zeros(ring_rows, records.shape[1], device="cuda", dtype=records.dtype)
        prior = torch.arange(max(0, history - 2048), history, device="cuda")
        ring[prior % ring_rows] = records[prior]
        kv_step = records[history:].contiguous()
        ring_slots = positions % ring_rows
        seq_first = torch.zeros(bucket, device="cuda", dtype=torch.int32)

        ref_by_live = {}
        for live in (1, 3, 7, 16, 64, bucket):
            r_out = sentinel[:live].clone()
            r_scr = torch.empty(attention_scratch_bytes(heads, live, max_splits), device="cuda", dtype=torch.uint8)
            base_p.launch(q[:live], kv_step[:live], ring, positions[:live], ring_slots[:live], seq_first[:live],
                          r_out, r_scr, scalars=[live])
            torch.cuda.synchronize()
            ref_by_live[live] = r_out

        d_live = torch.empty(1, device="cuda", dtype=torch.int32)
        out = sentinel.clone()

        # Contiguous M-burst boundary test
        for live in (0, 1, 3, 7, 16, 64, bucket, bucket + 4, -3):
            eff = max(0, min(live, bucket))
            out.copy_(sentinel)
            d_live.fill_(live)
            live_p.launch(q, kv_step, ring, positions, ring_slots, seq_first, out, scratch, d_live, scalars=[bucket])
            torch.cuda.synchronize()
            if eff > 0:
                _bitwise_eq(out[:eff], ref_by_live[eff], f"muse_swa {kv_cache} sp={max_splits} contig live={live}")
            _bitwise_eq(out[eff:], sentinel[eff:], f"muse_swa {kv_cache} sp={max_splits} contig tail live={live}")

        # Poisoned padded rows test
        for live in (0, 1, 3, 16):
            q_in, pos_in, rs_in, sf_in = q.clone(), positions.clone(), ring_slots.clone(), seq_first.clone()
            q_in[live:] = float("nan")
            pos_in[live:] = 99999999
            rs_in[live:] = 99999999
            sf_in[live:] = 99999999
            out.copy_(sentinel)
            d_live.fill_(live)
            live_p.launch(q_in, kv_step, ring, pos_in, rs_in, sf_in, out, scratch, d_live, scalars=[bucket])
            torch.cuda.synchronize()
            if live > 0:
                _bitwise_eq(out[:live], ref_by_live[live])
            _bitwise_eq(out[live:], sentinel[live:])

        # NULL fallback
        out.copy_(sentinel)
        _launch_with_null_live(live_p, q, kv_step, ring, positions, ring_slots, seq_first, out, scratch, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(out, ref_by_live[bucket])

        # Frozen CUDA graph replay
        _capture_and_replay(
            lambda: live_p.launch(q, kv_step, ring, positions, ring_slots, seq_first, out, scratch, d_live, scalars=[bucket]),
            d_live,
            [1, 0, 3, 7, 16, 64, bucket, bucket + 2, -1],
            lambda: out.copy_(sentinel),
            lambda live: (
                _bitwise_eq(out[: max(0, min(live, bucket))], ref_by_live[bucket][: max(0, min(live, bucket))]),
                _bitwise_eq(out[max(0, min(live, bucket)):], sentinel[max(0, min(live, bucket)):]),
            ),
        )


@gpu_only
@pytest.mark.parametrize("heads,kv_cache", [(128, "bf16"), (128, "fp8"), (128, "i8"), (64, "bf16")])
def test_gpu_muse_swa_commit_live_rows(heads, kv_cache):
    import torch
    from b12x.integration.cuteafd._muse_attention import _record_bytes, compile_swa_commit_aot

    torch.manual_seed(37330 + heads + len(kv_cache))
    bucket, kv_heads, ring_rows = 32, heads // 8, 2176
    rec_bytes = _record_bytes(kv_heads, "swa", kv_cache)
    dtype = torch.bfloat16 if kv_cache == "bf16" else torch.uint8
    cols = rec_bytes // 2 if kv_cache == "bf16" else rec_bytes
    if dtype == torch.bfloat16:
        kv_step = torch.randn(bucket, cols, device="cuda", dtype=dtype)
        init_ring = torch.full((ring_rows, cols), -19.0, device="cuda", dtype=dtype)
    else:
        kv_step = torch.randint(0, 256, (bucket, cols), device="cuda", dtype=dtype)
        init_ring = torch.full((ring_rows, cols), 0x5A, device="cuda", dtype=dtype)
    ring_slots = torch.arange(bucket, device="cuda", dtype=torch.int64) * 3 + 7
    ring_slots[2] = -1  # active negative slot -> skipped!
    seq_first = torch.zeros(bucket, device="cuda", dtype=torch.int32)

    base_p = compile_swa_commit_aot(heads=heads, ring_rows=ring_rows, kv_cache=kv_cache, live_rows=False)
    live_p = compile_swa_commit_aot(heads=heads, ring_rows=ring_rows, kv_cache=kv_cache, live_rows=True)

    ref_by_live = {}
    for live in (1, 5, 16, bucket):
        rr = init_ring.clone()
        base_p.launch(kv_step[:live], rr, ring_slots[:live], seq_first[:live], scalars=[live])
        torch.cuda.synchronize()
        ref_by_live[live] = rr

    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    ring = init_ring.clone()
    for live in (0, 1, 5, 16, bucket, bucket + 5, -2):
        eff = max(0, min(live, bucket))
        rs_in, sf_in = ring_slots.clone(), seq_first.clone()
        if eff < bucket:
            rs_in[eff:] = 99999999
            sf_in[eff:] = 99999999
        ring.copy_(init_ring)
        d_live.fill_(live)
        live_p.launch(kv_step, ring, rs_in, sf_in, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        expected = init_ring if eff == 0 else ref_by_live[eff]
        _bitwise_eq(ring, expected, f"muse_swa_commit {kv_cache} live={live}")

    ring.copy_(init_ring)
    _launch_with_null_live(live_p, kv_step, ring, ring_slots, seq_first, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(ring, ref_by_live[bucket])

    _capture_and_replay(
        lambda: live_p.launch(kv_step, ring, ring_slots, seq_first, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 5, 16, bucket, bucket + 2, -1],
        lambda: ring.copy_(init_ring),
        lambda live: _bitwise_eq(
            ring,
            init_ring if max(0, min(live, bucket)) == 0 else ref_by_live[max(0, min(live, bucket))],
        ),
    )


@gpu_only
def test_gpu_muse_big_pid_64bit_live_rows():
    """Verify >2 GiB pool-scaled 64-bit addressing under live_rows=True for Muse qk_norm_rope, full decode, SWA decode & commit."""
    import torch
    from b12x.integration.cuteafd._muse_attention import (
        attention_scratch_bytes,
        compile_attention_aot,
        compile_swa_commit_aot,
    )
    from b12x.integration.cuteafd.muse import compile_qk_norm_rope_aot

    torch.manual_seed(37340)
    heads, kv_heads = 64, 8
    rec_elems = kv_heads * 128  # 1024 BF16 elems = 2048 bytes per token
    page_bytes = 64 * rec_elems * 2  # 131072 bytes per page
    tail_page = (1 << 31) // page_bytes + 2  # >2 GiB!
    tail_slot = tail_page * 64
    bucket, live = 8, 3

    ring_rows = 2176
    tail_ring_idx = (1 << 31) // (ring_rows * rec_elems * 2) + 2
    ring_base_slot = tail_ring_idx * ring_rows
    pool_rows = max((tail_page + 2) * 64, ring_base_slot + ring_rows)

    # Allocate one >2 GiB cache pool shared across the checks to keep memory bounded.
    pool = torch.empty(pool_rows, rec_elems, device="cuda", dtype=torch.bfloat16)
    d_live = torch.tensor([live], device="cuda", dtype=torch.int32)

    # 1. qk_norm_rope writing to slot >= tail_slot (>2 GiB)
    q_raw = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
    k_raw = torch.randn(bucket, kv_heads, 64, device="cuda", dtype=torch.bfloat16)
    v_in = torch.randn(bucket, kv_heads, 64, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(bucket, device="cuda", dtype=torch.int64)
    cos = torch.ones(bucket + 4, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.zeros(bucket + 4, 32, device="cuda", dtype=torch.bfloat16)
    slots_big = torch.arange(tail_slot, tail_slot + bucket, device="cuda", dtype=torch.int64)
    slots_big[live:] = 999999999
    slots_small = torch.arange(live, device="cuda", dtype=torch.int64)

    qk_base = compile_qk_norm_rope_aot(heads=heads, kind="full", kv_cache="bf16", live_rows=False)
    qk_live = compile_qk_norm_rope_aot(heads=heads, kind="full", kv_cache="bf16", live_rows=True)
    small_cache = torch.zeros(64, rec_elems, device="cuda", dtype=torch.bfloat16)
    ref_q = torch.empty(live, heads, 64, device="cuda", dtype=torch.bfloat16)
    qk_base.launch(q_raw[:live], k_raw[:live], v_in[:live], pos[:live], cos, sin, slots_small, ref_q, small_cache,
                   scalars=[live])
    q_sent = torch.full((bucket, heads, 64), 31.0, device="cuda", dtype=torch.bfloat16)
    out_q = q_sent.clone()
    qk_live.launch(q_raw, k_raw, v_in, pos, cos, sin, slots_big, out_q, pool, d_live, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(out_q[:live], ref_q, "Muse qk_norm_rope big-pid q")
    _bitwise_eq(out_q[live:], q_sent[live:], "Muse qk_norm_rope big-pid q tail")
    _bitwise_eq(pool[tail_slot : tail_slot + live], small_cache[:live], "Muse qk_norm_rope big-pid kv")

    # 2. attention_full_decode (both unsplit and split-K) reading tail_page (>2 GiB)
    for max_splits, split_chunk in ((1, 0), (32, 1024)):
        a_base = compile_attention_aot(heads=heads, kind="full", route="decode", ring_rows=2176,
                                       max_splits=max_splits, split_chunk=split_chunk, live_rows=False)
        a_live = compile_attention_aot(heads=heads, kind="full", route="decode", ring_rows=2176,
                                       max_splits=max_splits, split_chunk=split_chunk, live_rows=True)
        scr = torch.empty(attention_scratch_bytes(heads, bucket, max_splits), device="cuda", dtype=torch.uint8)
        pt_small = torch.zeros((live, 1), device="cuda", dtype=torch.int32)
        pt_big = torch.full((bucket, 1), tail_page, device="cuda", dtype=torch.int32)
        pt_big[live:] = 99999999
        ref_a = torch.empty(live, heads, 64, device="cuda", dtype=torch.bfloat16)
        a_base.launch(out_q[:live], small_cache, pos[:live], pt_small, ref_a, scr, scalars=[live, 1, max_splits])
        sent_a = torch.full((bucket, heads, 64), 51.0, device="cuda", dtype=torch.bfloat16)
        out_a = sent_a.clone()
        a_live.launch(out_q, pool, pos, pt_big, out_a, scr, d_live, scalars=[bucket, 1, max_splits])
        torch.cuda.synchronize()
        _bitwise_eq(out_a[:live], ref_a, f"Muse full decode big-pid sp={max_splits}")
        _bitwise_eq(out_a[live:], sent_a[live:], f"Muse full decode big-pid tail sp={max_splits}")

    # 3. swa_commit + attention_swa_decode with ring parked past >2 GiB!
    kv_step = torch.randn(bucket, rec_elems, device="cuda", dtype=torch.bfloat16)
    # Commit 3 prior history tokens into ring_base_slot + 0..2, then attend pos 3..5 from kv_step.
    c_slots = torch.arange(ring_base_slot, ring_base_slot + bucket, device="cuda", dtype=torch.int64)
    c_slots[live:] = 999999999
    sf = torch.zeros(bucket, device="cuda", dtype=torch.int32)
    sc_live = compile_swa_commit_aot(heads=heads, ring_rows=ring_rows, kv_cache="bf16", live_rows=True)
    sc_live.launch(kv_step, pool, c_slots, sf, d_live, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(pool[ring_base_slot : ring_base_slot + live], kv_step[:live], "Muse swa_commit big-pid >2 GiB")

    swa_base = compile_attention_aot(heads=heads, kind="swa", route="decode", ring_rows=ring_rows, live_rows=False)
    swa_live = compile_attention_aot(heads=heads, kind="swa", route="decode", ring_rows=ring_rows, live_rows=True)
    small_ring = torch.zeros(ring_rows, rec_elems, device="cuda", dtype=torch.bfloat16)
    small_ring[:live].copy_(kv_step[:live])
    q_swa = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
    pos_swa = torch.arange(live, live + bucket, device="cuda", dtype=torch.int64)
    rs_small = pos_swa[:live] % ring_rows
    rs_big = ring_base_slot + (pos_swa % ring_rows)
    rs_big[live:] = 999999999
    scr1 = torch.empty(1024, device="cuda", dtype=torch.uint8)
    ref_swa = torch.empty(live, heads, 64, device="cuda", dtype=torch.bfloat16)
    swa_base.launch(q_swa[:live], kv_step[:live], small_ring, pos_swa[:live], rs_small, sf[:live], ref_swa, scr1,
                    scalars=[live])
    sent_swa = torch.full((bucket, heads, 64), 61.0, device="cuda", dtype=torch.bfloat16)
    out_swa = sent_swa.clone()
    swa_live.launch(q_swa, kv_step, pool, pos_swa, rs_big, sf, out_swa, scr1, d_live, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(out_swa[:live], ref_swa, "Muse swa decode big-pid >2 GiB")
    _bitwise_eq(out_swa[live:], sent_swa[live:], "Muse swa decode big-pid tail")
    del pool


@gpu_only
def test_gpu_muse_head_norm_and_split_attention_bucket256_bounded_live_rows():
    """Verify bounded 2,048-CTA HeadNorm, KvRecordNorm, split-K MuseGqaAttention, and MimoRowSplitMerge at bucket=256."""
    import torch
    from b12x.integration.cuteafd._muse_attention import (
        _record_bytes,
        attention_scratch_bytes,
        compile_attention_aot,
    )
    from b12x.integration.cuteafd.muse import (
        compile_attention_output_aot,
        compile_qk_norm_rope_aot,
    )

    torch.manual_seed(37345)
    bucket, heads, kv_heads = 256, 128, 16
    d_live = torch.empty(1, device="cuda", dtype=torch.int32)

    # 1. HeadNorm (attention_output, 256*128=32,768 -> 2,048 CTAs)
    ao_x = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
    ao_g = torch.randn(bucket, heads * 64, device="cuda", dtype=torch.bfloat16)
    ao_b = compile_attention_output_aot(heads=heads, live_rows=False)
    ao_l = compile_attention_output_aot(heads=heads, live_rows=True)
    ao_sent = torch.full((bucket, heads * 64), 55.5, device="cuda", dtype=torch.bfloat16)
    ao_ref = ao_sent.clone()
    ao_b.launch(ao_x, ao_g, ao_ref, scalars=[bucket])
    torch.cuda.synchronize()
    ao_out = ao_sent.clone()
    for live in (0, 1, 7, 64, 256, 260, -2):
        eff = max(0, min(live, bucket))
        x_in, g_in = ao_x.clone(), ao_g.clone()
        if eff < bucket:
            x_in[eff:] = float("nan")
            g_in[eff:] = float("nan")
        ao_out.copy_(ao_sent)
        d_live.fill_(live)
        ao_l.launch(x_in, g_in, ao_out, d_live, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(ao_out[:eff], ao_ref[:eff], f"muse_attn_out b256 live={live}")
        _bitwise_eq(ao_out[eff:], ao_sent[eff:], f"muse_attn_out b256 tail live={live}")
    ao_out.copy_(ao_sent)
    d_live.fill_(1)
    ao_l.launch(ao_x, ao_g, ao_out, d_live, scalars=[0])
    torch.cuda.synchronize()
    _bitwise_eq(ao_out, ao_sent, "muse_attn_out b256 rows=0")
    ao_out.copy_(ao_sent)
    _launch_with_null_live(ao_l, ao_x, ao_g, ao_out, scalars=[bucket])
    torch.cuda.synchronize()
    _bitwise_eq(ao_out, ao_ref, "muse_attn_out b256 NULL")
    _capture_and_replay(
        lambda: ao_l.launch(ao_x, ao_g, ao_out, d_live, scalars=[bucket]),
        d_live,
        [1, 0, 7, 64, 256, 260, -2],
        lambda: ao_out.copy_(ao_sent),
        lambda live: (
            _bitwise_eq(ao_out[: max(0, min(live, bucket))], ao_ref[: max(0, min(live, bucket))]),
            _bitwise_eq(ao_out[max(0, min(live, bucket)) :], ao_sent[max(0, min(live, bucket)) :]),
        ),
    )

    # 2. qk_norm_rope (HeadNorm 32,768->2,048 + KvRecordNorm 4,096->2,048) across bf16/fp8/i8
    q_raw = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
    k_raw = torch.randn(bucket, kv_heads, 64, device="cuda", dtype=torch.bfloat16)
    v_in = torch.randn(bucket, kv_heads, 64, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(bucket, device="cuda", dtype=torch.int64)
    cos = torch.randn(bucket + 8, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(bucket + 8, 32, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(bucket, device="cuda", dtype=torch.int64) * 2 + 1
    slots[3] = -1
    slots[131] = -1
    for kind, kv_cache in (("swa", "bf16"), ("full", "fp8"), ("full", "i8")):
        rec_bytes = _record_bytes(kv_heads, kind, kv_cache)
        qk_b = compile_qk_norm_rope_aot(heads=heads, kind=kind, kv_cache=kv_cache, live_rows=False)
        qk_l = compile_qk_norm_rope_aot(heads=heads, kind=kind, kv_cache=kv_cache, live_rows=True)
        q_sent = torch.full((bucket, heads, 64), 66.5, device="cuda", dtype=torch.bfloat16)
        if kv_cache == "bf16":
            kv_sent = torch.full((bucket * 2 + 4, rec_bytes // 2), -17.0, device="cuda", dtype=torch.bfloat16)
        else:
            kv_sent = torch.full((bucket * 2 + 4, rec_bytes), 0xA5, device="cuda", dtype=torch.uint8)
        ref_by_live = {}
        for live in (1, 7, 64, bucket):
            rq, rkv = q_sent[:live].clone(), kv_sent.clone()
            qk_b.launch(q_raw[:live], k_raw[:live], v_in[:live], pos[:live], cos, sin, slots[:live], rq, rkv,
                        scalars=[live])
            torch.cuda.synchronize()
            ref_by_live[live] = (rq, rkv)
        qo, kvo = q_sent.clone(), kv_sent.clone()
        for live in (0, 1, 7, 64, 256, 260, -2):
            eff = max(0, min(live, bucket))
            qr_p, kr_p, v_p, pos_p, sl_p = q_raw.clone(), k_raw.clone(), v_in.clone(), pos.clone(), slots.clone()
            if eff < bucket:
                qr_p[eff:] = float("nan")
                kr_p[eff:] = float("nan")
                v_p[eff:] = float("nan")
                pos_p[eff:] = 99_999_999
                sl_p[eff:] = 99_999_999
            qo.copy_(q_sent)
            kvo.copy_(kv_sent)
            d_live.fill_(live)
            qk_l.launch(qr_p, kr_p, v_p, pos_p, cos, sin, sl_p, qo, kvo, d_live, scalars=[bucket])
            torch.cuda.synchronize()
            if eff > 0:
                _bitwise_eq(qo[:eff], ref_by_live[eff][0], f"qk b256 {kind} {kv_cache} q live={live}")
                _bitwise_eq(kvo, ref_by_live[eff][1], f"qk b256 {kind} {kv_cache} kv live={live}")
            else:
                _bitwise_eq(kvo, kv_sent, f"qk b256 {kind} {kv_cache} kv live=0")
            _bitwise_eq(qo[eff:], q_sent[eff:], f"qk b256 {kind} {kv_cache} q tail live={live}")

    # 3. Muse split-K decode attention (full bf16 & i8, max_splits=32 -> 131,072 -> 1,536 CTAs + merge 32,768 -> 2,048 CTAs)
    history = 1280
    end = history + bucket
    num_pages = (end + 63) // 64
    q_attn = torch.randn(bucket, heads, 64, device="cuda", dtype=torch.bfloat16)
    positions_attn = torch.arange(history, end, device="cuda", dtype=torch.int64)
    page_table = torch.arange(num_pages, device="cuda", dtype=torch.int32).unsqueeze(0).expand(bucket, -1).contiguous()
    for kv_cache in ("bf16", "i8"):
        records = _make_muse_kv_records(end, kv_heads, "full", kv_cache, seed=37346 + len(kv_cache))
        cache = torch.zeros(num_pages * 64, records.shape[1], device="cuda", dtype=records.dtype)
        cache[:end].copy_(records)
        a_base = compile_attention_aot(
            heads=heads, kind="full", route="decode", ring_rows=2176, kv_cache=kv_cache,
            max_splits=32, split_chunk=1024, live_rows=False,
        )
        a_live = compile_attention_aot(
            heads=heads, kind="full", route="decode", ring_rows=2176, kv_cache=kv_cache,
            max_splits=32, split_chunk=1024, live_rows=True,
        )
        scr = torch.empty(attention_scratch_bytes(heads, bucket, 32), device="cuda", dtype=torch.uint8)
        sent = torch.full((bucket, heads, 64), 88.5, device="cuda", dtype=torch.bfloat16)
        ref_by_live = {}
        for live in (1, 7, 64, bucket):
            r_out = sent[:live].clone()
            r_scr = torch.empty(attention_scratch_bytes(heads, live, 32), device="cuda", dtype=torch.uint8)
            a_base.launch(q_attn[:live], cache, positions_attn[:live], page_table[:live], r_out, r_scr,
                          scalars=[live, num_pages, 32])
            torch.cuda.synchronize()
            ref_by_live[live] = r_out
        out_a = sent.clone()
        for live in (0, 1, 7, 64, 256, 260, -2):
            eff = max(0, min(live, bucket))
            out_a.copy_(sent)
            d_live.fill_(live)
            a_live.launch(q_attn, cache, positions_attn, page_table, out_a, scr, d_live,
                          scalars=[bucket, num_pages, 32])
            torch.cuda.synchronize()
            if eff > 0:
                _bitwise_eq(out_a[:eff], ref_by_live[eff], f"muse_full b256 {kv_cache} sp=32 live={live}")
            _bitwise_eq(out_a[eff:], sent[eff:], f"muse_full b256 {kv_cache} sp=32 tail live={live}")
        # Poisoned padded rows
        q_p, pos_p, pt_p = q_attn.clone(), positions_attn.clone(), page_table.clone()
        q_p[7:] = float("nan")
        pos_p[7:] = 99_999_999
        pt_p[7:] = 99_999_999
        out_a.copy_(sent)
        d_live.fill_(7)
        a_live.launch(q_p, cache, pos_p, pt_p, out_a, scr, d_live, scalars=[bucket, num_pages, 32])
        torch.cuda.synchronize()
        _bitwise_eq(out_a[:7], ref_by_live[7], f"muse_full b256 {kv_cache} poison live=7")
        _bitwise_eq(out_a[7:], sent[7:], f"muse_full b256 {kv_cache} poison tail live=7")
        # NULL fallback
        out_a.copy_(sent)
        _launch_with_null_live(a_live, q_attn, cache, positions_attn, page_table, out_a, scr,
                               scalars=[bucket, num_pages, 32])
        torch.cuda.synchronize()
        _bitwise_eq(out_a, ref_by_live[bucket], f"muse_full b256 {kv_cache} NULL")
        # Frozen CUDA graph replay
        _capture_and_replay(
            lambda prog=a_live, c=cache, o=out_a, s=scr: prog.launch(
                q_attn, c, positions_attn, page_table, o, s, d_live, scalars=[bucket, num_pages, 32]
            ),
            d_live,
            [1, 0, 7, 64, 256, 260, -2],
            lambda o=out_a, sn=sent: o.copy_(sn),
            lambda live, o=out_a, r=ref_by_live[bucket], sn=sent: (
                _bitwise_eq(o[: max(0, min(live, bucket))], r[: max(0, min(live, bucket))]),
                _bitwise_eq(o[max(0, min(live, bucket)) :], sn[max(0, min(live, bucket)) :]),
            ),
        )
        del cache, scr


@gpu_only
def test_gpu_muse_router_bounded_live_rows():
    """Verify bounded 2,048-CTA tiled & scalar routers (rows_per_warp=1 @ rows=1024, default @ rows=1024/4128, scalar @ rows=128)."""
    import torch
    from b12x.integration.cuteafd.muse import compile_router_aot

    torch.manual_seed(37349)
    d_live = torch.empty(1, device="cuda", dtype=torch.int32)
    router_w = torch.randn(256, 8192, device="cuda", dtype=torch.float32)

    cases = (
        ("rpw1_1024", {"rows_per_warp": 1}, 1024, (0, 1, 7, 64, 1023, 1024, 1030, -2)),
        ("default_1024", {}, 1024, (0, 1, 7, 64, 1024, 1030, -2)),
        ("default_4128", {}, 4128, (0, 1, 7, 64, 4127, 4128, 4135, -2)),
        ("scalar1024_128", {"scalar_max_rows": 1024}, 128, (0, 1, 7, 64, 128, 134, -2)),
    )
    max_rows = max(bucket for _, _, bucket, _ in cases)
    router_x_all = torch.randn(max_rows, 8192, device="cuda", dtype=torch.bfloat16)

    for label, kwargs, bucket, lives in cases:
        x_full = router_x_all[:bucket]
        base_p = compile_router_aot(**kwargs, live_rows=False)
        live_p = compile_router_aot(**kwargs, live_rows=True)
        ref = torch.empty(bucket, 256, device="cuda", dtype=torch.float32)
        base_p.launch(x_full, router_w, ref, scalars=[bucket])
        torch.cuda.synchronize()

        sentinel = torch.full((bucket, 256), 999.25, device="cuda", dtype=torch.float32)
        out = sentinel.clone()
        for live in lives:
            eff = max(0, min(live, bucket))
            x_in = x_full.clone()
            if eff < bucket:
                x_in[eff:] = float("nan")
            out.copy_(sentinel)
            d_live.fill_(live)
            live_p.launch(x_in, router_w, out, d_live, scalars=[bucket])
            torch.cuda.synchronize()
            if eff > 0:
                _bitwise_eq(out[:eff], ref[:eff], f"muse_router {label} live={live}")
            _bitwise_eq(out[eff:], sentinel[eff:], f"muse_router {label} tail live={live}")

        # rows=0 safe no-op
        out.copy_(sentinel)
        d_live.fill_(1)
        live_p.launch(x_full, router_w, out, d_live, scalars=[0])
        torch.cuda.synchronize()
        _bitwise_eq(out, sentinel, f"muse_router {label} rows=0")

        # NULL fallback
        out.copy_(sentinel)
        _launch_with_null_live(live_p, x_full, router_w, out, scalars=[bucket])
        torch.cuda.synchronize()
        _bitwise_eq(out, ref, f"muse_router {label} NULL")

        # Frozen CUDA graph replay with 0 replay allocs
        _capture_and_replay(
            lambda p=live_p, x=x_full, o=out, b=bucket: p.launch(x, router_w, o, d_live, scalars=[b]),
            d_live,
            list(lives),
            lambda o=out, sn=sentinel: o.copy_(sn),
            lambda live, o=out, r=ref, sn=sentinel, b=bucket: (
                _bitwise_eq(o[: max(0, min(live, b))], r[: max(0, min(live, b))]),
                _bitwise_eq(o[max(0, min(live, b)) :], sn[max(0, min(live, b)) :]),
            ),
        )


@gpu_only
def test_gpu_step5_muse_zero_extent_live_rows():
    """Verify rows<=0 / regions<=0 / requests<=0 / region_rows<=0 / splits<=0 are clean no-ops across all #373 live launchers."""
    import torch
    from b12x.integration.cuteafd._muse_attention import (
        attention_scratch_bytes,
        compile_attention_aot,
        compile_swa_commit_aot,
    )
    from b12x.integration.cuteafd.cache_transactions import (
        compile_region_commit_aot,
        compile_sliding_commit_aot,
    )
    from b12x.integration.cuteafd.muse import (
        compile_attention_output_aot,
        compile_norm_aot,
        compile_qk_norm_rope_aot,
        compile_residual_gate_aot,
        compile_route_select_aot,
        compile_router_aot,
        compile_softcap_aot,
    )
    from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
    from b12x.integration.cuteafd.region_attention import (
        compile_region_compress_aot,
        compile_region_scores_aot,
        compile_selected_gqa_aot,
    )
    from b12x.integration.cuteafd.region_selection import (
        compile_region_selection_aot,
        compile_sliding_positions_aot,
    )

    d_live = torch.tensor([1], device="cuda", dtype=torch.int32)

    # 1. region_compress (regions=0, -1)
    rc_prog = compile_region_compress_aot(live_rows=True)
    rc_keys = torch.zeros(8, 256, device="cuda", dtype=torch.bfloat16)
    rc_logits = torch.zeros(8, 256, device="cuda", dtype=torch.bfloat16)
    rc_starts = torch.zeros(2, device="cuda", dtype=torch.int32)
    rc_counts = torch.full((2,), 8, device="cuda", dtype=torch.int32)
    rc_out_s = torch.full((2, 256), 2.5, device="cuda").to(torch.float8_e4m3fn)
    rc_raw_s = torch.full((2, 256), 123.25, device="cuda", dtype=torch.float32)
    rc_out, rc_raw = rc_out_s.clone(), rc_raw_s.clone()
    for regions in (0, -1):
        rc_prog.launch(rc_keys, rc_logits, rc_starts, rc_counts, rc_out, rc_raw, d_live, scalars=[regions, 8])
        torch.cuda.synchronize()
        _bitwise_eq(rc_out, rc_out_s, f"region_compress out regions={regions}")
        _bitwise_eq(rc_raw, rc_raw_s, f"region_compress raw regions={regions}")

    # 2. region_scores (rows=0, -1)
    rs_prog = compile_region_scores_aot(groups=2, capacity=64, live_rows=True)
    rs_q = torch.zeros(2, 2, 4, 256, device="cuda", dtype=torch.bfloat16)
    rs_w = torch.zeros(2, 2, 4, device="cuda", dtype=torch.float32)
    rs_sum = torch.zeros(1, 64, 256, device="cuda").to(torch.float8_e4m3fn)
    rs_req = torch.zeros(2, device="cuda", dtype=torch.int32)
    rs_pos = torch.full((2,), 16, device="cuda", dtype=torch.int64)
    rs_out_s = torch.full((2, 2, 64), 7.25, device="cuda", dtype=torch.float32)
    rs_out = rs_out_s.clone()
    for rows in (0, -1):
        rs_prog.launch(rs_q, rs_w, rs_sum, rs_req, rs_pos, rs_out, d_live, scalars=[rows, 1])
        torch.cuda.synchronize()
        _bitwise_eq(rs_out, rs_out_s, f"region_scores rows={rows}")

    # 3. region_selection (rows=0, -1)
    sel_prog = compile_region_selection_aot(groups=2, capacity=64, live_rows=True)
    sel_scores = torch.zeros(2, 2, 64, device="cuda", dtype=torch.float32)
    sel_pos = torch.full((2,), 16, device="cuda", dtype=torch.int64)
    sel_req = torch.zeros(2, device="cuda", dtype=torch.int32)
    sel_out_s = torch.full((2, 2, 4104), 77, device="cuda", dtype=torch.int32)
    sel_out = sel_out_s.clone()
    sel_norm = torch.zeros(2, 2, 64, device="cuda", dtype=torch.float32)
    sel_len = torch.zeros(2, 2, device="cuda", dtype=torch.int32)
    sel_val = torch.zeros(2, 2, 512, device="cuda", dtype=torch.float32)
    sel_ids = torch.zeros(2, 2, 512, device="cuda", dtype=torch.int32)
    for rows in (0, -1):
        sel_prog.launch(sel_scores, sel_pos, sel_req, sel_out, sel_norm, sel_len, sel_val, sel_ids, d_live,
                        scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(sel_out, sel_out_s, f"region_selection rows={rows}")

    # 4. sliding_positions (rows=0, -1)
    sp_prog = compile_sliding_positions_aot(live_rows=True)
    sp_pos = torch.full((2,), 16, device="cuda", dtype=torch.int64)
    sp_req = torch.zeros(2, device="cuda", dtype=torch.int32)
    sp_out_s = torch.full((2, 512), 99, device="cuda", dtype=torch.int32)
    sp_out = sp_out_s.clone()
    for rows in (0, -1):
        sp_prog.launch(sp_pos, sp_req, sp_out, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(sp_out, sp_out_s, f"sliding_positions rows={rows}")

    # 5. selected_gqa (rows=0, -1 and splits=0, -1)
    gqa_prog = compile_selected_gqa_aot(
        query_heads=32, kv_heads=2, selection_width=512, selection_groups=1, kv_format="bf16", live_rows=True
    )
    gqa_q = torch.zeros(2, 32, 192, device="cuda", dtype=torch.bfloat16)
    gqa_kc = torch.zeros(1, 64, 2, 192, device="cuda", dtype=torch.bfloat16)
    gqa_vc = torch.zeros(1, 64, 2, 192, device="cuda", dtype=torch.bfloat16)
    gqa_sc = torch.ones(1, device="cuda", dtype=torch.float32)
    gqa_bt = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    gqa_req = torch.zeros(2, device="cuda", dtype=torch.int32)
    gqa_sel = torch.full((2, 1, 512), -1, device="cuda", dtype=torch.int32)
    gqa_pos = torch.zeros(2, device="cuda", dtype=torch.int64)
    gqa_part = torch.zeros(1, device="cuda", dtype=torch.float32)
    gqa_out_s = torch.full((2, 32, 192), 13.5, device="cuda", dtype=torch.bfloat16)
    gqa_out = gqa_out_s.clone()
    for rows, splits in ((0, 1), (-1, 1), (2, 0), (2, -1)):
        gqa_prog.launch(
            gqa_q, gqa_kc, gqa_vc, gqa_sc, gqa_sc, gqa_bt, gqa_req, gqa_sel, gqa_pos,
            gqa_part, gqa_part, gqa_out, d_live,
            scalars=[1, 1, 1, 0.125, rows, splits],
        )
        torch.cuda.synchronize()
        _bitwise_eq(gqa_out, gqa_out_s, f"selected_gqa rows={rows} splits={splits}")

    # 6. sliding_commit & region_commit (requests=0, -1)
    sc_prog = compile_sliding_commit_aot(kv_heads=2, live_rows=True)
    sc_sk = torch.zeros(4, 384, device="cuda", dtype=torch.bfloat16)
    sc_sv = torch.zeros(4, 384, device="cuda", dtype=torch.bfloat16)
    sc_st = torch.zeros(2, device="cuda", dtype=torch.int32)
    sc_bl = torch.zeros(2, device="cuda", dtype=torch.int64)
    sc_ac = torch.ones(2, device="cuda", dtype=torch.int32)
    sc_cnt = torch.ones(2, device="cuda", dtype=torch.int32)
    sc_rk_s = torch.full((2, 512, 384), 5.5, device="cuda", dtype=torch.bfloat16)
    sc_rv_s = torch.full((2, 512, 384), -5.5, device="cuda", dtype=torch.bfloat16)
    sc_rk, sc_rv = sc_rk_s.clone(), sc_rv_s.clone()
    for reqs in (0, -1):
        sc_prog.launch(sc_sk, sc_sv, sc_st, sc_bl, sc_ac, sc_cnt, sc_rk, sc_rv, d_live, scalars=[reqs])
        torch.cuda.synchronize()
        _bitwise_eq(sc_rk, sc_rk_s, f"sliding_commit rk requests={reqs}")
        _bitwise_eq(sc_rv, sc_rv_s, f"sliding_commit rv requests={reqs}")

    rcm_prog = compile_region_commit_aot(max_staged_regions=4, capacity=64, live_rows=True)
    rcm_sk = torch.zeros(16, 256, device="cuda", dtype=torch.bfloat16)
    rcm_sz = torch.zeros(16, 256, device="cuda", dtype=torch.bfloat16)
    rcm_ss = torch.zeros(2, 4, 256, device="cuda", dtype=torch.uint8)
    rcm_sum_s = torch.full((2, 64, 256), 0x5A, device="cuda", dtype=torch.uint8)
    rcm_pk_s = torch.full((2, 8, 256), 3.5, device="cuda", dtype=torch.bfloat16)
    rcm_pz_s = torch.full((2, 8, 256), -3.5, device="cuda", dtype=torch.bfloat16)
    rcm_len_s = torch.full((2,), 42, device="cuda", dtype=torch.int64)
    rcm_sum, rcm_pk, rcm_pz, rcm_len = rcm_sum_s.clone(), rcm_pk_s.clone(), rcm_pz_s.clone(), rcm_len_s.clone()
    for reqs in (0, -1):
        rcm_prog.launch(
            rcm_sk, rcm_sz, sc_st, rcm_ss, sc_bl, sc_ac, sc_cnt, rcm_sum, rcm_pk, rcm_pz, rcm_len, d_live,
            scalars=[reqs],
        )
        torch.cuda.synchronize()
        _bitwise_eq(rcm_sum, rcm_sum_s, f"region_commit sum requests={reqs}")
        _bitwise_eq(rcm_pk, rcm_pk_s, f"region_commit pk requests={reqs}")
        _bitwise_eq(rcm_pz, rcm_pz_s, f"region_commit pz requests={reqs}")
        _bitwise_eq(rcm_len, rcm_len_s, f"region_commit len requests={reqs}")

    # 7. Muse pointwise: router (multiband + scalar_tiled), softcap, residual_gate, route_select, norm (weighted + weightless), attention_output, qk_norm_rope
    x8192 = torch.zeros(2, 8192, device="cuda", dtype=torch.bfloat16)
    w_router = torch.zeros(256, 8192, device="cuda", dtype=torch.float32)
    out_r_s = torch.full((2, 256), 9.5, device="cuda", dtype=torch.float32)
    out_r = out_r_s.clone()
    for label, rprog in (
        ("router_mb", compile_router_aot(live_rows=True)),
        ("router_st", compile_router_aot(scalar_max_rows=8, live_rows=True)),
    ):
        for rows in (0, -1):
            rprog.launch(x8192, w_router, out_r, d_live, scalars=[rows])
            torch.cuda.synchronize()
            _bitwise_eq(out_r, out_r_s, f"{label} rows={rows}")

    soft_prog = compile_softcap_aot(vocab=2048, live_rows=True)
    soft_in = torch.zeros(2, 2048, device="cuda", dtype=torch.float32)
    soft_out_s = torch.full((2, 2048), 11.25, device="cuda", dtype=torch.float32)
    soft_out = soft_out_s.clone()
    for rows in (0, -1):
        soft_prog.launch(soft_in, soft_out, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(soft_out, soft_out_s, f"muse_softcap rows={rows}")

    rg_prog = compile_residual_gate_aot(live_rows=True)
    rg_ab = torch.ones(8192, device="cuda", dtype=torch.float32)
    rg_out_s = torch.full((2, 8192), 14.5, device="cuda", dtype=torch.bfloat16)
    rg_out = rg_out_s.clone()
    for rows in (0, -1):
        rg_prog.launch(x8192, x8192, rg_ab, rg_ab, rg_out, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(rg_out, rg_out_s, f"muse_residual_gate rows={rows}")

    rsel_prog = compile_route_select_aot(live_rows=True)
    rsel_logits = torch.zeros(2, 256, device="cuda", dtype=torch.float32)
    rsel_bias = torch.zeros(256, device="cuda", dtype=torch.float32)
    rsel_ids_s = torch.full((2, 8), 55, device="cuda", dtype=torch.int32)
    rsel_w_s = torch.full((2, 8), 4.25, device="cuda", dtype=torch.float32)
    rsel_ids, rsel_w = rsel_ids_s.clone(), rsel_w_s.clone()
    for rows in (0, -1):
        rsel_prog.launch(rsel_logits, rsel_bias, rsel_ids, rsel_w, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(rsel_ids, rsel_ids_s, f"muse_route_select ids rows={rows}")
        _bitwise_eq(rsel_w, rsel_w_s, f"muse_route_select weights rows={rows}")

    norm_w = torch.ones(8192, device="cuda", dtype=torch.bfloat16)
    norm_in_prog = compile_norm_aot(op="input_norm", live_rows=True)
    norm_wl_prog = compile_norm_aot(op="embed_norm", live_rows=True)
    norm_out_s = torch.full((2, 8192), 19.5, device="cuda", dtype=torch.bfloat16)
    norm_out = norm_out_s.clone()
    for rows in (0, -1):
        norm_in_prog.launch(x8192, norm_w, norm_out, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(norm_out, norm_out_s, f"muse_input_norm rows={rows}")
        norm_wl_prog.launch(x8192, norm_out, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(norm_out, norm_out_s, f"muse_embed_norm rows={rows}")

    ao_prog = compile_attention_output_aot(heads=128, live_rows=True)
    ao_attn = torch.zeros(2, 128, 64, device="cuda", dtype=torch.bfloat16)
    ao_out_s = torch.full((2, 8192), 23.5, device="cuda", dtype=torch.bfloat16)
    ao_out = ao_out_s.clone()
    for rows in (0, -1):
        ao_prog.launch(ao_attn, x8192, ao_out, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(ao_out, ao_out_s, f"muse_attention_output rows={rows}")

    qk_prog = compile_qk_norm_rope_aot(heads=128, kind="swa", kv_cache="bf16", live_rows=True)
    qk_k = torch.zeros(2, 16, 64, device="cuda", dtype=torch.bfloat16)
    qk_v = torch.zeros(2, 16, 64, device="cuda", dtype=torch.bfloat16)
    qk_pos = torch.zeros(2, device="cuda", dtype=torch.int64)
    qk_cs = torch.zeros(4, 32, device="cuda", dtype=torch.bfloat16)
    qk_slots = torch.zeros(2, device="cuda", dtype=torch.int64)
    qk_q_s = torch.full((2, 128, 64), 27.5, device="cuda", dtype=torch.bfloat16)
    qk_kv_s = torch.full((4, 2048), -27.5, device="cuda", dtype=torch.bfloat16)
    qk_q, qk_kv = qk_q_s.clone(), qk_kv_s.clone()
    for rows in (0, -1):
        qk_prog.launch(ao_attn, qk_k, qk_v, qk_pos, qk_cs, qk_cs, qk_slots, qk_q, qk_kv, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(qk_q, qk_q_s, f"muse_qk_norm_rope q rows={rows}")
        _bitwise_eq(qk_kv, qk_kv_s, f"muse_qk_norm_rope kv rows={rows}")

    # 8. muse_tp_combine (region_rows<=0 and rows<=0)
    tp_prog = compile_tp_combine_aot(format="bf16", width=4096, topk=8, live_rows=True)
    tp_buf = torch.zeros(2, 8, 4096, device="cuda", dtype=torch.bfloat16)
    tp_tbl = torch.tensor([tp_buf.data_ptr()], device="cuda", dtype=torch.int64)
    tp_rmap = torch.arange(2, device="cuda", dtype=torch.int32).to(torch.uint32)
    tp_w = torch.ones(2, 8, device="cuda", dtype=torch.float32)
    tp_n = torch.zeros(4096, device="cuda", dtype=torch.bfloat16)
    tp_out_s = torch.full((2, 4096), 31.5, device="cuda", dtype=torch.bfloat16)
    tp_out = tp_out_s.clone()
    for region_rows, rows in ((0, 2), (-1, 2), (2, 0), (2, -1)):
        tp_prog.launch(tp_tbl, tp_rmap, tp_w, tp_n, tp_out, d_live, scalars=[1, region_rows, rows])
        torch.cuda.synchronize()
        _bitwise_eq(tp_out, tp_out_s, f"muse_tp_combine region_rows={region_rows} rows={rows}")

    # 9. muse_attention (full/swa x unsplit/split, rows=0, -1) & muse_swa_commit (rows=0, -1)
    m_cache = torch.zeros(64, 2048, device="cuda", dtype=torch.bfloat16)
    m_ring = torch.zeros(2176, 2048, device="cuda", dtype=torch.bfloat16)
    m_kv_step = torch.zeros(2, 2048, device="cuda", dtype=torch.bfloat16)
    m_pt = torch.zeros(2, 1, device="cuda", dtype=torch.int32)
    m_rslots = torch.zeros(2, device="cuda", dtype=torch.int64)
    m_sfirst = torch.zeros(2, device="cuda", dtype=torch.int32)
    m_scr = torch.zeros(attention_scratch_bytes(128, 2, 4), device="cuda", dtype=torch.uint8)
    m_out_s = torch.full((2, 128, 64), 37.5, device="cuda", dtype=torch.bfloat16)
    m_out = m_out_s.clone()
    for max_splits, split_chunk in ((1, 0), (4, 64)):
        af = compile_attention_aot(
            heads=128, kind="full", route="decode", ring_rows=2176, kv_cache="bf16",
            max_splits=max_splits, split_chunk=split_chunk, live_rows=True,
        )
        asw = compile_attention_aot(
            heads=128, kind="swa", route="decode", ring_rows=2176, kv_cache="bf16",
            max_splits=max_splits, split_chunk=split_chunk, live_rows=True,
        )
        for rows in (0, -1):
            af.launch(ao_attn, m_cache, qk_pos, m_pt, m_out, m_scr, d_live, scalars=[rows, 1, max_splits])
            torch.cuda.synchronize()
            _bitwise_eq(m_out, m_out_s, f"muse_attention full sp={max_splits} rows={rows}")
            asw.launch(ao_attn, m_kv_step, m_ring, qk_pos, m_rslots, m_sfirst, m_out, m_scr, d_live, scalars=[rows])
            torch.cuda.synchronize()
            _bitwise_eq(m_out, m_out_s, f"muse_attention swa sp={max_splits} rows={rows}")

    swa_c = compile_swa_commit_aot(heads=128, ring_rows=2176, kv_cache="bf16", live_rows=True)
    m_ring_s = torch.full((2176, 2048), -41.5, device="cuda", dtype=torch.bfloat16)
    m_ring.copy_(m_ring_s)
    for rows in (0, -1):
        swa_c.launch(m_kv_step, m_ring, m_rslots, m_sfirst, d_live, scalars=[rows])
        torch.cuda.synchronize()
        _bitwise_eq(m_ring, m_ring_s, f"muse_swa_commit rows={rows}")
