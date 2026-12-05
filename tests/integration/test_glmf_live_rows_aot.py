"""CPU-only AOT ABI & offline export tests for zero-waste ``live_rows`` GLM 5.3 Flash programs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]


def _run_py(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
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
        timeout=300,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_glmf_live_rows_aot_export_and_backwards_compat(tmp_path: Path, arch: str):
    """Offline AOT export validates both ``live_rows=False`` preservation and ``live_rows=True`` ABI."""
    code = f"""
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import GLM53_FLASH, validate_exported_header
from b12x.integration.cuteafd.context_split import compile_scored_index_topk_aot
from b12x.integration.cuteafd.dsv4_mhc import compile_dsv4_mhc_post_aot, compile_dsv4_mhc_pre_aot
from b12x.integration.cuteafd.glmf import (
    compile_glmf_add_aot,
    compile_glmf_expert_input_quant_aot,
    compile_glmf_head_aot,
    compile_glmf_index_expand_aot,
    compile_glmf_kda_aot,
    compile_glmf_router_scores_aot,
    mhc_geometry,
)
from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
from b12x.integration.cuteafd.glmf_split import (
    compile_glmf_fp8_linear_aot,
    compile_glmf_projected_index_c_aot,
    compile_glmf_stage_aot,
)
from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

describe_target({arch!r})
assert not torch.cuda.is_initialized()

g = GLM53_FLASH
mg = mhc_geometry(g)
cases = [
    ("mhc_pre", lambda live: compile_dsv4_mhc_pre_aot(mg, live_rows=live)),
    ("mhc_post", lambda live: compile_dsv4_mhc_post_aot(mg, live_rows=live)),
    ("head", lambda live: compile_glmf_head_aot(g, live_rows=live)),
    ("add", lambda live: compile_glmf_add_aot(g, live_rows=live)),
    ("router_scores", lambda live: compile_glmf_router_scores_aot(g, live_rows=live)),
    ("expert_input_quant", lambda live: compile_glmf_expert_input_quant_aot(g, live_rows=live)),
    ("index_expand", lambda live: compile_glmf_index_expand_aot(g, live_rows=live)),
    ("kda_w8", lambda live: compile_glmf_kda_aot(g, max_rows=64, fp8_only="decode", live_rows=live)),
    ("sparse_mla", lambda live: compile_glm_sparse_mla_aot(g, route="decode", max_rows=64, name="glmf_sparse_mla", live_rows=live)),
    ("stage_rank_norm", lambda live: compile_glmf_stage_aot(g, stage="rank_norm", max_rows=64, live_rows=live)),
    ("stage_swiglu", lambda live: compile_glmf_stage_aot(g, stage="swiglu", max_rows=64, inter=2048, live_rows=live)),
    ("projected_index_c", lambda live: compile_glmf_projected_index_c_aot(g, max_rows=64, live_rows=live)),
    ("fp8_linear", lambda live: compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=64, decode=True, live_rows=live)),
    ("trellis_k8_fused", lambda live: compile_trellis_linear_fused_aot(input_features=4096, output_features=4096, bits=8, codebook="mul1", sharded_side=1, max_rows=64, live_rows=live)),
    ("trellis_input", lambda live: compile_trellis_input_aot(features=4096, max_rows=64, live_rows=live)),
    ("scored_index_topk", lambda live: compile_scored_index_topk_aot(g, max_rows=64, max_pages=512, mode="decode", live_rows=live)),
]

out_dir = Path({str(tmp_path)!r}) / {arch!r}
out_dir.mkdir(parents=True, exist_ok=True)

for label, build in cases:
    base = build(False)
    live = build(True)
    # 1. Backwards compatibility: base program has no live_rows operand or geometry flag.
    assert "live_rows_ptr" not in [o.name for o in base.operands], label
    assert not base.geometry.get("live_rows"), label
    # 2. Live program appends live_rows_ptr as trailing operand, preserves all scalars & base operands.
    assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
    assert live.operands[-1].role == "in" and live.operands[-1].align == 4, label
    assert live.scalars == base.scalars, label
    assert live.geometry.get("live_rows") is True, label
    # 3. Export + validate C header for live program.
    sym = f"{{label}}_live"
    live.export_to_c(str(out_dir), sym, sym)
    meta = validate_exported_header(live, out_dir / f"{{sym}}.h", sym)
    assert meta["symbol"] == sym or (out_dir / f"{{sym}}.o").exists(), label

# 4. Prefill entry points reject live_rows=True cleanly.
for bad in (
    lambda: compile_glm_sparse_mla_aot(g, route="prefill", max_rows=4096, live_rows=True),
    lambda: compile_glmf_fp8_linear_aot(input_features=4096, output_features=4096, max_rows=4096, decode=False, live_rows=True),
    lambda: compile_scored_index_topk_aot(g, max_rows=64, max_pages=512, mode="prefill", live_rows=True),
):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("prefill program did not reject live_rows=True")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert res.stdout.strip().endswith("OK")
