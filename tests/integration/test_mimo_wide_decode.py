"""CPU-only MiMo Pro FP8 decode resource checks for the 128-row export."""

from pathlib import Path

import pytest

from .test_step5_live_rows_373_aot import _CUBIN_HELPERS_SNIPPET, _run_cpu_py


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_mimo_pro_fp8_wide_attention_stack(tmp_path: Path, arch: str):
    code = _CUBIN_HELPERS_SNIPPET + rf"""
from dataclasses import replace
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd._common import MIMO_V26_PRO as pro
from b12x.integration.cuteafd.mimo_attention import compile_mimo_attention_aot

describe_target({arch!r})
out = Path({str(tmp_path)!r})
tp2 = replace(pro, heads=pro.heads // 2, full_kv_heads=pro.full_kv_heads // 2,
              swa_kv_heads=pro.swa_kv_heads // 2, dense_inter=pro.dense_inter // 2)
for g in (pro, tp2):
    for kind in ("full", "swa"):
        for live in (False, True):
            name = f"mimo_{{g.heads}}_{{kind}}_{{int(live)}}"
            with exportable_compilation():
                p = compile_mimo_attention_aot(g, kind=kind, route="decode",
                                                max_rows=128, kv="fp8", live_rows=live)
            assert p.geometry["rows_per_cta"] == 1
            assert p.geometry["max_splits"] == (32 if kind == "full" else 1)
            assert p.geometry["max_rows"] == 128
            assert bool(p.geometry.get("live_rows")) == live
            p.export_to_c(str(out), name, name)
            validate_exported_header(p, out / (name + ".h"), name)
            rows, _ = audit_object_res_usage(out / (name + ".o"), out)
            assert any("MimoGqaAttention" in fn for fn, *_ in rows), name
            for fn, reg, stack, shared, local in rows:
                assert stack == local == 0, (name, fn, reg, stack, shared, local)
assert not torch.cuda.is_initialized()
"""
    result = _run_cpu_py(code, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
