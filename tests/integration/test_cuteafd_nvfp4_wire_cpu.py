"""CPU-only AOT export regression for nvfp4_wire calibrated/dynamic modes."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("arch", (120, 121))
def test_nvfp4_wire_rows_aot_compiles_cpu(tmp_path: Path, arch: int) -> None:
    code = f"""
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd import exportable_compilation
from b12x.integration.cuteafd.nvfp4_wire import compile_nvfp4_wire_rows_aot

describe_target({arch})
for mode, conv in (("calibrated", "multiplier"), ("calibrated", "divisor"), ("dynamic", "multiplier")):
    # Exporting needs the IR, which an object-cache hit does not carry.
    with exportable_compilation():
        prog = compile_nvfp4_wire_rows_aot(hidden=3072, max_rows=64, mode=mode, scale_convention=conv)
    assert prog.name == f"nvfp4_wire_rows_{{mode}}"
    out = Path({str(tmp_path)!r}) / f"{{mode}}_{{conv}}"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{{mode}}_{{conv}}"
    prog.export_to_c(str(out), stem, stem)
    obj = out / f"{{stem}}.o"
    assert obj.is_file() and obj.stat().st_size > 0
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""},
    )
